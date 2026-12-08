# -*- coding: utf-8 -*-
"""
학습한 mini GPT 시연 도구.  프로젝트 루트에서 실행합니다.

    python tools/demo.py next "이 영화는"                 # 다음 token 확률 상위 k개
    python tools/demo.py generate "이 영화는" "배우들 연기가"   # greedy / temperature / top-k 비교
    python tools/demo.py classify "정말 재밌어요" "시간 아깝다"  # 감성 분류
    python tools/demo.py interactive                      # 문장을 입력하며 생성·분류

먼저 노트북이나 Day 7~8 실행으로 data/light_ckpt.pth(또는 smoke_ckpt.pth)를 만들어 두세요.
Basic은 colab_basic.ipynb를 Colab GPU에서 실행한 뒤 내려받은 basic_outputs.zip을 data/에 풀고 --scale basic으로 씁니다.
분류 모델(data/<scale>_clf.pth)이 없으면 처음 한 번 학습해서 저장합니다 (Light 기준 CPU 약 20초).
데이터를 늘려 다시 학습하려면:  python tools/demo.py classify --retrain --n-train 40000 --n-val 2000
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.utils.data import DataLoader

from bpe import BPETokenizer
from configs import (BASIC_CONFIG, BASIC_DATA, LIGHT_CONFIG, LIGHT_DATA, SMOKE_CONFIG, SMOKE_DATA,
                     assert_vocab_match)
from finetune import (NSMCDataset, calc_accuracy_loader, last_token_logits, load_sentiment_jsonl,
                      prepare_for_classification, train_classifier_simple)
from model import GPTModel
from train import generate, load_checkpoint, text_to_token_ids, token_ids_to_text
from utils import get_device, set_seed

SCALES = {"smoke": (SMOKE_CONFIG, SMOKE_DATA), "light": (LIGHT_CONFIG, LIGHT_DATA),
          "basic": (BASIC_CONFIG, BASIC_DATA)}
DEVICE = get_device()


def load_backbone(scale):
    cfg, data = SCALES[scale]
    ckpt = ROOT / f"data/{scale}_ckpt.pth"
    if not ckpt.exists():
        sys.exit(f"{ckpt}가 없습니다. 먼저 {scale} 사전 학습을 실행하세요.")
    tok = BPETokenizer(vocab_size=data["vocab_size"]).load(ROOT / data["vocab_path"])
    assert_vocab_match(cfg, tok)
    model = GPTModel(cfg).to(DEVICE)
    load_checkpoint(model, None, ckpt, DEVICE)
    model.eval()
    return model, tok, cfg


def show_next_tokens(model, tok, prompt, k=10):
    """언어 모델의 본질: 앞 token들로 '다음 token 확률분포'를 낸다."""
    idx = text_to_token_ids(prompt, tok).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(idx)[0, -1], dim=-1)
    top = torch.topk(probs, k)
    print(f"\n'{prompt}' 다음 token 확률 (상위 {k}개, 전체 {len(probs)}개 중)")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        piece = tok.id_to_token[i].decode("utf-8", errors="replace")
        print(f"  {p * 100:5.1f}%  {piece!r:12}  {'#' * int(p * 100)}")


def show_generations(model, tok, cfg, prompt, n_tokens=40, seed=0):
    idx = text_to_token_ids(prompt, tok).to(DEVICE)
    ctx = cfg["context_length"]
    settings = [("greedy", 0.0, None), ("T=0.8 top-k 20", 0.8, 20), ("T=1.5 top-k 50", 1.5, 50)]
    print(f"\n프롬프트: {prompt}")
    for name, temp, k in settings:
        torch.manual_seed(seed)
        out = generate(model, idx, n_tokens, ctx, temperature=temp, top_k=k)
        text = token_ids_to_text(out, tok).replace("\n", " / ")
        print(f"  [{name:15}] {text}")


def load_or_train_classifier(scale, n_train=4000, n_val=800, epochs=3, retrain=False):
    backbone, tok, cfg = load_backbone(scale)
    clf = prepare_for_classification(backbone, num_classes=2).to(DEVICE)
    path = ROOT / f"data/{scale}_clf.pth"
    if path.exists() and not retrain:
        clf.load_state_dict(torch.load(path, map_location=DEVICE))
    else:
        reason = "다시 학습" if path.exists() else f"{path.name}가 없어 학습"
        print(f"분류 head를 {reason}합니다 (train {n_train}, val {n_val}, {epochs} epoch)...")
        set_seed(42)
        pad = tok.get_pad_id()
        rows = lambda split, n: load_sentiment_jsonl(ROOT / f"data/nsmc_sentiment_{split}.jsonl", limit=n)
        ds = lambda r: NSMCDataset(r, tok, max_length=cfg["context_length"], pad_token_id=pad)
        tr = DataLoader(ds(rows("train", n_train)), batch_size=16, shuffle=True, drop_last=True)
        va = DataLoader(ds(rows("val", n_val)), batch_size=64)
        opt = torch.optim.AdamW(clf.parameters(), lr=5e-4, weight_decay=0.1)
        train_classifier_simple(clf, tr, va, opt, DEVICE, num_epochs=epochs,
                                eval_freq=10**9, eval_iter=5, pad_token_id=pad)
        print(f"전체 val 정확도 {calc_accuracy_loader(va, clf, DEVICE, pad_token_id=pad) * 100:.1f}%")
        torch.save(clf.state_dict(), path)
        print(f"저장: {path}")
    clf.eval()
    return clf, tok, cfg


def classify(clf, tok, cfg, text):
    pad = tok.get_pad_id()
    ids = tok.encode(text)[:cfg["context_length"]]
    x = torch.tensor([ids + [pad] * (cfg["context_length"] - len(ids))], device=DEVICE)
    with torch.no_grad():
        p = torch.softmax(last_token_logits(clf, x, pad)[0], dim=-1)
    label = "긍정" if p[1] > p[0] else "부정"
    print(f"  {label}  (긍정 {p[1] * 100:5.1f}%)  {text}")


def main():
    ap = argparse.ArgumentParser(description="mini GPT 시연")
    ap.add_argument("mode", choices=["next", "generate", "classify", "interactive"])
    ap.add_argument("texts", nargs="*", help="프롬프트 또는 분류할 리뷰")
    ap.add_argument("--scale", choices=list(SCALES), default="light")
    ap.add_argument("--tokens", type=int, default=40, help="생성할 token 수")
    ap.add_argument("--retrain", action="store_true", help="저장된 분류 모델이 있어도 다시 학습")
    ap.add_argument("--n-train", type=int, default=4000, help="분류 학습 리뷰 수 (최대 약 13.8만)")
    ap.add_argument("--n-val", type=int, default=800, help="분류 검증 리뷰 수 (최대 약 1.2만)")
    ap.add_argument("--epochs", type=int, default=3, help="분류 학습 epoch")
    args = ap.parse_args()
    clf_opts = dict(n_train=args.n_train, n_val=args.n_val, epochs=args.epochs, retrain=args.retrain)
    texts = args.texts or ["이 영화는", "배우들 연기가", "스토리가"]

    if args.mode == "next":
        model, tok, _ = load_backbone(args.scale)
        for t in texts:
            show_next_tokens(model, tok, t)
    elif args.mode == "generate":
        model, tok, cfg = load_backbone(args.scale)
        for t in texts:
            show_generations(model, tok, cfg, t, args.tokens)
    elif args.mode == "classify":
        clf, tok, cfg = load_or_train_classifier(args.scale, **clf_opts)
        print()
        for t in (args.texts or ["정말 재밌고 감동적인 영화", "시간 아깝다 최악", "배우 연기는 좋은데 스토리가 별로"]):
            classify(clf, tok, cfg, t)
    else:
        model, tok, cfg = load_backbone(args.scale)
        clf, _, _ = load_or_train_classifier(args.scale, **clf_opts)
        print("\n문장을 입력하면 이어 쓰기와 감성 분류를 보여 줍니다. 빈 줄이면 종료.")
        while (line := input("\n> ").strip()):
            show_generations(model, tok, cfg, line, args.tokens)
            classify(clf, tok, cfg, line)


if __name__ == "__main__":
    main()
