# -*- coding: utf-8 -*-
"""
발표용 모델 비교: 같은 리뷰 10개를 4개 모델(기본/최종 × Light/Basic)에 넣고 감성 분류 결과 비교 (CPU).
src/ 는 건드리지 않음. 데모 페이지(playground/demo_app.py)가 이 파일의 함수를 씀.

실행 (저장소 폴더에서, 가상환경 켠 상태):
    python playground/compare_models.py prepare                    # 기본 Light·최종 Light·기본 Basic 분류 학습 → 저장
    python playground/compare_models.py prepare --only basic_final --basic-final data/basic_final.pth --basic-final-drop 0.0
    python playground/compare_models.py table                      # seed 42로 뽑은 10개 결과표 (README용)

모델
- light_default : 과제 기본 설정(LR 3e-4·dropout 0.1·5에폭)으로 영화 10만 자 사전 학습 (seed 42)
- light_final   : data/ckpts/best_stride32_lr0.0003_drop0.3.pth (영화 10만 자, stride 32·LR 3e-4·dropout 0.3·30에폭 중 최저 28에폭 val 4.661, stride_sweep.py --lr 3e-4 --save)
- light_data    : data/ckpts/best_stride32_lr0.0003_drop0.3_nsmc300k.pth (영화 30만 자, stride 32·LR 3e-4·dropout 0.3·30에폭 중 최저 30에폭 val 4.195, stride_sweep.py --chars 300000)
- basic_default : data/basic_ckpt.pth (노트북 Basic 기본 2에폭)
- basic_final   : --basic-final 로 지정 (state_dict 또는 save_checkpoint 형식 둘 다 가능)

분류 학습: 노트북 감성 분류 셀과 같은 조건 (train 4,000개·3에폭·LR 5e-4·마지막 블록+final_norm+출력층, seed 42)
분류 방식: 과제 기본(마지막 유효 토큰, POOL = "last")
          POOL = "mean" 으로 바꾸면 유효 토큰 평균 풀링 (mask_ablation.py 실험에서 test +4~5%p)
테스트 세트
- 일반: data/nsmc_sentiment_val.jsonl 에서 무작위 10개
- hard: playground/hard_sentiment.jsonl (반전·부정어·반어법 각 1,000개, 긍정·부정 반반) 에서 유형별 최소 3개씩 10개
  유형(type)은 화면 표시용이고 모델 입력에는 들어가지 않음
저장: data/compare10/clf_{이름}.pth (분류 모델 가중치), data/compare10/meta.json (설정·정확도)
"""
import argparse
import contextlib
import io
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "data" / "compare10"
HARD = ROOT / "playground" / "hard_sentiment.jsonl"
SEED = 42
FT = {"n_train": 4000, "n_test": 2000, "epochs": 3, "lr": 5e-4, "batch": 16}
NAMES = {"light_default": "기본 Light", "light_final": "최종 Light", "light_data": "데이터 확장 Light (영화 30만 자)",
         "basic_default": "기본 Basic", "basic_final": "최종 Basic", "basic_data": "데이터 확장 Basic"}
HARD_TYPES = ["반전", "부정어", "반어법"]
POOL = "last"   # "mean": 유효 토큰 평균 풀링 / "last": 마지막 유효 토큰 (과제 기본)


def _mean_logits(model, input_batch, pad_token_id=0):
    """padding을 뺀 위치별 logits 평균 (head가 선형이라 hidden 평균에 head를 적용한 것과 같음)"""
    import torch
    logits = model(input_batch)                               # (B, T, 2)
    m = (input_batch != pad_token_id).float()
    m[:, 0] = torch.where(m.sum(1) == 0, 1.0, m[:, 0])        # 전부 pad면 0번 위치 사용
    return (logits * m[..., None]).sum(1) / m.sum(1, keepdim=True)


if POOL == "mean":   # finetune.py는 수정하지 않고, 이 파일을 import하면 분류 함수만 바꿔 끼움
    import finetune as _ft
    _ft.last_token_logits = _mean_logits


# ───────────── 테스트 리뷰 뽑기 ─────────────
def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


_VAL = None


def pick_normal(rng, n=10):
    global _VAL
    if _VAL is None:
        _VAL = read_jsonl(ROOT / "data" / "nsmc_sentiment_val.jsonl")
    return [dict(r, type=None) for r in rng.sample(_VAL, n)]


def pick_hard(rng, n=10, per_type=3):
    """유형마다 최소 per_type개 + 나머지는 남은 것 중 무작위, 순서는 섞음"""
    rows = read_jsonl(HARD)
    picks = []
    for t in HARD_TYPES:
        picks += rng.sample([r for r in rows if r["type"] == t], per_type)
    rest = [r for r in rows if r not in picks]
    picks += rng.sample(rest, n - len(picks))
    rng.shuffle(picks)
    return picks


# ───────────── 모델 만들기 ─────────────
def load_weights(model, path):
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd)
    return model


def tokenizer_for(kind):
    from bpe import BPETokenizer
    from configs import LIGHT_DATA, BASIC_DATA
    d = LIGHT_DATA if kind == "light" else BASIC_DATA
    return BPETokenizer(vocab_size=d["vocab_size"]).load(ROOT / d["vocab_path"])


def config_for(name, drop=None):
    from configs import LIGHT_CONFIG, BASIC_CONFIG
    base = LIGHT_CONFIG if name.startswith("light") else BASIC_CONFIG
    d = {"light_final": 0.3, "light_data": 0.3}.get(name, base["drop_rate"]) if drop is None else drop
    return dict(base, drop_rate=d)


def pretrain_light_default(tok):
    """노트북 Light 학습과 같은 설정 (LIGHT_TRAIN). 가중치는 data/ckpts/light_default_ep5.pth"""
    import torch
    from configs import LIGHT_TRAIN
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_batch, calc_loss_loader
    from utils import set_seed

    cfg = config_for("light_default")
    ck = ROOT / "data" / "ckpts" / "light_default_ep5.pth"
    if ck.exists():
        return load_weights(GPTModel(cfg), ck)
    ctx = cfg["context_length"]
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")[:100_000]
    val = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")[:10_000]
    tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx,
                              drop_last=True, shuffle=True)
    va = create_dataloader_v1(val, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx,
                              drop_last=False, shuffle=False)
    set_seed(SEED)
    model = GPTModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"],
                            weight_decay=LIGHT_TRAIN["weight_decay"])
    model.train()
    for _ in range(LIGHT_TRAIN["num_epochs"]):
        for x, y in tr:
            opt.zero_grad()
            calc_loss_batch(x, y, model, "cpu").backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
            opt.step()
    model.eval()
    with torch.no_grad():
        print(f"  기본 Light 사전 학습 5에폭 끝 | val loss {calc_loss_loader(va, model, 'cpu'):.3f}")
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck)
    return model


def backbone_path(name, args=None):
    """생성(이어쓰기)에 쓸 사전학습 가중치 경로 (저장소 기준)"""
    return {"light_default": "data/ckpts/light_default_ep5.pth",
            "light_final": "data/ckpts/best_stride32_lr0.0003_drop0.3.pth",
            "light_data": "data/ckpts/best_stride32_lr0.0003_drop0.3_nsmc300k.pth",
            "basic_default": "data/basic_ckpt.pth"}.get(name) or (args.basic_final if args else None)


def backbone_for(name, tok, args):
    from model import GPTModel
    if name == "light_default":
        return pretrain_light_default(tok)
    if name in ("light_final", "light_data"):
        return load_weights(GPTModel(config_for(name)), ROOT / backbone_path(name))
    if name == "basic_default":
        return load_weights(GPTModel(config_for(name)), ROOT / "data" / "basic_ckpt.pth")
    if not args.basic_final:
        raise SystemExit("basic_final 은 --basic-final 경로가 필요함")
    return load_weights(GPTModel(config_for(name, args.basic_final_drop)), ROOT / args.basic_final)


# ───────────── 분류 학습·평가 ─────────────
def predict(model, tok, cfg, texts):
    from finetune import classify_review
    return [classify_review(t, model, tok, "cpu", max_length=cfg["context_length"],
                            pad_token_id=tok.get_pad_id()) for t in texts]


def accuracy(model, tok, cfg, rows):
    preds = predict(model, tok, cfg, [r["text"] for r in rows])
    return sum(p == ("긍정" if r["label"] == 1 else "부정") for p, r in zip(preds, rows)) / len(rows)


def hard_scores(model, tok, cfg):
    """hard 세트 전체 정확도 + 유형별 정확도"""
    rows = read_jsonl(HARD)
    out = {"hard_acc": accuracy(model, tok, cfg, rows), "hard_n": len(rows)}
    out["hard_by_type"] = {t: accuracy(model, tok, cfg, [r for r in rows if r["type"] == t]) for t in HARD_TYPES}
    return out


def prepare(name, args, meta):
    import torch
    from torch.utils.data import DataLoader
    from finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                          train_classifier_simple, calc_accuracy_loader)
    from utils import set_seed

    t0 = time.time()
    kind = "light" if name.startswith("light") else "basic"
    tok = tokenizer_for(kind)
    drop = args.basic_final_drop if name == "basic_final" else None
    cfg = config_for(name, drop)
    backbone = backbone_for(name, tok, args)
    ctx, pad = cfg["context_length"], tok.get_pad_id()
    rows = lambda f, n: load_sentiment_jsonl(ROOT / "data" / f, limit=n)
    set_seed(SEED)
    tr_dl = DataLoader(NSMCDataset(rows("nsmc_sentiment_train.jsonl", FT["n_train"]), tok, max_length=ctx,
                                   pad_token_id=pad), batch_size=FT["batch"], shuffle=True, drop_last=True)
    te_dl = DataLoader(NSMCDataset(rows("nsmc_sentiment_test.jsonl", FT["n_test"]), tok, max_length=ctx,
                                   pad_token_id=pad), batch_size=64, shuffle=False)
    model = prepare_for_classification(backbone, num_classes=2)
    opt = torch.optim.AdamW(model.parameters(), lr=FT["lr"], weight_decay=0.1)
    with contextlib.redirect_stdout(io.StringIO()):   # 학습 중 loss 출력은 숨김
        train_classifier_simple(model, tr_dl, tr_dl, opt, "cpu", num_epochs=FT["epochs"],
                                eval_freq=10**9, eval_iter=1, pad_token_id=pad)
    model.eval()
    test_acc = calc_accuracy_loader(te_dl, model, "cpu", pad_token_id=pad)
    torch.save(model.state_dict(), OUT / f"clf_{name}.pth")
    meta[name] = {"kind": kind, "drop_rate": cfg["drop_rate"], "pool": POOL, "test_acc": test_acc,
                  "backbone": backbone_path(name, args), **hard_scores(model, tok, cfg)}
    print(f"  {NAMES[name]}: test 2,000개 {test_acc*100:.1f}% | hard {meta[name]['hard_n']:,}개 "
          f"{meta[name]['hard_acc']*100:.1f}% | {time.time()-t0:.0f}초")


def lm_scores(gen, tok, cfg, n_chars=10_000):
    """사전학습 모델의 영화 val 앞 1만 자 val loss(토큰당 nats)와 BPC(글자당 비트, 토크나이저가 달라도 비교 가능)"""
    import math
    import torch
    from dataset import create_dataloader_v1
    text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")[:n_chars]
    ctx = cfg["context_length"]
    dl = create_dataloader_v1(text, tok, batch_size=8, max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in dl:
            tot += torch.nn.functional.cross_entropy(gen(x).flatten(0, 1), y.flatten(), reduction="sum").item()
            n += y.numel()
    loss = tot / n
    return {"val_loss": loss, "bpc": loss * len(tok.encode(text)) / len(text) / math.log(2)}


def load_all():
    """저장된 분류 모델 전부 불러오기 → {이름: (model, tok, cfg, meta)}"""
    from model import GPTModel
    from finetune import prepare_for_classification
    meta = json.load(open(OUT / "meta.json", encoding="utf-8"))
    toks, out = {}, {}
    for name in NAMES:
        if name not in meta:
            continue
        m = meta[name]
        tok = toks.setdefault(m["kind"], tokenizer_for(m["kind"]))
        cfg = config_for(name, m["drop_rate"])
        model = prepare_for_classification(GPTModel(cfg), num_classes=2)
        load_weights(model, OUT / m.get("clf", f"clf_{name}.pth")).eval()   # meta에 clf 파일명이 있으면 그것 사용
        gen = load_weights(GPTModel(cfg), ROOT / (m.get("backbone") or backbone_path(name))).eval()
        m = {**m, **lm_scores(gen, tok, cfg)}   # 체크포인트가 바뀌어도 서버 재시작 시 다시 계산
        out[name] = (model, tok, cfg, m, gen)
    return out


def prompt_of(text, max_words=4):
    """리뷰 앞부분(어절 절반, 최대 4어절)을 이어쓰기 프롬프트로 사용"""
    w = text.split()
    return " ".join(w[:max(1, min(max_words, (len(w) + 1) // 2))])


GEN = {"temperature": 0.8, "top_k": 50, "top_p": 1.0}   # 데모 기본 생성 설정


def sample_ids(gen, ids, cfg, max_new, temperature=0.8, top_k=50, top_p=1.0):
    """temperature 0 이면 greedy. top_k 0 이면 끔, top_p 1.0 이면 끔 (둘 다 주면 top-k 후 top-p)"""
    import torch
    for _ in range(max_new):
        with torch.no_grad():
            logits = gen(ids[:, -cfg["context_length"]:])[:, -1, :]
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k and top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p < 1.0:
                sl, si = torch.sort(logits, descending=True)
                cp = torch.softmax(sl, -1).cumsum(-1)
                drop = cp - torch.softmax(sl, -1) > top_p          # 누적확률이 p를 넘은 뒤의 후보 제거 (첫 후보는 항상 남김)
                sl = sl.masked_fill(drop, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(-1, si, sl)
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        ids = torch.cat([ids, nxt], 1)
    return ids


def continue_text(gen, tok, cfg, prompt, seed, max_new=25, **opt):
    """사전학습 모델로 프롬프트 이어쓰기 (행마다 seed 고정 → 모델끼리 같은 조건)"""
    import torch
    torch.manual_seed(seed)
    ids = torch.tensor(tok.encode(prompt)).unsqueeze(0)
    out = sample_ids(gen, ids, cfg, max_new, **{**GEN, **opt})
    return tok.decode(out[0, ids.shape[1]:].tolist()).replace("\n", " ")


def run_test(models, picks, gen_seed=0, **gen_opt):
    """picks를 모든 모델에 넣은 결과 → {이름: {preds, gens, prompts, hit, test_acc, hard_acc}}"""
    res = {}
    prompts = [prompt_of(r["text"]) for r in picks]
    for name, (model, tok, cfg, m, gen) in models.items():
        preds = predict(model, tok, cfg, [r["text"] for r in picks])
        gens = [continue_text(gen, tok, cfg, p, gen_seed + i, **gen_opt) for i, p in enumerate(prompts)]
        hit = sum(p == ("긍정" if r["label"] == 1 else "부정") for p, r in zip(preds, picks))
        res[name] = {"preds": preds, "gens": gens, "prompts": prompts, "hit": hit, "test_acc": m["test_acc"], "val_acc": m.get("val_acc", m["test_acc"]),
                     "hard_acc": m["hard_acc"], "hard_n": m.get("hard_n", 100), "hard_by_type": m.get("hard_by_type", {}),
                     "val_loss": m["val_loss"], "bpc": m["bpc"]}
    return res


def md_table(picks, res, hard):
    order = list(res)
    head = "| # | " + ("유형 | " if hard else "") + "리뷰 | 정답 | " + " | ".join(NAMES[k] for k in order) + " |"
    lines = [head, "|---|" + ("---|" if hard else "") + "---|---|" + "---|" * len(order)]
    for i, r in enumerate(picks):
        ans = "긍정" if r["label"] == 1 else "부정"
        cells = [("✅ " if res[k]["preds"][i] == ans else "❌ ") + res[k]["preds"][i] for k in order]
        typ = f"{r['type']} | " if hard else ""
        lines.append(f"| {i+1} | {typ}{r['text'].replace('|', '/')} | {ans} | " + " | ".join(cells) + " |")
    pad = "| | " + ("| " if hard else "")
    lines.append(pad + "**10개 중 맞힘** | | " + " | ".join(f"**{res[k]['hit']}/10**" for k in order) + " |")
    if hard:
        n = res[order[0]]["hard_n"]
        lines.append(pad + f"**hard {n:,}개 정확도** | | " + " | ".join(f"**{res[k]['hard_acc']*100:.1f}%**" for k in order) + " |")
        for t in HARD_TYPES:
            lines.append(pad + f"└ {t} | | " + " | ".join(f"{res[k]['hard_by_type'][t]*100:.1f}%" for k in order) + " |")
    else:
        lines.append(pad + "**test 2,000개 정확도** | | " + " | ".join(f"**{res[k]['test_acc']*100:.1f}%**" for k in order) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "rescore", "table"])
    ap.add_argument("--only", nargs="+", choices=list(NAMES), default=["light_default", "light_final", "basic_default"])
    ap.add_argument("--basic-final", help="최종 Basic 가중치 경로 (저장소 기준 상대경로)")
    ap.add_argument("--basic-final-drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prepare":
        mf = OUT / "meta.json"
        meta = json.load(open(mf, encoding="utf-8")) if mf.exists() else {}
        for name in a.only:
            print(f"===== {NAMES[name]} =====")
            prepare(name, a, meta)
            json.dump(meta, open(mf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    models = load_all()
    if a.cmd == "rescore":   # hard 세트를 바꿨을 때: 학습 없이 hard 정확도만 다시 계산
        mf = OUT / "meta.json"
        meta = json.load(open(mf, encoding="utf-8"))
        for name, (model, tok, cfg, m, gen) in models.items():
            meta[name].update(hard_scores(model, tok, cfg))
            m.update(meta[name])
            print(f"  {NAMES[name]}: hard {meta[name]['hard_n']:,}개 {meta[name]['hard_acc']*100:.1f}% | "
                  + " / ".join(f"{t} {v*100:.1f}%" for t, v in meta[name]["hard_by_type"].items()))
        json.dump(meta, open(mf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md = []
    for hard in (False, True):
        rng = random.Random(a.seed)
        picks = pick_hard(rng) if hard else pick_normal(rng)
        md.append(("### 테스트(hard)\n\n" if hard else "### 테스트\n\n") + md_table(picks, run_test(models, picks), hard))
    (OUT / "table.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n\n".join(md))


if __name__ == "__main__":
    main()
