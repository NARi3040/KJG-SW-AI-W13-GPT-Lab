# -*- coding: utf-8 -*-
"""NSMC + 한국어 위키백과로 더 큰 사전 학습을 실행합니다.

준비:
    python tools/fetch_wiki.py --chars 3000000

사용:
    python tools/train_extra.py --chars 4000000 --epochs 1
    python tools/train_extra.py --config light --batch-size 16 --lr 3e-4

기본값은 제공된 Light vocabulary(1000)와 LIGHT_CONFIG를 씁니다.
wiki 파일이 없으면 NSMC만으로 학습합니다. token ID는 data/extra_ids_*.npz에 캐시되어
두 번째 실행부터는 encode를 건너뜁니다(--rebuild-cache로 무효화).
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

_TOKENIZER = None


def _init_worker(vocab_path):
    global _TOKENIZER
    from bpe import BPETokenizer

    _TOKENIZER = BPETokenizer().load(vocab_path)


def _encode_line(line):
    return _TOKENIZER.encode(line)


def encode_corpus(vocab_path, text, workers):
    lines = [line for line in text.splitlines() if line.strip()]
    with Pool(workers, initializer=_init_worker, initargs=(str(vocab_path),)) as pool:
        ids = []
        for encoded in pool.imap(_encode_line, lines, chunksize=64):
            ids.extend(encoded)
    return np.asarray(ids, dtype=np.int32)


class TokenDataset(Dataset):
    """미리 encode한 token ID 위에서 (input, target) 슬라이딩 윈도를 만듭니다."""

    def __init__(self, ids, context_length, stride=None):
        self.ids = torch.from_numpy(ids).long()
        self.ctx = context_length
        self.stride = stride or context_length

    def __len__(self):
        return max(0, (len(self.ids) - self.ctx - 1) // self.stride + 1)

    def __getitem__(self, i):
        start = i * self.stride
        return (self.ids[start:start + self.ctx],
                self.ids[start + 1:start + self.ctx + 1])


def read_text(path, limit=None):
    if not Path(path).exists():
        return ""
    text = Path(path).read_text(encoding="utf-8")
    return text if limit is None else text[:limit]


def main():
    from bpe import BPETokenizer
    from configs import BASIC_CONFIG, LIGHT_CONFIG, PLUS_CONFIG, SMOKE_CONFIG, assert_vocab_match
    from model import GPTModel
    from train import (calc_loss_batch, calc_loss_loader, generate, save_checkpoint,
                       text_to_token_ids, token_ids_to_text, train_model_simple)
    from utils import get_device, set_seed

    configs = {"smoke": SMOKE_CONFIG, "light": LIGHT_CONFIG,
               "basic": BASIC_CONFIG, "plus": PLUS_CONFIG}
    default_vocab = {"smoke": "data/nsmc_bpe_vocab_smoke.json",
                     "light": "data/nsmc_bpe_vocab_light.json",
                     "basic": "data/nsmc_bpe_vocab_basic.json",
                     "plus": "data/nsmc_bpe_vocab_basic.json"}

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=configs, default="light")
    ap.add_argument("--vocab", default=None, help="기본: config에 맞는 제공 vocabulary")
    ap.add_argument("--chars", type=int, default=4_000_000, help="학습 텍스트 최대 문자 수")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt", default="data/extra_ckpt.pth")
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    device = get_device()
    cfg = configs[args.config]
    vocab_path = Path(args.vocab or default_vocab[args.config])
    if not vocab_path.exists():
        raise SystemExit(f"vocabulary가 없습니다: {vocab_path}\n"
                         f"  Basic은 먼저 vocabulary를 학습해야 합니다.")
    tokenizer = BPETokenizer().load(vocab_path)
    assert_vocab_match(cfg, tokenizer)
    print(f"device {device} | config {args.config} | vocab {len(tokenizer.id_to_token)} | "
          f"params {sum(p.numel() for p in GPTModel(cfg).parameters()):,}")

    nsmc = read_text("data/nsmc_lm_train.txt", limit=args.chars)
    wiki = read_text("data/wiki_lm_train.txt", limit=max(0, args.chars - len(nsmc)))
    corpus = nsmc + ("\n" + wiki if wiki else "")
    val_text = read_text("data/nsmc_lm_val.txt") + "\n" + read_text("data/wiki_lm_val.txt")
    print(f"train {len(corpus):,}자 (nsmc {len(nsmc):,} + wiki {len(wiki):,}) / "
          f"val {len(val_text):,}자")

    cache = ROOT / "data" / f"extra_ids_{args.config}_{len(corpus)}.npz"
    if cache.exists() and not args.rebuild_cache:
        data = np.load(cache)
        train_ids, val_ids = data["train"], data["val"]
        print(f"cache 사용: {cache.name}")
    else:
        t0 = time.time()
        print(f"encode 중 (workers {args.workers}) ...", flush=True)
        train_ids = encode_corpus(vocab_path, corpus, args.workers)
        val_ids = encode_corpus(vocab_path, val_text, args.workers)
        np.savez(cache, train=train_ids, val=val_ids)
        print(f"encode {time.time() - t0:.1f}초 | train {len(train_ids):,} / "
              f"val {len(val_ids):,} tokens -> {cache.name}")

    ctx = cfg["context_length"]
    train_loader = DataLoader(TokenDataset(train_ids, ctx), batch_size=args.batch_size,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(TokenDataset(val_ids, ctx), batch_size=args.batch_size,
                            shuffle=False, drop_last=False)

    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    val_batch = next(iter(val_loader))
    with torch.no_grad():
        initial = calc_loss_batch(val_batch[0], val_batch[1], model, device).item()
    print(f"초기 val loss {initial:.3f} | ln(vocab) {np.log(cfg['vocab_size']):.3f} | "
          f"steps/epoch {len(train_loader):,}")

    history = train_model_simple(
        model, train_loader, val_loader, optimizer, device, num_epochs=args.epochs,
        eval_freq=args.eval_every, eval_iter=10, start_context="이 영화는",
        tokenizer=tokenizer, grad_clip=1.0, ckpt_path=args.ckpt)
    train_losses, val_losses, tokens_seen = history
    if val_losses:
        print(f"val loss {initial:.3f} -> {val_losses[-1]:.3f} | "
              f"tokens seen {tokens_seen[-1]:,}")
    final = calc_loss_loader(val_loader, model, device, num_batches=20)
    print(f"최종 val loss {final:.3f}")
    save_checkpoint(model, optimizer, args.ckpt)
    print(f"checkpoint: {args.ckpt}")

    model.eval()
    prompt = text_to_token_ids("이 영화는", tokenizer).to(device)
    out = generate(model, prompt, 40, ctx, temperature=0.8, top_k=20)
    print("[생성]", token_ids_to_text(out, tokenizer))


if __name__ == "__main__":
    main()
