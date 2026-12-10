"""methods.md 실험(Ⅲ) 학습. 사용: python playground/sweep.py [--check] [실험명 ...]  (실험명: RUNS의 key, 생략하면 전부)"""
import argparse
import functools
import json
import math
import os
import sys
import types
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bpe import BPETokenizer
from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN, assert_vocab_match
from dataset import GPTDatasetV1
from model import FeedForward, GPTModel, LayerNorm
from train import calc_loss_batch, calc_loss_loader
from utils import count_parameters, get_device, set_seed

DATA = ROOT / "data"
SOURCES = {"nsmc": "nsmc_lm_train.txt", "shopping": "shopping_lm_train.txt", "steam": "steam_lm_train.txt",
           "wiki": "wiki_lm_train.txt", "namu": "plus32/train_namu.txt"}
MOVIE = {"nsmc": 100_000}

RUNS = {
    "sweep": {f"lr{s}": {"lr": float(s)} for s in ("1e-4", "3e-4", "1e-3", "3e-3")},
    "block_order": {b: {"block": b} for b in ("attn_ffn", "ffn_attn", "parallel", "macaron", "macaron_half")},
    # emb64/32는 12에폭에서 덜 수렴해 36에폭. 1~12에폭 값이 12에폭 비교에 해당함.
    "model_size": {"emb128": {"emb": 128}, "emb64": {"emb": 64, "epochs": 36}, "emb32": {"emb": 32, "epochs": 36}},
    "data_mix": {
        "movie10": {},
        "mix11": {"data": {"nsmc": 100_000, "shopping": 100_000}},
        "mix111": {"data": {"nsmc": 100_000, "shopping": 100_000, "steam": 100_000}},
        "shopping10": {"data": {"shopping": 100_000}},
        "steam10": {"data": {"steam": 100_000}},
        "shopping30": {"data": {"shopping": 300_000}},
        "steam30": {"data": {"steam": 300_000}},
        "mix70": {"data": {"nsmc": 100_000, "shopping": 300_000, "steam": 300_000}},
        "wiki10": {"data": {"wiki": 100_000}},
        "namu10": {"data": {"namu": 100_000}},
        "wiki30": {"data": {"wiki": 300_000}},
        "namu30": {"data": {"namu": 300_000}},
        "mix130": {"data": {"nsmc": 100_000, "shopping": 300_000, "steam": 300_000, "wiki": 300_000, "namu": 300_000}},
    },
    "dropout": {f"drop{p}": {"drop": p, "lr": 3e-3} for p in (0.0, 0.1, 0.2, 0.3)},
}


def settings(overrides):
    return {"lr": 3e-4, "epochs": 12, "emb": 128, "drop": 0.1, "block": "attn_ffn", "data": MOVIE, **overrides}


def head(path, n_chars):
    with path.open(encoding="utf-8") as f:  # 나무위키는 6GB라 필요한 만큼만 읽음
        text = f.read(n_chars)
    if len(text) < n_chars:
        raise ValueError(f"{path}: {len(text):,}자뿐이라 {n_chars:,}자를 자를 수 없음")
    return text[:n_chars]


def head_lines(path, n_chars):
    """앞에서부터 온전한 줄만, n_chars를 넘지 않게 자릅니다."""
    cut = head(path, n_chars + 1)
    return cut[:cut.rindex("\n")]


@functools.cache
def tokenizer():
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(str(ROOT / LIGHT_DATA["vocab_path"]))
    assert_vocab_match(LIGHT_CONFIG, tok)
    return tok


@functools.cache
def dataset(sources):
    """sources: ((출처, 글자 수), ...). 영화 단독은 기존 Light와 같은 corpus[:N], 나머지는 줄 단위."""
    movie_only = [s for s, _ in sources] == ["nsmc"]
    cut = head if movie_only else head_lines
    text = "\n".join(cut(DATA / SOURCES[s], n) for s, n in sources)
    ctx = LIGHT_CONFIG["context_length"]
    return GPTDatasetV1(text, tokenizer(), ctx, ctx)


@functools.cache
def val_dataset():
    ctx = LIGHT_CONFIG["context_length"]
    return GPTDatasetV1(head(DATA / "nsmc_lm_val.txt", 10_000), tokenizer(), ctx, ctx)


def ffn_attn(self, x):
    x = x + self.drop_shortcut(self.ff(self.norm2(x)))
    return x + self.drop_shortcut(self.att(self.norm1(x)))


def parallel(self, x):
    return x + self.drop_shortcut(self.att(self.norm1(x))) + self.drop_shortcut(self.ff(self.norm2(x)))


def macaron(self, x):
    x = x + 0.5 * self.drop_shortcut(self.ff(self.norm2(x)))
    x = x + self.drop_shortcut(self.att(self.norm1(x)))
    return x + 0.5 * self.drop_shortcut(self.ff2(self.norm3(x)))


def half_ffn(emb):
    ff = FeedForward({"emb_dim": emb})
    ff.layers[0] = torch.nn.Linear(emb, 2 * emb)
    ff.layers[2] = torch.nn.Linear(2 * emb, emb)
    return ff


def build_model(s):
    cfg = dict(LIGHT_CONFIG, emb_dim=s["emb"], drop_rate=s["drop"])
    set_seed(42)
    model = GPTModel(cfg)
    # 기본 모델을 만든 뒤에 바꿔야 공유하는 가중치의 시작값이 모두 같음.
    forward = {"ffn_attn": ffn_attn, "parallel": parallel, "macaron": macaron, "macaron_half": macaron}
    if s["block"] != "attn_ffn":
        for block in model.trf_blocks:
            if s["block"].startswith("macaron"):
                half = s["block"] == "macaron_half"
                if half:
                    block.ff = half_ffn(s["emb"])
                block.ff2 = half_ffn(s["emb"]) if half else FeedForward(cfg)
                block.norm3 = LayerNorm(s["emb"])
            block.forward = types.MethodType(forward[s["block"]], block)
    return model


def train(exp, name, device):
    out = DATA / exp / f"{name}.json"
    s = settings(RUNS[exp][name])
    if out.exists():
        print(f"SKIP {exp}/{name} (결과 있음: {out})")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dataset(tuple(s["data"].items()))
    batch = LIGHT_TRAIN["batch_size"]
    model = build_model(s).to(device)
    # 전용 generator: 모델 구조가 달라도 배치 순서가 같음.
    loader = DataLoader(data, batch, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(42))
    train_eval = DataLoader(data, batch)
    val = DataLoader(val_dataset(), batch)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=LIGHT_TRAIN["weight_decay"])

    history, seen, best = [], 0, math.inf
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            calc_loss_batch(x, y, model, device).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), LIGHT_TRAIN["grad_clip"])
            opt.step()
            seen += x.numel()
        model.eval()
        with torch.no_grad():
            train_loss = calc_loss_loader(train_eval, model, device)
            val_loss = calc_loss_loader(val, model, device)
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise RuntimeError(f"{exp}/{name} epoch {epoch}: loss가 유한하지 않음 ({train_loss}, {val_loss})")
        history.append({"epoch": epoch, "tokens_seen": seen, "train": train_loss, "val": val_loss})
        print(f"{exp}/{name} ep{epoch:02d} train {train_loss:.3f} val {val_loss:.3f}", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), out.with_suffix(".pth"))

    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"settings": s, "params": count_parameters(model),
                               "history": history}, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)


def check():
    """학습 없이 데이터·모델 구성만 확인합니다 (CPU)."""
    for name, n in (("attn_ffn", 660_224), ("ffn_attn", 660_224), ("parallel", 660_224),
                    ("macaron", 924_160), ("macaron_half", 660_992)):
        model = build_model(settings({"block": name}))
        assert count_parameters(model) == n, (name, count_parameters(model))
        assert torch.equal(model.tok_emb.weight, build_model(settings({})).tok_emb.weight), name
        assert model(torch.zeros(1, 8, dtype=torch.long)).shape == (1, 8, 1000), name
        print(f"PASS block {name} params {n:,}")
    for emb in (64, 32):
        print(f"INFO emb{emb} params {count_parameters(build_model(settings({'emb': emb}))):,}")
    for name, o in RUNS["data_mix"].items():
        s = settings(o)
        print(f"PASS data {name}: {len(dataset(tuple(s['data'].items()))) * 64:,} tokens/epoch")
    base = len(dataset(tuple(MOVIE.items()))) * 64
    assert base == 82_048, f"영화 10만 자 토큰 수 {base:,} != methods.md의 82,048"
    print(f"PASS val {len(val_dataset())} samples")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="*", help=", ".join(RUNS))
    ap.add_argument("--check", action="store_true", help="학습 없이 구성만 확인")
    args = ap.parse_args()
    unknown = set(args.experiments) - set(RUNS)
    if unknown:
        ap.error(f"모르는 실험: {', '.join(sorted(unknown))}")
    if args.check:
        check()
    else:
        device = get_device()
        print("device:", device)
        for exp in args.experiments or RUNS:
            for name in RUNS[exp]:
                train(exp, name, device)
