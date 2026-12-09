# -*- coding: utf-8 -*-
"""하이퍼파라미터 비교 실험용 스크립트.
같은 step 수, 같은 검증 데이터(NSMC val)로 돌려서 val loss를 공정하게 비교함.
예) python experiments/run_exp.py --name lr1e-3 --lr 1e-3
"""
import argparse, json, math, os, sys, time, hashlib
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bpe import BPETokenizer
from src.model import GPTModel
from src.train import calc_loss_batch
from src.utils import set_seed, count_parameters

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--data", default="nsmc", help="nsmc | mix(NSMC+쇼핑+스팀)")
p.add_argument("--chars", type=int, default=100_000, help="학습에 쓸 글자 수")
p.add_argument("--vocab", default="light", help="smoke|light|basic")
p.add_argument("--ctx", type=int, default=64)
p.add_argument("--emb", type=int, default=128)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--drop", type=float, default=0.1)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--steps", type=int, default=800)
p.add_argument("--warmup", type=int, default=0, help="0이면 warmup·cosine 없이 고정 lr")
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--seed", type=int, default=123)
a = p.parse_args()

CACHE = ROOT / "experiments" / "cache"; CACHE.mkdir(exist_ok=True)
tok = BPETokenizer(); tok.load(ROOT / f"data/nsmc_bpe_vocab_{a.vocab}.json")

def load_text(kind, chars):
    if kind == "nsmc":
        return (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:chars]
    # mix: 세 출처를 같은 비율로 섞음 (줄 단위로 번갈아)
    srcs = [(ROOT / f"data/{n}_lm_train.txt").read_text(encoding="utf-8").splitlines()
            for n in ("nsmc", "shopping", "steam")]
    out, n, i = [], 0, 0
    while n < chars:
        line = srcs[i % 3][i // 3]; out.append(line); n += len(line) + 1; i += 1
    return "\n".join(out)[:chars]

def encode_cached(text, tag):
    key = hashlib.md5((a.vocab + text).encode()).hexdigest()[:10]
    f = CACHE / f"{tag}_{a.vocab}_{key}.pt"
    if f.exists(): return torch.load(f)
    # 줄 단위 캐시로 같은 줄 재인코딩을 줄임
    ids = []
    for line in text.split("\n"):
        ids += tok.encode(line + "\n")
    t = torch.tensor(ids, dtype=torch.long); torch.save(t, f); return t

t0 = time.time()
train_ids = encode_cached(load_text(a.data, a.chars), f"train_{a.data}_{a.chars}")
val_ids = encode_cached((ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[:20_000], "val_nsmc20k")
enc_sec = time.time() - t0

def windows(ids, ctx):
    n = (len(ids) - 1) // ctx
    x = ids[: n * ctx].view(n, ctx); y = ids[1 : n * ctx + 1].view(n, ctx); return x, y

set_seed(a.seed)
Xtr, Ytr = windows(train_ids, a.ctx); Xva, Yva = windows(val_ids, a.ctx)
cfg = {"vocab_size": len(tok), "context_length": a.ctx, "emb_dim": a.emb, "n_heads": a.heads,
       "n_layers": a.layers, "drop_rate": a.drop, "qkv_bias": False}
model = GPTModel(cfg); dev = "cpu"
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

def lr_at(s):
    if a.warmup <= 0: return a.lr
    if s < a.warmup: return a.lr * (s + 1) / a.warmup
    pr = (s - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr)))

@torch.no_grad()
def eval_loss(X, Y, max_b=40):
    model.eval(); ls = []
    for i in range(0, min(len(X), max_b * a.bs), a.bs):
        ls.append(calc_loss_batch(X[i:i+a.bs], Y[i:i+a.bs], model, dev).item())
    model.train(); return sum(ls) / len(ls)

hist = []; g = torch.Generator().manual_seed(a.seed); perm = torch.randperm(len(Xtr), generator=g); pos = 0; ep = 0
t1 = time.time()
for s in range(a.steps):
    if pos + a.bs > len(perm):
        perm = torch.randperm(len(Xtr), generator=g); pos = 0; ep += 1
    idx = perm[pos:pos+a.bs]; pos += a.bs
    for gr in opt.param_groups: gr["lr"] = lr_at(s)
    opt.zero_grad(); loss = calc_loss_batch(Xtr[idx], Ytr[idx], model, dev); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if s % a.eval_every == 0 or s == a.steps - 1:
        tr, va = eval_loss(Xtr, Ytr), eval_loss(Xva, Yva)
        hist.append({"step": s, "train": round(tr, 4), "val": round(va, 4)})
        print(f"step {s:5d}  train {tr:.3f}  val {va:.3f}", flush=True)

res = {"name": a.name, **vars(a), "params": count_parameters(model), "train_tokens": len(train_ids),
       "windows": len(Xtr), "epochs_seen": round(a.steps * a.bs / len(Xtr), 2),
       "final_train": hist[-1]["train"], "final_val": hist[-1]["val"],
       "best_val": min(h["val"] for h in hist), "gap": round(hist[-1]["val"] - hist[-1]["train"], 4),
       "enc_sec": round(enc_sec, 1), "train_sec": round(time.time() - t1, 1), "hist": hist}
with open(ROOT / "experiments" / "results.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(res, ensure_ascii=False) + "\n")
print(f"== {a.name}: val {res['final_val']} (best {res['best_val']}), gap {res['gap']}, "
      f"epochs {res['epochs_seen']}, {res['train_sec']}s")
