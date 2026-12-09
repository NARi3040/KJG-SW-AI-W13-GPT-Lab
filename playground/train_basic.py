# -*- coding: utf-8 -*-
"""Basic 권장값 학습 (seed 42, 매 에폭 val 전체 평가 + 최저 에폭 가중치 저장)
구조·context(128)·batch(16)는 Basic 기본값 그대로. val = nsmc_lm_val.txt 전체 (README Basic 기본 6.805와 같은 기준)
실행: python playground/train_basic.py --lr 1e-3 --drop 0.1 --epochs 4 --data nsmc steam:1000000 shop:500000
      --data 생략 시 영화 전체(nsmc_lm_train.txt). "출처:글자수"는 앞에서 줄 단위로 자름, 글자수 생략 시 전체
결과: data/ckpts/basic_<NAME>.pth (끝), best_basic_<NAME>.pth (최저), basic_<NAME>_hist.json"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from bpe import BPETokenizer
from configs import BASIC_CONFIG, BASIC_TRAIN, BASIC_DATA
from dataset import create_dataloader_v1
from model import GPTModel
from train import calc_loss_loader, calc_loss_batch
from utils import set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--data", nargs="+", default=["nsmc"])
ap.add_argument("--time-steps", type=int, default=0, help="이 스텝 수만 돌려 시간 재고 종료")
A = ap.parse_args()
SRC = {"nsmc": "nsmc_lm_train.txt", "shop": "shopping_lm_train.txt", "steam": "steam_lm_train.txt"}
def head_lines(text, n):
    if n is None or n >= len(text): return text
    cut = text[:n]; return cut[: cut.rfind("\n") + 1] if "\n" in cut else cut
def short(n): return f"{int(n)//10000}만" if n else "all"
parts = [(s, int(n) if n else None) for s, _, n in (d.partition(":") for d in A.data)]
NAME = "+".join(f"{s}{short(n)}" for s, n in parts) + f"_lr{A.lr:g}_drop{A.drop:g}_ep{A.epochs}"
tok = BPETokenizer(vocab_size=BASIC_DATA["vocab_size"]).load(ROOT / BASIC_DATA["vocab_path"])
corpus = "".join(head_lines((ROOT / "data" / SRC[s]).read_text(encoding="utf-8"), n) for s, n in parts)
val = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
ctx, bs = BASIC_CONFIG["context_length"], BASIC_TRAIN["batch_size"]
t0 = time.time()
tr = create_dataloader_v1(corpus, tok, batch_size=bs, max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
va = create_dataloader_v1(val, tok, batch_size=bs, max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
print(f"{NAME}: {len(corpus):,}자, {len(tr)} steps/epoch, 토큰화 {time.time()-t0:.0f}초", flush=True)
set_seed(42)
model = GPTModel(dict(BASIC_CONFIG, drop_rate=A.drop))
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=BASIC_TRAIN["weight_decay"])
def evaluate():
    model.eval()
    with torch.no_grad(): v = calc_loss_loader(va, model, "cpu")
    model.train(); return v
if A.time_steps:
    t1 = time.time()
    for i, (x, y) in enumerate(tr):
        if i == A.time_steps: break
        opt.zero_grad(); calc_loss_batch(x, y, model, "cpu").backward(); opt.step()
    s = (time.time() - t1) / A.time_steps; t2 = time.time(); evaluate()
    print(f"step {s:.3f}s → 에폭 {s*len(tr)/60:.1f}분, val 평가 {time.time()-t2:.0f}초"); sys.exit()
hist = {"epoch": [0], "val": [evaluate()]}; best = (9e9, 0); t0 = time.time()
out = ROOT / "data" / "ckpts"
for ep in range(1, A.epochs + 1):
    for x, y in tr:
        opt.zero_grad(); calc_loss_batch(x, y, model, "cpu").backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=BASIC_TRAIN["grad_clip"]); opt.step()
    v = evaluate(); hist["epoch"].append(ep); hist["val"].append(v)
    if v < best[0]:
        best = (v, ep); torch.save(model.state_dict(), out / f"best_basic_{NAME}.pth")
    json.dump({"lr": A.lr, "drop": A.drop, "data": A.data, "chars": len(corpus), "steps_per_epoch": len(tr), **hist,
               "best_val": best[0], "best_epoch": best[1]}, open(out / f"basic_{NAME}_hist.json", "w"))
    print(f"ep {ep} val {v:.3f} (BPC {v*0.8485:.2f}) | {time.time()-t0:.0f}s", flush=True)
torch.save(model.state_dict(), out / f"basic_{NAME}.pth")
print("done best", best)
