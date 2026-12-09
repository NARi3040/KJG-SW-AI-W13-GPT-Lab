# -*- coding: utf-8 -*-
"""Light 한 설정을 정해진 에폭까지 학습해 끝 가중치 저장 (seed 42, 실험 스크립트와 같은 순서)
실행: python playground/train_light.py --lr 3e-3 --drop 0.3 --epochs 9 [--head-lines]"""
import argparse
import json, sys, time, copy
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import torch
from bpe import BPETokenizer
from configs import LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA
from dataset import create_dataloader_v1
from model import GPTModel
from train import calc_loss_loader, calc_loss_batch
from utils import set_seed
ap = argparse.ArgumentParser(); ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--drop", type=float, default=0.3)
ap.add_argument("--epochs", type=int, default=9); ap.add_argument("--head-lines", action="store_true", help="best_combo.py처럼 줄 단위로 자르기")
ap.add_argument("--data", nargs="+", default=None, help='data_mix 방식 "출처:글자수", 예: nsmc shop:300000 steam:300000')
A = ap.parse_args(); LR, DROP, EPOCHS = A.lr, A.drop, A.epochs
NAME = (("mix_" + "+".join(d.replace(":300000", "300k") for d in A.data) + "_") if A.data else "") + f"lr{LR:g}_drop{DROP}_ep{EPOCHS}"
def head_lines(text, n):
    cut = text[:n]; return cut[: cut.rfind("\n") + 1] if "\n" in cut else cut
tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
raw = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
SRC = {"nsmc": "nsmc_lm_train.txt", "shop": "shopping_lm_train.txt", "steam": "steam_lm_train.txt"}
if A.data:   # data_mix_sweep.py / finetune_all.py 와 같은 방식 (출처별 앞에서 줄 단위로 자름)
    corpus = "".join(head_lines((ROOT / "data" / SRC[src]).read_text(encoding="utf-8"), int(n) if n else 100_000)
                     for src, _, n in (d.partition(":") for d in A.data))
else:
    corpus = head_lines(raw, 100_000) if A.head_lines else raw[:100_000]
val = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")[:10_000]
ctx = LIGHT_CONFIG["context_length"]
tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
va = create_dataloader_v1(val, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
set_seed(42)
model = GPTModel(dict(LIGHT_CONFIG, drop_rate=DROP))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=LIGHT_TRAIN["weight_decay"])
def evaluate():
    model.eval()
    with torch.no_grad():
        t = calc_loss_loader(tr, model, "cpu", num_batches=len(va)); v = calc_loss_loader(va, model, "cpu")
    model.train(); return t, v
evaluate()
hist = {"epoch": [], "val": []}; best = (9e9, 0); t0 = time.time()
for ep in range(1, EPOCHS + 1):
    for x, y in tr:
        opt.zero_grad(); calc_loss_batch(x, y, model, "cpu").backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"]); opt.step()
    _, v = evaluate(); hist["epoch"].append(ep); hist["val"].append(v)
    if v < best[0]:
        best = (v, ep); best_sd = {k: t.clone() for k, t in model.state_dict().items()}
    print(f"ep {ep} val {v:.3f} | {time.time()-t0:.0f}s", flush=True)
torch.save(model.state_dict(), ROOT / "data" / "ckpts" / f"{NAME}.pth")
torch.save(best_sd, ROOT / "data" / "ckpts" / f"best_{NAME}.pth")   # val 최저 에폭 가중치
json.dump({"lr": LR, "drop": DROP, **hist, "best_val": best[0], "best_epoch": best[1]}, open(ROOT / "data" / "ckpts" / f"{NAME}_hist.json", "w"))
print("done best", best)
