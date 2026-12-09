# -*- coding: utf-8 -*-
"""최종 Light 설정(LR 1e-3·dropout 0.3)을 60에폭까지 학습 (best_combo.py와 같은 데이터·seed·순서)"""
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
LR, DROP, EPOCHS = 1e-3, 0.3, 60
def head_lines(text, n):
    cut = text[:n]; return cut[: cut.rfind("\n") + 1] if "\n" in cut else cut
tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
corpus = head_lines((ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8"), 100_000)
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
    if v < best[0]: best = (v, ep)
    print(f"ep {ep} val {v:.3f} | {time.time()-t0:.0f}s", flush=True)
torch.save(model.state_dict(), ROOT / "data" / "ckpts" / "lr0.001_drop0.3_ep60.pth")
json.dump({"lr": LR, "drop": DROP, **hist, "best_val": best[0], "best_epoch": best[1]}, open(ROOT / "data" / "ckpts" / "lr0.001_drop0.3_ep60_hist.json", "w"))
print("done best", best)
