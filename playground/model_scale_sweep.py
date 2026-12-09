# -*- coding: utf-8 -*-
"""모델 체급 실험: 데이터 확장 Light와 같은 70만 자로 모델만 키우면 영화 val이 좋아지나?
train_light.py --data nsmc shop:300000 steam:300000 과 같은 데이터·seed·순서 (LR 1e-3, 최대 30에폭).

실행:
    python playground/model_scale_sweep.py --configs emb192 L3          # 학습 + 그래프
    python playground/model_scale_sweep.py --configs light --epochs 1   # 에폭당 시간 재기
    python playground/model_scale_sweep.py --plot                       # 그래프·표만
결과: data/model_scale/<이름>.json (epoch, train, val), data/ckpts/scale_<이름>_best.pth
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data" / "model_scale"
BPC = 1.1874   # val loss → 글자당 비트 (기존 실험과 같은 환산)
LR, EPOCHS = 1e-3, 30
DATA = ["nsmc", "shop:300000", "steam:300000"]
SRC = {"nsmc": "nsmc_lm_train.txt", "shop": "shopping_lm_train.txt", "steam": "steam_lm_train.txt"}
CONFIGS = {   # LIGHT_CONFIG 위에 덮어쓸 값
    "light":       dict(drop_rate=0.3),
    "emb192":      dict(emb_dim=192, n_heads=6, drop_rate=0.3),
    "L3":          dict(n_layers=3, drop_rate=0.3),
    "emb192_d0.4": dict(emb_dim=192, n_heads=6, drop_rate=0.4),
    "L3_d0.4":     dict(n_layers=3, drop_rate=0.4),
}
LABEL = {"light": "Light (emb128·2층)", "emb192": "A: emb192·2층", "L3": "B: emb128·3층",
         "emb192_d0.4": "A: emb192·2층 d0.4", "L3_d0.4": "B: emb128·3층 d0.4"}


def head_lines(text, n):
    cut = text[:n]
    return cut[: cut.rfind("\n") + 1] if "\n" in cut else cut


def train(name, epochs):
    import torch
    from bpe import BPETokenizer
    from configs import LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_loader, calc_loss_batch
    from utils import set_seed

    cfg = dict(LIGHT_CONFIG, **CONFIGS[name])
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    corpus = "".join(head_lines((ROOT / "data" / SRC[s]).read_text(encoding="utf-8"), int(n) if n else 100_000)
                     for s, _, n in (d.partition(":") for d in DATA))
    val = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")[:10_000]
    ctx = cfg["context_length"]
    tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx,
                              drop_last=True, shuffle=True)
    va = create_dataloader_v1(val, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx,
                              drop_last=False, shuffle=False)
    set_seed(42)
    model = GPTModel(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=LIGHT_TRAIN["weight_decay"])

    def evaluate():
        model.eval()
        with torch.no_grad():
            t = calc_loss_loader(tr, model, "cpu", num_batches=len(va))
            v = calc_loss_loader(va, model, "cpu")   # val 전체
        model.train()
        return t, v

    evaluate()   # train_light.py와 같은 RNG 순서 유지
    hist = {"name": name, "config": cfg, "params": n_params, "lr": LR, "epoch": [], "train": [], "val": [], "sec": []}
    best, t0 = (9e9, 0), time.time()
    print(f"===== {name} | {n_params:,} params | {len(tr)} steps/epoch =====", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for ep in range(1, epochs + 1):
        for x, y in tr:
            opt.zero_grad()
            calc_loss_batch(x, y, model, "cpu").backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
            opt.step()
        t, v = evaluate()
        for k, x in (("epoch", ep), ("train", t), ("val", v), ("sec", time.time() - t0)):
            hist[k].append(x)
        if v < best[0]:
            best = (v, ep)
            torch.save(model.state_dict(), ROOT / "data" / "ckpts" / f"scale_{name}_best.pth")
        hist["best_val"], hist["best_epoch"] = best
        json.dump(hist, open(OUT / f"{name}.json", "w", encoding="utf-8"))
        print(f"  ep {ep:2d} | train {t:.3f} | val {v:.3f}{' *' if ep == best[1] else ''} | {time.time()-t0:.0f}s", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    runs = [json.load(open(OUT / f"{n}.json", encoding="utf-8")) for n in CONFIGS if (OUT / f"{n}.json").exists()]
    if not runs:
        print("data/model_scale/에 결과가 없음."); return
    for scale, fname, ylab in ((1, "model_scale.png", "val loss"), (BPC, "model_scale_bpc.png", "BPC")):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
        for r in runs:
            b = r["epoch"].index(r["best_epoch"])
            lab = f"{LABEL[r['name']]} ({r['params']/1e6:.2f}M)"
            ln, = a1.plot(r["epoch"], [v * scale for v in r["val"]], marker=".", label=lab)
            a1.scatter(r["best_epoch"], r["val"][b] * scale, marker="*", s=220, color=ln.get_color(), edgecolor="k", zorder=5)
            gap = [v - t for v, t in zip(r["val"], r["train"])]
            a2.plot(r["epoch"], [g * scale for g in gap], marker=".", color=ln.get_color(), label=lab)
            a2.scatter(r["best_epoch"], gap[b] * scale, marker="*", s=220, color=ln.get_color(), edgecolor="k", zorder=5)
        a1.set_title(f"영화 val ({ylab})  ★ = 최저"); a1.set_ylabel(ylab)
        a2.set_title(f"과적합 gap (val - train, {ylab})  ★ = val 최저 에폭"); a2.set_ylabel("gap")
        a2.axhline(0, color="gray", lw=0.8)
        for ax in (a1, a2):
            ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend()
        fig.suptitle(f"모델 체급: 70만 자(영화10+쇼핑30+스팀30), LR {LR:g}")
        fig.tight_layout(); fig.savefig(OUT / fname, dpi=120); plt.close(fig)
        print(f"그래프 저장: data/model_scale/{fname}")

    print(f"\n{'설정':<13}{'params':>10}  최저val(ep)   BPC    gap@최저  ep10    ep20    ep30   에폭당초")
    for r in runs:
        b = r["epoch"].index(r["best_epoch"])
        at = "".join(f"{r['val'][e-1]:<8.3f}" if e <= len(r["val"]) else "-".ljust(8) for e in (10, 20, 30))
        print(f"{r['name']:<13}{r['params']:>10,}  {r['best_val']:.3f} ({r['best_epoch']:>2})  {r['best_val']*BPC:.3f}  "
              f"{r['val'][b]-r['train'][b]:+.3f}    {at}{r['sec'][-1]/len(r['sec']):.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=[], choices=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    for n in a.configs:
        train(n, a.epochs)
    if a.plot or a.configs:
        plot()
