"""
60에폭 학습률·dropout 실험 그래프 (학습 없음, json만 읽음)
결과: data/graphs_60ep/{lr_60ep, dropout_60ep, lr_60ep_bpc, dropout_60ep_bpc, dropout_60ep_val}.png
BPC = val loss(nats/token) × (val 토큰/글자 0.823) / ln2 = × 1.1874
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "graphs_60ep"
BPC = 0.823 / math.log(2)


def load(folder, prefix, key, default):
    runs = sorted((json.load(open(f, encoding="utf-8")) for f in (ROOT / "data" / folder).glob(f"{prefix}*.json")),
                  key=lambda r: r[key])
    for r in runs:
        r["label"] = f"{'LR' if key == 'lr' else 'dropout'} {r[key]:g}" + (" (default)" if r[key] == default else "")
        r["best"] = min(range(len(r["val"])), key=lambda i: r["val"][i])
    return runs


def star(ax, x, y, color):
    ax.scatter(x, y, s=220, marker="*", color=color, edgecolor="k", zorder=5)


def loss_gap(runs, title, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for r in runs:
        b, gap = r["best"], [v - t for t, v in zip(r["train"], r["val"])]
        line, = ax1.plot(r["epoch"], r["val"], marker=".", ms=4, label=r["label"])
        star(ax1, r["epoch"][b], r["val"][b], line.get_color())
        ax2.plot(r["epoch"], gap, marker=".", ms=4, color=line.get_color(), label=r["label"])
        star(ax2, r["epoch"][b], gap[b], line.get_color())
    ax1.set_title("Val loss per epoch (star = best epoch)"); ax1.set_ylabel("val loss")
    ax2.set_title("Overfitting gap (val - train), star = best epoch"); ax2.set_ylabel("gap")
    ax2.axhline(0, color="k", lw=0.8)
    for ax in (ax1, ax2):
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def bpc(runs, title, path, scale=BPC, ylabel="bits per character", what="val BPC"):
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, r in enumerate(runs):
        b, y = r["best"], [v * scale for v in r["val"]]
        line, = ax.plot(r["epoch"], y, marker=".", ms=4, label=f"{r['label']}  best {y[b]:.3f} @ep{r['epoch'][b]}")
        star(ax, r["epoch"][b], y[b], line.get_color())
        # 최저점들이 몰려 있어 숫자를 계단식으로 내려 겹치지 않게 함
        ax.annotate(f"{y[b]:.3f}", (r["epoch"][b], y[b]), xytext=(25, -18 - 16 * i), textcoords="offset points",
                    color=line.get_color(), fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=line.get_color(), lw=0.8))
    ax.set_title(title + f" - {what} per epoch (star = best)")
    ax.set_xlabel("epoch"); ax.set_ylabel(ylabel); ax.grid(alpha=0.3); ax.legend()
    lo = min(min(v * scale for v in r["val"]) for r in runs)
    ax.set_ylim(lo - 0.8 * scale / BPC, None)  # 계단식 숫자가 들어갈 아래 여백
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lr = load("sweep", "lr", "lr", 3e-4)
    dr = load("dropout", "drop", "drop", 0.1)
    loss_gap(lr, "Learning rate (Light, 100k chars, dropout 0.1, 60 epochs)", OUT / "lr_60ep.png")
    loss_gap(dr, "Dropout (Light, 100k chars, LR 3e-3, 60 epochs)", OUT / "dropout_60ep.png")
    bpc(lr, "Learning rate", OUT / "lr_60ep_bpc.png")
    bpc(dr, "Dropout", OUT / "dropout_60ep_bpc.png")
    bpc(dr, "Dropout", OUT / "dropout_60ep_val.png", scale=1.0, ylabel="val loss", what="val loss")
    for p in sorted(OUT.glob("*.png")):
        print(p)
