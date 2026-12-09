# -*- coding: utf-8 -*-
"""
블록 안 순서 실험 (Light 모델, CPU). src/model.py는 건드리지 않음.

실행 (저장소 폴더에서, 가상환경 켠 상태):
    python playground/block_order_sweep.py           # 학습 + 그래프
    python playground/block_order_sweep.py --plot    # 그래프만 다시

비교하는 3가지 (pre-LN + residual 구조는 그대로, 순서만 다름)
  att_ffn  (기준)  x = x + Att(LN1(x));  x = x + FFN(LN2(x))
  ffn_att          x = x + FFN(LN2(x)); x = x + Att(LN1(x))
  parallel (동시)  x = x + Att(LN1(x)) + FFN(LN2(x))     ← 둘 다 같은 x를 봄 (GPT-J·PaLM 방식)
  macaron          x = x + ½FFN(LN2(x)); x = x + Att(LN1(x)); x = x + ½FFN2(LN3(x))   (Macaron Net, Conformer)
                   FFN이 2개라 파라미터가 늘어남 (FFN 하나 더)
  macaron_half     macaron과 같은데 FFN 2개의 hidden을 4배→2배로 줄여 파라미터 수를 기준과 맞춘 공정 비교판

세 모델은 파라미터가 완전히 같음 (같은 seed → 같은 시작 가중치). forward 순서만 바꿔 끼움.
결과: data/block_order/{order}_lr{LR}.json, 그래프 data/block_order/block_order.png
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# ── 실험 설정 ─────────────────────────────────────────────
ORDERS = ["att_ffn", "ffn_att", "parallel", "macaron", "macaron_half"]
LRS = [3e-4]          # 사용자 지정: 학습률 0.0003 고정
EPOCHS = 12
SEED = 42
# ─────────────────────────────────────────────────────────
OUT = ROOT / "data" / "block_order"
LABEL = {"att_ffn": "어텐션→FFN (기준)", "ffn_att": "FFN→어텐션", "parallel": "동시(병렬)",
         "macaron": "마카롱", "macaron_half": "마카롱(FFN 절반·파라미터 같음)"}


def fwd_att_ffn(self, x):
    x = x + self.drop_shortcut(self.att(self.norm1(x)))
    x = x + self.drop_shortcut(self.ff(self.norm2(x)))
    return x


def fwd_ffn_att(self, x):
    x = x + self.drop_shortcut(self.ff(self.norm2(x)))
    x = x + self.drop_shortcut(self.att(self.norm1(x)))
    return x


def fwd_parallel(self, x):
    return x + self.drop_shortcut(self.att(self.norm1(x))) + self.drop_shortcut(self.ff(self.norm2(x)))


def fwd_macaron(self, x):
    x = x + 0.5 * self.drop_shortcut(self.ff(self.norm2(x)))
    x = x + self.drop_shortcut(self.att(self.norm1(x)))
    x = x + 0.5 * self.drop_shortcut(self.ff2(self.norm3(x)))
    return x


FWD = {"att_ffn": fwd_att_ffn, "ffn_att": fwd_ffn_att, "parallel": fwd_parallel,
       "macaron": fwd_macaron, "macaron_half": fwd_macaron}


def make_ffn(emb_dim, mult):
    """model.py의 FeedForward와 같은 모양 (Linear → GELU → Linear), hidden = mult × emb_dim"""
    import torch.nn as nn
    from model import GELU
    class _FFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(emb_dim, mult * emb_dim), GELU(), nn.Linear(mult * emb_dim, emb_dim))

        def forward(self, x):
            return self.layers(x)
    return _FFN()


def add_macaron_parts(blk, emb_dim, order):
    """마카롱용: 두 번째 FFN(ff2)과 그 앞 LayerNorm(norm3) 추가"""
    from model import LayerNorm
    if order == "macaron_half":            # FFN 두 개 모두 hidden 2배로 → 기준과 파라미터 수 같음
        blk.ff = make_ffn(emb_dim, 2)
        blk.ff2 = make_ffn(emb_dim, 2)
    else:                                  # FFN 하나 더 (hidden 4배 그대로)
        blk.ff2 = make_ffn(emb_dim, 4)
    blk.norm3 = LayerNorm(emb_dim)


def train_all(epochs, orders):
    import torch
    from bpe import BPETokenizer
    from configs import LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA, assert_vocab_match
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_loader, calc_loss_batch
    from utils import set_seed

    device = torch.device("cpu")
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tok)
    ctx = LIGHT_CONFIG["context_length"]
    tr = create_dataloader_v1(corpus[:LIGHT_DATA["chars"]], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    print(f"train {len(tr.dataset):,}개 / val {len(va.dataset):,}개 sample | {len(tr)} steps/epoch")
    OUT.mkdir(parents=True, exist_ok=True)

    for lr in LRS:
        for order in orders:
            set_seed(SEED)
            model = GPTModel(LIGHT_CONFIG)
            for blk in model.trf_blocks:                       # 블록 forward만 바꿔 끼우기
                if order.startswith("macaron"):
                    add_macaron_parts(blk, LIGHT_CONFIG["emb_dim"], order)
                blk.forward = types.MethodType(FWD[order], blk)
            model = model.to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=LIGHT_TRAIN["weight_decay"])

            def evaluate():
                model.eval()
                with torch.no_grad():
                    t = calc_loss_loader(tr, model, device, num_batches=len(va))
                    v = calc_loss_loader(va, model, device)
                model.train()
                return t, v

            t0, v0 = evaluate()
            hist = {"order": order, "lr": lr, "params": n_params, "epoch": [0], "train": [t0], "val": [v0]}
            print(f"\n===== {LABEL[order]} | LR {lr:g} | 파라미터 {n_params:,} | 시작 train/val {t0:.3f}/{v0:.3f} =====")
            start = time.time()
            model.train()
            for ep in range(1, epochs + 1):
                for x, y in tr:
                    opt.zero_grad()
                    loss = calc_loss_batch(x, y, model, device)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
                    opt.step()
                t, v = evaluate()
                hist["epoch"].append(ep); hist["train"].append(t); hist["val"].append(v)
                print(f"  ep {ep:3d} | train {t:.3f} | val {v:.3f} | {time.time()-start:.0f}초")
                json.dump(hist, open(OUT / f"{order}_lr{lr:g}.json", "w", encoding="utf-8"))


def plot():
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    runs = [json.load(open(f, encoding="utf-8")) for f in OUT.glob("*_lr*.json")]
    if not runs:
        print("data/block_order/에 결과가 없음."); return
    lrs = sorted({r["lr"] for r in runs}, reverse=True)
    colors = {"att_ffn": "tab:blue", "ffn_att": "tab:orange", "parallel": "tab:green",
              "macaron": "tab:red", "macaron_half": "tab:purple"}

    fig, axes = plt.subplots(1, len(lrs), figsize=(6.5 * len(lrs), 4.5), squeeze=False)
    for ax, lr in zip(axes[0], lrs):
        for order in ORDERS:
            r = next((r for r in runs if r["lr"] == lr and r["order"] == order), None)
            if not r: continue
            ax.plot(r["epoch"], r["val"], marker=".", color=colors[order], label=f"{LABEL[order]} val")
            ax.plot(r["epoch"], r["train"], ls="--", alpha=0.5, color=colors[order])
            b = min(range(len(r["val"])), key=lambda i: r["val"][i])
            ax.scatter(r["epoch"][b], r["val"][b], s=90, color=colors[order], edgecolor="k", zorder=5)
        ax.set_title(f"LR {lr:g}  (실선 val · 점선 train · ● val 최저)")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("Light 모델: 블록 안 순서 비교 (같은 seed·데이터·파라미터 수)")
    fig.tight_layout()
    fig.savefig(OUT / "block_order.png", dpi=120)
    print("그래프 저장: data/block_order/block_order.png")

    print("\n" + "LR".ljust(8) + "순서".ljust(14) + "파라미터".ljust(10) + "ep3     ep6     ep9     ep12    최저 val (에폭)  ep12 train")
    for lr in lrs:
        for order in ORDERS:
            r = next((r for r in runs if r["lr"] == lr and r["order"] == order), None)
            if not r: continue
            cells = "".join(f"{r['val'][r['epoch'].index(e)]:<8.3f}" if e in r["epoch"] else "-".ljust(8)
                            for e in (3, 6, 9, 12))
            b = min(range(len(r["val"])), key=lambda i: r["val"][i])
            print(f"{lr:<8g}{order:<14}{r.get('params', 660224):<10,}{cells}{r['val'][b]:.3f} ({r['epoch'][b]})     {r['train'][-1]:.3f}")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--orders", nargs="+", default=ORDERS, choices=ORDERS, help="돌릴 순서만 골라서")
    a = ap.parse_args()
    if not a.plot:
        train_all(a.epochs, a.orders)
    plot()
