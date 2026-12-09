# -*- coding: utf-8 -*-
"""
학습률 × 에폭 실험을 한 번에 돌리는 스크립트 (Light 모델, CPU)

실행 (저장소 폴더에서, 가상환경 켠 상태):
    python playground/lr_epoch_sweep.py                 # 기본: LR 4개 × 12 에폭
    python playground/lr_epoch_sweep.py --epochs 10     # 에폭만 바꾸기
    python playground/lr_epoch_sweep.py --plot          # 학습 없이 그래프만 다시 그리기

핵심 아이디어: 에폭 5, 10, 15, 20을 따로 돌릴 필요 없음.
학습률이 고정이라 20 에폭 한 번 돌리면 그 곡선 안에 5·10·15 에폭 시점 결과가 다 들어 있음.
그래서 LR마다 딱 한 번씩만 길게 돌림.

결과: data/sweep/lr{LR}.json  (에폭마다 train/val loss)
그래프: data/sweep/lr_epoch_sweep.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# ── 실험 설정: 여기만 보면 됨 ─────────────────────────────
LRS = [1e-4, 3e-4, 1e-3, 3e-3]      # 비교할 학습률
EPOCHS = 12                         # 최대 에폭 (곡선에서 3·6·9·12 다 읽음)
MARK_EPOCHS = [3, 6, 9, 12]       # 표에 뽑아 줄 에폭
SEED = 42
# ─────────────────────────────────────────────────────────

OUT = ROOT / "data" / "sweep"


def train_all(lrs, epochs):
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
    OUT.mkdir(parents=True, exist_ok=True)

    # 노트북과 똑같은 데이터 (토큰화는 한 번만)
    tr = create_dataloader_v1(corpus[:LIGHT_DATA["chars"]], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    print(f"train {len(tr.dataset):,}개 / val {len(va.dataset):,}개 sample | {len(tr)} steps/epoch")

    for lr in lrs:
        set_seed(SEED)   # 매 LR마다 같은 시작 가중치·같은 섞기 순서 → LR만 다름
        model = GPTModel(LIGHT_CONFIG).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=LIGHT_TRAIN["weight_decay"])

        def evaluate():
            model.eval()
            with torch.no_grad():
                t = calc_loss_loader(tr, model, device, num_batches=len(va))  # train도 val과 같은 개수만큼
                v = calc_loss_loader(va, model, device)                       # val은 전부
            model.train()
            return t, v

        t0, v0 = evaluate()
        hist = {"lr": lr, "epoch": [0], "train": [t0], "val": [v0]}
        print(f"\n===== LR {lr:g} | {epochs} 에폭 | 시작 train/val {t0:.3f}/{v0:.3f} =====")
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
            took = time.time() - start
            print(f"  ep {ep:3d} | train {t:.3f} | val {v:.3f} | {took/60:.1f}분 경과 "
                  f"(남은 예상 {took/ep*(epochs-ep)/60:.1f}분)")
            # 에폭마다 저장 → 중간에 꺼도 거기까지는 남음
            json.dump(hist, open(OUT / f"lr{lr:g}.json", "w", encoding="utf-8"))
        print(f"  저장: data/sweep/lr{lr:g}.json")


def plot():
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    runs = sorted((json.load(open(f, encoding="utf-8")) for f in OUT.glob("lr*.json")), key=lambda r: r["lr"])
    if not runs:
        print("data/sweep/에 결과가 없음. 먼저 학습부터 돌리기."); return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))
    for r in runs:
        line, = ax1.plot(r["epoch"], r["val"], marker=".", label=f"lr={r['lr']:g}")
        ax2.plot(r["epoch"], r["train"], color=line.get_color(), label=f"lr={r['lr']:g}")
        b = min(range(len(r["val"])), key=lambda i: r["val"][i])           # val이 가장 낮았던 에폭
        ax1.scatter(r["epoch"][b], r["val"][b], s=90, color=line.get_color(), edgecolor="k", zorder=5)
        gap = [v - t for t, v in zip(r["train"], r["val"])]                  # 외우기(과적합) 정도
        ax3.plot(r["epoch"], gap, color=line.get_color(), label=f"lr={r['lr']:g}")
    ax1.set_title("검증(val) loss  ● = 가장 낮은 지점"); ax2.set_title("학습(train) loss")
    ax3.set_title("val − train 차이 (커질수록 외우는 중)"); ax3.axhline(0, color="gray", lw=0.8)
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend()
    ax1.set_ylabel("Loss")
    fig.suptitle("Light 모델: 학습률 × 에폭 (같은 seed·데이터)")
    fig.tight_layout()
    fig.savefig(OUT / "lr_epoch_sweep.png", dpi=120)
    print(f"그래프 저장: data/sweep/lr_epoch_sweep.png")

    # 표: 에폭별 val loss + 최저점
    marks = [e for e in MARK_EPOCHS if any(e in r["epoch"] for r in runs)]
    print("\n" + "LR".ljust(8) + "".join(f"ep{e:<6}" for e in marks) + "최저 val (에폭)")
    for r in runs:
        cells = "".join(f"{r['val'][r['epoch'].index(e)]:<8.3f}" if e in r["epoch"] else "-".ljust(8) for e in marks)
        b = min(range(len(r["val"])), key=lambda i: r["val"][i])
        print(f"{r['lr']:<8g}{cells}{r['val'][b]:.3f} ({r['epoch'][b]})")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--plot", action="store_true", help="학습 없이 그래프만")
    a = ap.parse_args()
    if not a.plot:
        train_all(LRS, a.epochs)
    plot()
