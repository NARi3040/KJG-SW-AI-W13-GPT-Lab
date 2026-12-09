"""
사전학습 창 겹치기(stride) 실험 (Light, CPU)
stride = context_length(64, 겹침 없음) / 32 (1/2) / 16 (1/4) 비교.
조건은 dropout_sweep과 동일: 영화 10만 자, LR 3e-3, dropout 0.3, seed 42, val = nsmc_lm_val 앞 1만 자(stride 64 고정).
stride가 작을수록 에폭당 스텝이 늘어나므로 누적 스텝(steps)도 같이 기록.
결과: data/stride/stride{S}.json (dropout 0.3) / stride{S}_drop{d}.json (그 외) — epoch, steps, train, val
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

LR = 3e-3
DROP = 0.3
CHARS = 100_000
SEED = 42
OUT = ROOT / "data" / "stride"
SUFFIX = ""
SAVE = False


def train_one(stride, drop, epochs, corpus, val_corpus, tok):
    import torch
    from configs import LIGHT_CONFIG, LIGHT_TRAIN
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_loader, calc_loss_batch
    from utils import set_seed

    cfg = dict(LIGHT_CONFIG, drop_rate=drop)
    ctx = cfg["context_length"]
    device = torch.device("cpu")
    tr = create_dataloader_v1(corpus[:CHARS], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=stride, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    set_seed(SEED)
    model = GPTModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=LIGHT_TRAIN["weight_decay"])

    def evaluate():
        model.eval()
        with torch.no_grad():
            t = calc_loss_loader(tr, model, device, num_batches=len(va))
            v = calc_loss_loader(va, model, device)
        model.train()
        return t, v

    t0, v0 = evaluate()
    hist = {"stride": stride, "drop": drop, "ctx": ctx, "steps_per_epoch": len(tr), "samples": len(tr.dataset),
            "epoch": [0], "steps": [0], "train": [t0], "val": [v0]}
    print(f"\n===== stride {stride} | dropout {drop} | {len(tr.dataset):,} 샘플 | {len(tr)} steps/epoch =====")
    start, steps = time.time(), 0
    for ep in range(1, epochs + 1):
        for x, y in tr:
            opt.zero_grad()
            loss = calc_loss_batch(x, y, model, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
            opt.step()
            steps += 1
        t, v = evaluate()
        for k, val in (("epoch", ep), ("steps", steps), ("train", t), ("val", v)):
            hist[k].append(val)
        print(f"  ep {ep:3d} | step {steps:6d} | train {t:.3f} | val {v:.3f} | {time.time()-start:.0f}초", flush=True)
        json.dump(hist, open(OUT / fname(stride, drop), "w", encoding="utf-8"))
        if SAVE and v <= min(hist["val"]):
            ck = ROOT / "data" / "ckpts" / f"best_stride{stride}_lr{LR:g}_drop{drop:g}{SUFFIX}.pth"
            torch.save(model.state_dict(), ck)
            print(f"    -> best 저장 {ck.name} (ep {ep})", flush=True)


def fname(stride, drop):
    # 기본 dropout(0.3)은 stride{S}.json, 그 외는 stride{S}_drop{d}.json
    return f"stride{stride}.json" if drop == DROP else f"stride{stride}_drop{drop:g}.json"


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = sorted((json.load(open(f, encoding="utf-8")) for f in OUT.glob("stride*.json")),
                  key=lambda r: (r.get("drop", DROP), -r["stride"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for r in runs:
        name = f"stride {r['stride']} · drop {r.get('drop', DROP)}"
        b = min(range(len(r["val"])), key=lambda i: r["val"][i])
        for ax, x in ((ax1, r["epoch"]), (ax2, r["steps"])):
            line, = ax.plot(x, r["val"], marker=".", label=name)
            ax.scatter(x[b], r["val"][b], s=160, marker="*", color=line.get_color(), edgecolor="k", zorder=5)
    ax1.set_title("Val loss per epoch (star = best)"); ax1.set_xlabel("epoch")
    ax2.set_title("Val loss per optimizer step"); ax2.set_xlabel("steps")
    for ax in (ax1, ax2):
        ax.set_ylabel("val loss"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "stride.png", dpi=120)
    print("그래프 저장: data/stride/stride.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, nargs="+", default=[64, 32, 16])
    ap.add_argument("--drop", type=float, default=DROP)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--plot", action="store_true", help="학습 없이 그래프만")
    ap.add_argument("--lr", type=float, default=LR, help="학습률 (기본 3e-3)")
    ap.add_argument("--save", action="store_true", help="val 최저 에폭 가중치를 data/ckpts/best_stride{S}_lr{LR}_drop{d}.pth로 저장")
    ap.add_argument("--chars", type=int, default=CHARS, help="영화 학습 글자 수 (기본 10만)")
    ap.add_argument("--out", default=None, help="json 저장 폴더 (기본 data/stride)")
    a = ap.parse_args()
    SAVE = a.save
    LR = a.lr
    CHARS = a.chars
    SUFFIX = "" if CHARS == 100_000 else f"_nsmc{CHARS // 1000}k"
    if a.out:
        OUT = ROOT / a.out
    if not a.plot:
        from bpe import BPETokenizer
        from configs import LIGHT_DATA
        corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
        val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
        tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
        OUT.mkdir(parents=True, exist_ok=True)
        for s in a.stride:
            train_one(s, a.drop, a.epochs, corpus, val_corpus, tok)
    plot()
