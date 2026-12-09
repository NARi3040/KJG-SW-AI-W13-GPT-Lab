# -*- coding: utf-8 -*-
"""
모델 크기(emb_dim) × 데이터 양 실험 (Light 기반, CPU). src/ 는 건드리지 않음.

실행 (저장소 폴더에서, 가상환경 켠 상태):
    python playground/model_size_sweep.py --emb 128 64                  # 축 128 vs 64 (데이터 10만 자)
    python playground/model_size_sweep.py --emb 64 --chars 400000       # 축 64로 데이터 40만 자
    python playground/model_size_sweep.py --plot                        # 그래프만 다시

바꾸는 것: LIGHT_CONFIG의 emb_dim, 학습 글자 수(chars). 나머지(어휘 1000, 창 64, head 4, 2층)는 그대로.
LR 3e-4, 12 에폭, seed 42, val = nsmc_lm_val 앞 1만 자 전체 (앞선 실험과 같음)
Chinchilla 참고: 파라미터 1개당 토큰 약 20개 (이 데이터는 글자 1개 ≈ 0.82 토큰)
결과: data/model_size/emb{E}_chars{N}.json, 그래프 data/model_size/model_size.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

LR = 3e-4
EPOCHS = 12
SEED = 42
OUT = ROOT / "data" / "model_size"


def train_one(emb, chars, epochs, corpus, val_corpus, tok):
    import torch
    from configs import LIGHT_CONFIG, LIGHT_TRAIN
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_loader, calc_loss_batch
    from utils import set_seed

    cfg = dict(LIGHT_CONFIG, emb_dim=emb)
    assert emb % cfg["n_heads"] == 0, f"emb_dim({emb})는 head 수({cfg['n_heads']})로 나눠떨어져야 함"
    ctx = cfg["context_length"]
    device = torch.device("cpu")
    tr = create_dataloader_v1(corpus[:chars], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    set_seed(SEED)
    model = GPTModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_tokens = len(tr.dataset) * ctx
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=LIGHT_TRAIN["weight_decay"])

    def evaluate():
        model.eval()
        with torch.no_grad():
            t = calc_loss_loader(tr, model, device, num_batches=len(va))
            v = calc_loss_loader(va, model, device)
        model.train()
        return t, v

    t0, v0 = evaluate()
    hist = {"emb": emb, "chars": chars, "params": n_params, "tokens_per_epoch": n_tokens,
            "epoch": [0], "train": [t0], "val": [v0]}
    print(f"\n===== 축 {emb} | 데이터 {chars:,}자 (≈{n_tokens:,} 토큰/에폭) | 파라미터 {n_params:,} "
          f"| Chinchilla 권장 토큰 {20*n_params:,} =====")
    start = time.time()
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
        json.dump(hist, open(OUT / f"emb{emb}_chars{chars}.json", "w", encoding="utf-8"))


def plot():
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    runs = sorted((json.load(open(f, encoding="utf-8")) for f in OUT.glob("emb*_chars*.json")),
                  key=lambda r: (r["chars"], -r["emb"]))
    if not runs:
        print("data/model_size/에 결과가 없음."); return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    for r in runs:
        name = f"축 {r['emb']} · {r['chars']//10000}만 자 ({r['params']/1e3:.0f}k)"
        line, = ax1.plot(r["epoch"], r["val"], marker=".", label=name)
        ax1.plot(r["epoch"], r["train"], ls="--", alpha=0.5, color=line.get_color())
        b = min(range(len(r["val"])), key=lambda i: r["val"][i])
        ax1.scatter(r["epoch"][b], r["val"][b], s=90, color=line.get_color(), edgecolor="k", zorder=5)
        ax2.plot(r["epoch"], [v - t for t, v in zip(r["train"], r["val"])], color=line.get_color(), label=name)
    ax1.set_title("실선 val · 점선 train · ● val 최저"); ax1.set_ylabel("Loss")
    ax2.set_title("val − train 차이 (커질수록 외우는 중)"); ax2.axhline(0, color="gray", lw=0.8)
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend()
    fig.suptitle(f"모델 크기 × 데이터 양 (LR {LR:g}, 같은 seed·val)")
    fig.tight_layout()
    fig.savefig(OUT / "model_size.png", dpi=120)
    print("그래프 저장: data/model_size/model_size.png")
    print("\n축    데이터      파라미터   토큰/에폭   ep3     ep6     ep9     ep12    ep24    ep36    최저 val (에폭)  마지막 train")
    for r in runs:
        cells = "".join(f"{r['val'][r['epoch'].index(e)]:<8.3f}" if e in r["epoch"] else "-".ljust(8)
                        for e in (3, 6, 9, 12, 24, 36))
        b = min(range(len(r["val"])), key=lambda i: r["val"][i])
        print(f"{r['emb']:<6}{r['chars']:<12,}{r['params']:<11,}{r['tokens_per_epoch']:<12,}{cells}"
              f"{r['val'][b]:.3f} ({r['epoch'][b]})     {r['train'][-1]:.3f}")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=int, nargs="+", default=[128, 64], help="비교할 축(emb_dim) 개수들")
    ap.add_argument("--chars", type=int, nargs="+", default=[100_000], help="학습 글자 수들 (최대 약 141만)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if not a.plot:
        from bpe import BPETokenizer
        from configs import LIGHT_DATA
        corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
        val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
        tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
        OUT.mkdir(parents=True, exist_ok=True)
        for chars in a.chars:
            for emb in a.emb:
                train_one(emb, chars, a.epochs, corpus, val_corpus, tok)
    plot()
