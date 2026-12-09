# -*- coding: utf-8 -*-
"""
데이터 섞기 실험 (Light, CPU): 영화 리뷰에 쇼핑·스팀 리뷰를 "더하면" 영화 리뷰 val이 좋아지나?
src/ 는 건드리지 않음.

실행 (저장소 폴더에서, 가상환경 켠 상태):
    python playground/data_mix_sweep.py            # 3가지 학습 + 그래프
    python playground/data_mix_sweep.py --plot     # 그래프만

비교 (각 출처에서 앞 10만 자씩, 리뷰 중간에서 안 끊기게 줄 단위로 자름)
  nsmc               영화 10만 자              (기존 Light와 동일)
  nsmc+shop          영화 10만 + 쇼핑 10만
  nsmc+shop+steam    영화 10만 + 쇼핑 10만 + 스팀 10만
- 이어 붙인 뒤 64토큰 창으로 자르고 DataLoader가 창 순서를 섞음 → 출처가 섞여서 학습됨
- val은 전부 영화 리뷰(nsmc_lm_val 앞 1만 자)로 고정 → "영화 리뷰를 얼마나 잘 맞히나"
- 어휘는 기존 NSMC BPE(1000개) 그대로. 출처별로 글자당 토큰 수를 같이 기록 (다른 말투면 더 잘게 쪼개짐)
- Light(emb 128), LR 3e-4, 12 에폭, seed 42
결과: data/data_mix/{name}.json, 그래프 data/data_mix/data_mix.png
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
CHARS_EACH = 100_000
SOURCES = {"nsmc": "nsmc_lm_train.txt", "shop": "shopping_lm_train.txt", "steam": "steam_lm_train.txt"}
MIXES = {"nsmc": ["nsmc"], "nsmc+shop": ["nsmc", "shop"], "nsmc+shop+steam": ["nsmc", "shop", "steam"],
         "shop": ["shop"], "steam": ["steam"],   # 단독 비교: 쇼핑만 / 스팀만 10만 자
         # "출처:글자수"로 양 지정 (없으면 10만 자)
         "nsmc300k": ["nsmc:300000"], "shop300k": ["shop:300000"], "steam300k": ["steam:300000"],
         "nsmc+shop300k+steam300k": ["nsmc", "shop:300000", "steam:300000"]}
LABEL = {"nsmc": "영화 10만", "nsmc+shop": "영화+쇼핑 20만", "nsmc+shop+steam": "영화+쇼핑+스팀 30만",
         "shop": "쇼핑만 10만", "steam": "스팀만 10만",
         "nsmc300k": "영화만 30만", "shop300k": "쇼핑만 30만", "steam300k": "스팀만 30만",
         "nsmc+shop300k+steam300k": "영화10+쇼핑30+스팀30 = 70만"}


def parse(item):
    src, _, n = item.partition(":")
    return src, int(n) if n else CHARS_EACH
OUT = ROOT / "data" / "data_mix"


def head_lines(text, n):
    """앞 n자를 자르되 리뷰(줄) 중간에서 끊기지 않게"""
    cut = text[:n]
    return cut[: cut.rfind("\n") + 1] if "\n" in cut else cut


def train_all(mixes, epochs):
    import torch
    from bpe import BPETokenizer
    from configs import LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA, assert_vocab_match
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_loader, calc_loss_batch
    from utils import set_seed

    device = torch.device("cpu")
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tok)
    ctx = LIGHT_CONFIG["context_length"]

    raw, parts, tpc = {}, {}, {}
    for k, fn in SOURCES.items():
        raw[k] = (ROOT / "data" / fn).read_text(encoding="utf-8")
        tpc[k] = len(tok.encode(raw[k][:20_000])) / len(raw[k][:20_000])
        print(f"{k:6s} 전체 {len(raw[k]):,}자 | 글자당 토큰 {tpc[k]:.3f}")
    for name in mixes:
        for item in MIXES[name]:
            src, n = parse(item)
            parts[item] = head_lines(raw[src], n)
    val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    OUT.mkdir(parents=True, exist_ok=True)

    for name in mixes:
        corpus = "".join(parts[it] for it in MIXES[name])
        tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"],
                                  max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
        set_seed(SEED)
        model = GPTModel(LIGHT_CONFIG).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=LIGHT_TRAIN["weight_decay"])
        n_tokens = len(tr.dataset) * ctx

        def evaluate():
            model.eval()
            with torch.no_grad():
                t = calc_loss_loader(tr, model, device, num_batches=len(va))
                v = calc_loss_loader(va, model, device)
            model.train()
            return t, v

        t0, v0 = evaluate()
        hist = {"name": name, "sources": MIXES[name], "chars": len(corpus), "tokens_per_epoch": n_tokens,
                "tokens_per_char": {parse(it)[0]: tpc[parse(it)[0]] for it in MIXES[name]},
                "chars_by_source": {parse(it)[0]: len(parts[it]) for it in MIXES[name]}, "steps_per_epoch": len(tr),
                "epoch": [0], "train": [t0], "val": [v0]}
        print(f"\n===== {LABEL[name]} | {len(corpus):,}자 ≈ {n_tokens:,} 토큰/에폭 | {len(tr)} steps/epoch =====")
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
            print(f"  ep {ep:3d} | train(섞인 데이터) {t:.3f} | val(영화) {v:.3f} | {time.time()-start:.0f}초")
            json.dump(hist, open(OUT / f"{name}.json", "w", encoding="utf-8"))


def plot():
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    runs = [json.load(open(OUT / f"{n}.json", encoding="utf-8")) for n in MIXES if (OUT / f"{n}.json").exists()]
    if not runs:
        print("data/data_mix/에 결과가 없음."); return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    for r in runs:
        line, = ax1.plot(r["epoch"], r["val"], marker=".", label=LABEL[r["name"]])
        b = min(range(len(r["val"])), key=lambda i: r["val"][i])
        ax1.scatter(r["epoch"][b], r["val"][b], s=90, color=line.get_color(), edgecolor="k", zorder=5)
        # x축을 "본 토큰 수"로: 데이터가 많으면 같은 에폭에서 더 많이 봄
        seen = [e * r["tokens_per_epoch"] / 1e6 for e in r["epoch"]]
        ax2.plot(seen, r["val"], marker=".", color=line.get_color(), label=LABEL[r["name"]])
    ax1.set_title("영화 리뷰 val loss (에폭 기준)  ● = 최저"); ax1.set_xlabel("Epoch")
    ax2.set_title("영화 리뷰 val loss (본 토큰 수 기준)"); ax2.set_xlabel("본 토큰 수 (백만)")
    for ax in (ax1, ax2):
        ax.set_ylabel("Loss"); ax.grid(alpha=0.3); ax.legend()
    fig.suptitle(f"데이터 섞기: 영화 + 쇼핑 + 스팀 (Light, LR {LR:g}, val은 영화 리뷰만)")
    fig.tight_layout()
    fig.savefig(OUT / "data_mix.png", dpi=120)
    print("그래프 저장: data/data_mix/data_mix.png")
    print("\n데이터              글자수     토큰/에폭  ep3     ep6     ep9     ep12    최저 val (에폭)  ep12 train  글자당 토큰")
    for r in runs:
        cells = "".join(f"{r['val'][r['epoch'].index(e)]:<8.3f}" if e in r["epoch"] else "-".ljust(8)
                        for e in (3, 6, 9, 12))
        b = min(range(len(r["val"])), key=lambda i: r["val"][i])
        tpc = ", ".join(f"{k} {v:.2f}" for k, v in r["tokens_per_char"].items())
        print(f"{r['name']:<20}{r['chars']:<11,}{r['tokens_per_epoch']:<11,}{cells}"
              f"{r['val'][b]:.3f} ({r['epoch'][b]})     {r['train'][-1]:.3f}      {tpc}")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--mixes", nargs="+", default=list(MIXES), choices=list(MIXES))
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if not a.plot:
        train_all(a.mixes, a.epochs)
    plot()
