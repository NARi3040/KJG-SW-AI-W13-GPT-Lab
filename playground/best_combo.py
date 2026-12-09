# -*- coding: utf-8 -*-
"""
최고 조합 찾기 (CPU). src/ 는 건드리지 않음.
데이터: 영화 10만 자, 축 128, 기본 블록(어텐션→FFN), seed 42
비교: 학습률 {3e-4, 1e-3} × dropout {0.1, 0.2}, 최대 24 에폭, 매 에폭 영화 val 측정
각 설정에서 val이 가장 낮았던 에폭(= 조기 종료 지점)의 모델을 저장하고
  → 감성 분류 파인튜닝 정확도 (finetune_all.py와 같은 조건)
  → perplexity · 생성 문장 · distinct (gen_quality.py와 같은 조건)
실행: python playground/best_combo.py      결과: data/best_combo/results.json, samples.txt, best_combo.png
"""
import copy, json, math, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "playground"))

LRS = [3e-4, 1e-3]
DROPS = [0.1, 0.2, 0.3, 0.4]
EPOCHS = 24
REF = None   # 비교용으로 같이 그릴 다른 결과 폴더 (점선)
DATA = ["nsmc"]
OUT = ROOT / "data" / "best_combo_100k"


def main():
    global LRS, DROPS, EPOCHS, OUT, REF
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lrs", type=float, nargs="+", default=LRS)
    ap.add_argument("--drops", type=float, nargs="+", default=DROPS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default=None, help="결과 폴더 이름 (data/ 아래)")
    ap.add_argument("--ref", default=None, help="점선으로 같이 그릴 결과 폴더 이름 (data/ 아래), 예: best_combo_100k")
    ap.add_argument("--ref-lrs", type=float, nargs="+", default=None, help="ref에서 그릴 LR만")
    a = ap.parse_args()
    LRS, DROPS, EPOCHS = a.lrs, a.drops, a.epochs
    if a.out: OUT = ROOT / "data" / a.out
    REF = (ROOT / "data" / a.ref, a.ref_lrs) if a.ref else None
    import torch
    from bpe import BPETokenizer
    from configs import LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_loader, calc_loss_batch, generate, text_to_token_ids
    from utils import set_seed
    from finetune_all import head_lines, finetune, SOURCES
    from gen_quality import distinct, PROMPTS, N_SAMPLES, NEW_TOK, TEMP, TOPK

    OUT.mkdir(parents=True, exist_ok=True); (ROOT / "data" / "ckpts").mkdir(exist_ok=True)
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    raw = {k: (ROOT / "data" / f).read_text(encoding="utf-8") for k, f in SOURCES.items()}
    corpus = "".join(head_lines(raw[s], int(n) if n else 100_000)
                     for s, _, n in (it.partition(":") for it in DATA))
    val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    ctx = LIGHT_CONFIG["context_length"]
    tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    print(f"데이터 {len(corpus):,}자 | {len(tr)} steps/epoch")
    rf = OUT / "results.json"
    res = json.load(open(rf, encoding="utf-8")) if rf.exists() else {}
    lines = []
    t_all = time.time()

    for lr in LRS:
        for drop in DROPS:
            name = f"lr{lr:g}_drop{drop}"
            if name in res:
                print(f"[건너뜀] {name}"); continue
            cfg = dict(LIGHT_CONFIG, drop_rate=drop)
            set_seed(42)
            model = GPTModel(cfg)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=LIGHT_TRAIN["weight_decay"])

            def evaluate():
                model.eval()
                with torch.no_grad():
                    t = calc_loss_loader(tr, model, "cpu", num_batches=len(va))
                    v = calc_loss_loader(va, model, "cpu")
                model.train()
                return t, v

            t0, v0 = evaluate()
            hist = {"lr": lr, "drop": drop, "epoch": [0], "train": [t0], "val": [v0]}
            best_v, best_ep, best_model = float("inf"), 0, None
            print(f"\n===== {name} | 경과 {(time.time()-t_all)/60:.1f}분 =====")
            start = time.time()
            for ep in range(1, EPOCHS + 1):
                for x, y in tr:
                    opt.zero_grad()
                    loss = calc_loss_batch(x, y, model, "cpu")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
                    opt.step()
                t, v = evaluate()
                hist["epoch"].append(ep); hist["train"].append(t); hist["val"].append(v)
                if v < best_v:
                    best_v, best_ep, best_model = v, ep, copy.deepcopy(model)
                el = time.time() - start
                print(f"  ep {ep:3d} | train {t:.3f} | val {v:.3f} {'*' if ep == best_ep else ' '}| "
                      f"{el/60:.1f}분 (남은 예상 {el/ep*(EPOCHS-ep)/60:.1f}분)")
                json.dump(hist, open(OUT / f"{name}_hist.json", "w", encoding="utf-8"))
            torch.save(best_model.state_dict(), ROOT / "data" / "ckpts" / f"best_{name}_ep{best_ep}.pth")

            # 생성 자연스러움 (조기 종료 지점 모델)
            best_model.eval()
            conts, texts = [], []
            for pr in PROMPTS:
                ids = text_to_token_ids(pr, tok)
                for s in range(N_SAMPLES):
                    set_seed(1000 + s)
                    out = generate(best_model, ids, NEW_TOK, ctx, temperature=TEMP, top_k=TOPK)
                    new = out[0, ids.shape[1]:].tolist()
                    conts.append(new); texts.append(pr + tok.decode(new))
            broken = sum(t.count("�") for t in texts) / max(sum(len(t) for t in texts), 1)
            gq = {"perplexity": math.exp(best_v), "distinct1": distinct(conts, 1),
                  "distinct2": distinct(conts, 2), "broken_char_ratio": broken, "samples": texts}
            # 감성 분류 (조기 종료 지점 모델, finetune_all과 같은 조건)
            acc = finetune(copy.deepcopy(best_model), tok)
            res[name] = dict(lr=lr, drop=drop, best_epoch=best_ep, best_val=best_v,
                             val_ep12=hist["val"][12], val_ep24=hist["val"][min(24, EPOCHS)], val_last=hist["val"][-1], **acc, **gq)
            json.dump(res, open(rf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"  → 최저 val {best_v:.3f} @ ep{best_ep} | ppl {gq['perplexity']:.1f} | "
                  f"깨진 글자 {broken*100:.1f}% | 분류 val {acc['val_acc']*100:.1f}% test {acc['test_acc']*100:.1f}%")

    # 기본 모델(base) 비교용: finetune_all / gen_quality 결과 재사용
    base = None
    try:
        fb = json.load(open(ROOT / "data" / "finetune" / "results.json", encoding="utf-8"))["base"]
        gb = json.load(open(ROOT / "data" / "genqual" / "results.json", encoding="utf-8"))["base"]
        base = dict(best_val=gb["val_loss"], best_epoch=12, val_ep12=gb["val_loss"], perplexity=gb["perplexity"],
                    broken_char_ratio=sum(t.count("\ufffd") for t in gb["samples"]) / max(sum(len(t) for t in gb["samples"]), 1),
                    val_acc=fb["val_acc"], test_acc=fb["test_acc"], samples=gb["samples"])
        lines.append(f"### 기본 모델 (영화 10만, LR 3e-4, dropout 0.1, 12에폭) | val {base['best_val']:.3f} | ppl {base['perplexity']:.1f}")
        lines += ["  " + t.replace("\n", " / ") for t in base["samples"]]
    except Exception as ex:
        print("기본 모델 결과를 못 읽음:", ex)
    for name, r in res.items():
        lines.append(f"\n### {name} | 최저 val {r['best_val']:.3f} @ep{r['best_epoch']} | ppl {r['perplexity']:.1f}")
        lines += ["  " + t.replace("\n", " / ") for t in r["samples"]]
    (OUT / "samples.txt").write_text("\n".join(lines), encoding="utf-8")

    # 그래프
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for f in sorted(OUT.glob("*_hist.json")):
        h = json.load(open(f, encoding="utf-8"))
        line, = ax.plot(h["epoch"], h["val"], marker=".", label=f"{h['lr']:g} · d{h['drop']}")
        b = min(range(len(h["val"])), key=lambda i: h["val"][i])
        ax.scatter(h["epoch"][b], h["val"][b], s=90, color=line.get_color(), edgecolor="k", zorder=5)
    if REF:
        for f in sorted(REF[0].glob("*_hist.json")):
            h = json.load(open(f, encoding="utf-8"))
            if REF[1] and not any(abs(h["lr"] - l) < 1e-12 for l in REF[1]): continue
            line, = ax.plot(h["epoch"], h["val"], ls=":", lw=1.8, label=f"(비교) {h['lr']:g} · d{h['drop']}")
            b = min(range(len(h["val"])), key=lambda i: h["val"][i])
            ax.scatter(h["epoch"][b], h["val"][b], s=60, color=line.get_color(), edgecolor="k", zorder=5)
    bh = json.load(open(ROOT / "data" / "sweep" / "lr0.0003.json", encoding="utf-8"))   # 기본 모델 곡선
    ax.plot(bh["epoch"], bh["val"], color="black", ls="--", lw=2.5, marker="s", markersize=5, zorder=10,
            label="기본 모델")
    i12 = bh["epoch"].index(12)
    ax.scatter(12, bh["val"][i12], marker="*", s=250, color="black", zorder=11)
    ax.set_title(f"영화 10만 자 · 최대 {EPOCHS}에폭 (● = 조기 종료 지점)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("영화 val loss"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False)
    ax.set_ylim(4.3, 6.0)
    # 오른쪽 축: perplexity = e^(val loss) — 같은 선을 PPL 눈금으로 읽을 수 있음
    import numpy as np
    sec = ax.secondary_yaxis("right", functions=(np.exp, np.log))
    sec.set_ylabel("perplexity (= e^val loss)")
    sec.set_yticks([75, 90, 100, 110, 120, 130, 150, 200, 300, 400])
    # 각 설정의 조기 종료 지점에 PPL 숫자 표시
    pts = []
    for f in sorted(OUT.glob("*_hist.json")):
        h = json.load(open(f, encoding="utf-8"))
        b_ = min(range(len(h["val"])), key=lambda i: h["val"][i])
        pts.append((h["epoch"][b_], h["val"][b_]))
    seen = {}   # 같은 에폭에 몰린 라벨은 아래로 한 줄씩 내려 겹치지 않게
    for ep, v in sorted(pts, key=lambda p: (p[0], -p[1])):
        k = seen[ep] = seen.get(ep, -1) + 1
        ax.annotate(f"ppl {math.exp(v):.0f}", (ep, v), textcoords="offset points",
                    xytext=(-8, -10 - 9 * k), ha="right", fontsize=7)
    ax.annotate(f"ppl {math.exp(bh['val'][i12]):.0f}", (12, bh["val"][i12]), textcoords="offset points",
                xytext=(4, 8), fontsize=7, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "best_combo.png", dpi=120, bbox_inches="tight")

    print("\n설정                 최저val(에폭)   ep12    ep24    ppl     깨진글자  분류 val  test")
    if base:
        print(f"{'기본 모델':<17}{base['best_val']:.3f} (12)     {base['val_ep12']:.3f}   -       "
              f"{base['perplexity']:<8.1f}{base['broken_char_ratio']*100:<10.1f}{base['val_acc']*100:<10.1f}{base['test_acc']*100:.1f}")
    for name, r in res.items():
        print(f"{name:<21}{r['best_val']:.3f} ({r['best_epoch']:>2})     {r['val_ep12']:.3f}   {r['val_ep24']:.3f}   "
              f"{r['perplexity']:<8.1f}{r['broken_char_ratio']*100:<10.1f}{r['val_acc']*100:<10.1f}{r['test_acc']*100:.1f}")
    print(f"\n총 {(time.time()-t_all)/60:.1f}분")


if __name__ == "__main__":
    main()
