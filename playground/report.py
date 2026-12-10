"""sweep.py 결과로 Ⅶ(분류 정확도·PPL·생성)과 표·그래프를 만듭니다. 사용: python playground/report.py"""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from sweep import DATA, ROOT, RUNS, build_model, settings, tokenizer  # sweep이 src/를 sys.path에 넣음
from finetune import (NSMCDataset, calc_accuracy_loader, load_sentiment_jsonl,
                      prepare_for_classification, train_classifier_simple)
from train import generate, text_to_token_ids, token_ids_to_text
from utils import get_device, set_seed

OUT = ROOT / "reports" / "methods"
# 결론(Ⅵ) 순위에 나오는 모델들. 각 실험의 최저 val 에폭 checkpoint를 씀.
FINALISTS = [("sweep", "lr3e-4"), ("sweep", "lr1e-3"), ("dropout", "drop0.3"),
             ("data_mix", "mix111"), ("data_mix", "mix70"), ("data_mix", "mix130")]
PROMPTS = ["이 영화는", "배우들의 연기가", "스토리가"]


def load_results():
    missing = [f"{e}/{n}" for e in RUNS for n in RUNS[e]
               if not (DATA / e / f"{n}.json").exists() or not (DATA / e / f"{n}.pth").exists()]
    if missing:
        raise SystemExit("FAIL 결과가 없는 실험 (sweep.py를 먼저 돌릴 것): " + ", ".join(missing))
    results = {e: {n: json.loads((DATA / e / f"{n}.json").read_text(encoding="utf-8")) for n in RUNS[e]}
               for e in RUNS}
    stale = [f"{e}/{n}" for e in RUNS for n in RUNS[e]
             if results[e][n]["settings"] != settings(RUNS[e][n])]
    if stale:
        raise SystemExit("FAIL 지금 설정과 다른 결과 (지우고 다시 돌릴 것): " + ", ".join(stale))
    return results


def best(run):
    return min(run["history"], key=lambda h: h["val"])


def row(name, run):
    h, b = run["history"], best(run)
    return (f"| {name} | {run['params']:,} | {h[11]['val']:.3f} | {h[-1]['val']:.3f} (ep{len(h)}) "
            f"| {b['val']:.3f} @{b['epoch']} | {math.exp(b['val']):.1f} | {h[-1]['val'] - h[-1]['train']:.2f} |")


def plot(exp, runs, key):
    plt.figure(figsize=(8, 4))
    for i, (name, run) in enumerate(runs.items()):
        plt.plot([h[key] for h in run["history"]], [h["val"] for h in run["history"]], label=name,
                 linestyle="-" if i < 10 else "--")  # 기본 색이 10개라 겹치는 선을 구분
    plt.xlabel(key)
    plt.ylabel("val loss")
    plt.title(exp)
    plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    plt.savefig(OUT / f"{exp}_{key}.png", dpi=120, bbox_inches="tight")
    plt.close()


def load_model(exp, name, device):
    model = build_model(settings(RUNS[exp][name]))
    model.load_state_dict(torch.load(DATA / exp / f"{name}.pth", map_location=device, weights_only=True))
    return model.to(device).eval()


def sample(model, device):
    tok, ctx = tokenizer(), model.pos_emb.num_embeddings
    return [token_ids_to_text(generate(model, text_to_token_ids(p, tok).to(device), 30, ctx), tok)
            .replace("\n", " ") for p in PROMPTS]


def sentiment_rows(split, limit=None):
    path = DATA / f"nsmc_sentiment_{split}.jsonl"
    rows = load_sentiment_jsonl(path, limit)
    if not rows or any(not r.get("text") or r.get("label") not in (0, 1) for r in rows):
        raise ValueError(f"{path}: 비었거나 text/label(0·1)이 잘못된 줄이 있음")
    return rows


def finetune(model, device, rows):
    """노트북 cell 46·50과 같은 조건: train 4,000 / val 800 / 3에폭 / LR 5e-4. 정확도는 test 전체."""
    tok = tokenizer()
    pad, ctx = tok.get_pad_id(), model.pos_emb.num_embeddings
    set_seed(42)
    sets = {k: NSMCDataset(v, tok, max_length=ctx, pad_token_id=pad) for k, v in rows.items()}
    train = DataLoader(sets["train"], 16, shuffle=True, drop_last=True,
                       generator=torch.Generator().manual_seed(42))
    val, test = DataLoader(sets["val"], 64), DataLoader(sets["test"], 64)
    model = prepare_for_classification(model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    train_classifier_simple(model, train, val, opt, device, num_epochs=3,
                            eval_freq=50, eval_iter=5, pad_token_id=pad)
    return calc_accuracy_loader(test, model, device, pad_token_id=pad)


def main():
    results = load_results()
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# methods.md 실험 결과", "", "PPL = exp(최저 val). 격차 = 마지막 에폭의 val − train.", ""]
    columns = ["| 실행 | 파라미터 | val@12 | 마지막 val | 최저 val | PPL | 격차 |", "|---" * 7 + "|"]
    for exp, runs in results.items():
        md += [f"## {exp}", "", *columns, *(row(n, r) for n, r in runs.items()), "", f"![]({exp}_epoch.png)", ""]
        plot(exp, runs, "epoch")
    plot("data_mix", results["data_mix"], "tokens_seen")
    md += ["본 토큰 수 기준:", "", "![](data_mix_tokens_seen.png)", ""]

    ranked = sorted(((best(r)["val"], e, n, best(r)["epoch"]) for e, rs in results.items()
                     for n, r in rs.items()))
    md += ["## 전체 순위 (최저 val)", "", "| 순위 | 실행 | 최저 val | 에폭 |", "|---|---|---|---|"]
    md += [f"| {i} | {e}/{n} | {v:.3f} | {ep} |" for i, (v, e, n, ep) in enumerate(ranked, 1)]

    md += ["", "## 재현 확인 (같은 설정끼리의 val 최대 차이)", ""]
    for a, b in ((("block_order", "attn_ffn"), ("sweep", "lr3e-4")), (("dropout", "drop0.1"), ("sweep", "lr3e-3"))):
        diff = max(abs(x["val"] - y["val"]) for x, y in
                   zip(results[a[0]][a[1]]["history"], results[b[0]][b[1]]["history"], strict=True))
        md.append(f"- {'/'.join(a)} vs {'/'.join(b)}: {diff:.4f}")

    device = get_device()
    rows = {"train": sentiment_rows("train", 4000), "val": sentiment_rows("val", 800),
            "test": sentiment_rows("test")}
    accuracy, texts = [], []
    for exp, name in FINALISTS:
        model = load_model(exp, name, device)
        texts += [f"| {exp}/{name} | " + " | ".join(t.replace("|", "\\|") for t in sample(model, device)) + " |"]
        accuracy.append(f"| {exp}/{name} | {finetune(model, device, rows) * 100:.2f}% |")
    md += ["", f"## 감정 분류 test 정확도 (test {len(rows['test']):,}건)", "", "| 사전 학습 | 정확도 |", "|---|---|", *accuracy]
    md += ["", "## 생성 비교 (greedy, 30 토큰)", "", "| 모델 | " + " | ".join(PROMPTS) + " |",
           "|---" * (len(PROMPTS) + 1) + "|", *texts, ""]
    (OUT / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("PASS", OUT / "results.md")


if __name__ == "__main__":
    main()
