# -*- coding: utf-8 -*-
"""temperature / top-k / top-p 조합을 비교합니다. CPU만 씁니다.

    python tools/sampling_compare.py generate     # 29개 설정 x prompt 5개 -> samples.json, blind.txt
    (blind.txt를 읽고 reports/sampling/scores.csv에 id,fluency,coherence (각 1~5)를 적습니다)
    python tools/sampling_compare.py report       # 점수 집계, 그래프, RESULTS.md (학습 그래프 포함)
"""
import argparse
import csv
import itertools
import json
import os
import random
import shutil
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

from sampling import sample_ids

PROMPTS = ["이 영화는", "배우들의 연기가", "마지막 장면에서", "대한민국은", "조선 시대의"]
MAX_NEW = 60
BASELINES = {"greedy": {"temperature": 0.0}, "unset_t1.0": {"temperature": 1.0}}


def grid():
    out = {}
    for t, k, p in itertools.product((0.5, 0.8, 1.2), (None, 20, 50), (None, 0.9, 0.95)):
        out[f"t{t}_k{k or '-'}_p{p or '-'}"] = {"temperature": t, "top_k": k, "top_p": p}
    return out


def rank(scores_by_setting):
    """grid 설정을 평균 점수 내림차순으로 세워 (최적, 중간) 이름을 돌려줍니다. 동점은 이름순."""
    names = sorted((n for n in scores_by_setting if n not in BASELINES),
                   key=lambda n: (-mean(scores_by_setting[n]), n))
    return names[0], names[len(names) // 2]


def tied(scores_by_setting, name):
    """grid에서 name과 평균 점수가 같은 다른 설정들."""
    target = mean(scores_by_setting[name])
    return sorted(n for n, s in scores_by_setting.items()
                  if n != name and n not in BASELINES and mean(s) == target)


def repetition(ids, n=3):
    """앞에서 이미 나온 n-gram의 비율. 0이면 반복 없음."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def generate(args):
    from bpe import BPETokenizer
    from configs import BASIC_CONFIG, assert_vocab_match
    from model import GPTModel

    if (args.out / "scores.csv").exists():
        raise SystemExit(f"{args.out}/scores.csv가 있습니다. 새 생성문에 옛 점수가 붙지 않도록 지우거나 옮기세요.")
    torch.set_num_threads(8)
    tokenizer = BPETokenizer().load(args.vocab)
    assert_vocab_match(BASIC_CONFIG, tokenizer)
    model = GPTModel(BASIC_CONFIG)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True)["model_state_dict"])
    model.eval()

    rows = []
    for name, setting in {**BASELINES, **grid()}.items():
        for i, prompt in enumerate(PROMPTS):
            # 같은 prompt는 모든 설정이 같은 seed를 써서 설정만 다르게 합니다.
            ids = sample_ids(model, tokenizer.encode(prompt), MAX_NEW, BASIC_CONFIG["context_length"],
                             seed=1000 + i, eos_id=tokenizer.get_eos_id(), **setting)
            rows.append({"setting": name, "params": setting, "prompt": prompt, "ids": ids,
                         "text": tokenizer.decode(ids)})
    random.Random(0).shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = i
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "samples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "blind.txt").write_text("".join(
        f"[{r['id']}] {r['prompt']} || {' '.join(r['text'].split())}\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)}개 생성 -> {args.out}/blind.txt")


def read_scores(path, count):
    scores = {}
    for row in csv.DictReader(open(path)):
        i, f, c = int(row["id"]), int(row["fluency"]), int(row["coherence"])
        if i in scores or not (1 <= f <= 5 and 1 <= c <= 5):
            raise SystemExit(f"{path}: id {i}가 중복이거나 점수가 1~5를 벗어납니다.")
        scores[i] = (f, c)
    if set(scores) != set(range(count)):
        raise SystemExit(f"{path}: id 0~{count - 1}이 모두 한 번씩 있어야 합니다. ({len(scores)}개)")
    return scores


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sampling_charts(table, picks, out):
    labels = [f"{label}\n{name}" for label, name in picks]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, title) in zip(axes, [("score", "score (fluency+coherence, 2-10)"),
                                       ("repetition", "repeated 3-gram ratio (lower is better)"),
                                       ("distinct", "distinct token ratio")]):
        bars = ax.bar(labels, [table[n][key] for _, n in picks], color=["#999999", "#bbbbbb", "#e6a23c", "#2b7bba"])
        ax.bar_label(bars, fmt="%.2f")
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=7)
    save(fig, out / "chart_compare.png")

    names = sorted(table, key=lambda n: table[n]["score"])
    color = {name: c for (_, name), c in zip(picks, ["#999999", "#bbbbbb", "#e6a23c", "#2b7bba"])}
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(names, [table[n]["score"] for n in names], color=[color.get(n, "#a8c8e0") for n in names])
    ax.set_title("mean score of all 29 settings (n=5 each)")
    ax.tick_params(axis="y", labelsize=7)
    save(fig, out / "chart_all_settings.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, t in zip(axes, (0.5, 0.8, 1.2)):
        values = [[table[f"t{t}_k{k}_p{p}"]["score"] for p in ("-", 0.9, 0.95)] for k in ("-", 20, 50)]
        image = ax.imshow(values, vmin=2, vmax=10, cmap="viridis")
        ax.set_title(f"temperature {t}")
        ax.set_xticks(range(3), ["p none", "p 0.9", "p 0.95"])
        ax.set_yticks(range(3), ["k none", "k 20", "k 50"])
        for (i, j), v in np.ndenumerate(np.array(values)):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v < 7 else "black")
    fig.colorbar(image, ax=axes, shrink=0.8)
    fig.savefig(out / "chart_heatmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    return {k: [r[k] for r in rows] for k in rows[0]}


def numbers(values):
    return np.array(values, dtype=float)


def training_charts(run, out):
    steps, evals = read_csv(run / "steps.csv"), read_csv(run / "evals.csv")
    x = numbers(steps["step"])
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes[0, 0].plot(x, numbers(steps["loss"]), lw=0.5, label="step loss")
    for key in ("train_loss", "val_loss"):
        axes[0, 0].plot(numbers(evals["step"]), numbers(evals[key]), label=key)
    axes[0, 0].legend()
    for ax, key in zip(axes.flat[1:], ("lr", "grad_norm", "tok_per_s", "cpu_percent", "rss_mb")):
        ax.plot(x, numbers(steps[key]), lw=0.7)
        ax.set_title("system CPU% (whole machine)" if key == "cpu_percent" else key)
    axes[0, 0].set_title("loss")
    for ax in axes.flat:
        ax.set_xlabel("step")
    save(fig, out / "chart_training.png")

    params = read_csv(run / "params.csv")
    names = list(dict.fromkeys(params["param"]))
    columns = sorted(set(map(int, params["step"])))
    fig, axes = plt.subplots(1, 3, figsize=(18, max(6, len(names) * 0.17)), sharey=True)
    for ax, key in zip(axes, ("grad_norm", "weight_norm", "update_ratio")):
        values = np.full((len(names), len(columns)), np.nan)
        for step, name, v in zip(params["step"], params["param"], params[key]):
            values[names.index(name), columns.index(int(step))] = np.log10(max(float(v), 1e-12))
        image = ax.imshow(values, aspect="auto", cmap="viridis")
        ax.set_title(f"log10 {key}")
        ax.set_xlabel("step")
        ax.set_xticks(range(len(columns))[::4], columns[::4], fontsize=6, rotation=90)
        fig.colorbar(image, ax=ax)
    axes[0].set_yticks(range(len(names)), names, fontsize=6)
    save(fig, out / "chart_layers.png")

    probs = [json.loads(line) for line in open(run / "probs.jsonl", encoding="utf-8")]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for prompt in dict.fromkeys(p["prompt"] for p in probs):
        mine = [p for p in probs if p["prompt"] == prompt]
        ax.plot([p["step"] for p in mine], [p["entropy"] for p in mine], label=prompt)
    ax.set_title("next-token entropy (nats)")
    ax.set_xlabel("step")
    ax.legend()
    save(fig, out / "chart_entropy.png")

    files = sorted((run / "attention").glob("step_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    picked = [files[0], files[len(files) // 2], files[-1]]
    layers = len(np.load(picked[0]).files)
    fig, axes = plt.subplots(len(picked), layers, figsize=(3 * layers, 3 * len(picked)), squeeze=False)
    maps = [[np.load(path)[f"layer{i}"].mean(0) for i in range(layers)] for path in picked]
    top = max(m.max() for row in maps for m in row)
    for row, path, row_maps in zip(axes, picked, maps):
        for i, (ax, values) in enumerate(zip(row, row_maps)):
            image = ax.imshow(values, vmin=0, vmax=top, cmap="viridis")
            ax.set_title(f"{path.stem} layer {i} (head mean)", fontsize=8)
    fig.colorbar(image, ax=axes, shrink=0.6)
    fig.savefig(out / "chart_attention.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def report(args):
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    rows = json.loads((args.out / "samples.json").read_text(encoding="utf-8"))
    scores = read_scores(args.out / "scores.csv", len(rows))
    by_setting = {}
    for row in rows:
        row["fluency"], row["coherence"] = scores[row["id"]]
        by_setting.setdefault(row["setting"], []).append(row)
    table = {name: {"score": mean(r["fluency"] + r["coherence"] for r in group),
                    "fluency": mean(r["fluency"] for r in group),
                    "coherence": mean(r["coherence"] for r in group),
                    "repetition": mean(repetition(r["ids"]) for r in group),
                    "distinct": mean(len(set(r["ids"])) / max(len(r["ids"]), 1) for r in group),
                    "length": mean(len(r["ids"]) for r in group)}
             for name, group in by_setting.items()}
    totals = {n: [r["fluency"] + r["coherence"] for r in g] for n, g in by_setting.items()}
    best, middle = rank(totals)
    picks = [("greedy", "greedy"), ("unset", "unset_t1.0"), ("median", middle), ("best", best)]

    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", *next(iter(table.values()))])
        for name in sorted(table, key=lambda n: -table[n]["score"]):
            writer.writerow([name, *(round(v, 3) for v in table[name].values())])
    sampling_charts(table, picks, args.out)
    training_charts(args.run, args.out)
    raw = args.out / "raw"
    raw.mkdir(exist_ok=True)
    for name in ("run.json", "steps.csv", "evals.csv", "params.csv", "probs.jsonl", "samples.jsonl"):
        shutil.copy(args.run / name, raw / name)

    lines = ["# Sampling comparison (basic model, CPU)", "",
             "Scores: Claude read each sample with the setting hidden; fluency 1-5 + coherence 1-5. "
             "5 prompts per setting, one seed per prompt, so small gaps are noise.", "",
             "| role | setting | score | fluency | coherence | repetition | distinct |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, name in picks:
        t = table[name]
        lines.append(f"| {label} | `{name}` | {t['score']:.2f} | {t['fluency']:.2f} | {t['coherence']:.2f} "
                     f"| {t['repetition']:.2f} | {t['distinct']:.2f} |")
    lines.append("")
    for label, name in picks[2:]:
        same = tied(totals, name)
        lines.append(f"- {label} ties (picked by name order): {', '.join(f'`{n}`' for n in same) or 'none'}")
    lines += ["", "In the training charts, train and val loss are not comparable with each other: the train text is "
              "about 65% wiki and the val text about 90% wiki. `cpu_percent` is the whole machine (a GPU training "
              "run was also using it), so it and `tok_per_s` include outside load."]
    lines += ["", *(f"![{n}]({n}.png)" for n in ("chart_compare", "chart_all_settings", "chart_heatmap",
                                                 "chart_training", "chart_layers", "chart_entropy",
                                                 "chart_attention")), "", "## Examples"]
    for prompt in PROMPTS:
        lines += ["", f"### {prompt}"]
        for label, name in picks:
            row = next(r for r in by_setting[name] if r["prompt"] == prompt)
            lines.append(f"- **{label}** ({row['fluency']}+{row['coherence']}): {' '.join(row['text'].split())}")
    (args.out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"best {best} {table[best]['score']:.2f} | median {middle} {table[middle]['score']:.2f} | "
          f"greedy {table['greedy']['score']:.2f} | unset {table['unset_t1.0']['score']:.2f}")


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # GPU는 다른 학습이 쓰는 중
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("generate", "report"))
    ap.add_argument("--run", type=Path, default=Path("data/basic_cpu"))
    ap.add_argument("--ckpt", type=Path, default=None, help="기본: <run>/ckpt.pth")
    ap.add_argument("--vocab", default="data/nsmc_bpe_vocab_basic.json")
    ap.add_argument("--out", type=Path, default=Path("reports/sampling"))
    args = ap.parse_args()
    args.ckpt = args.ckpt or args.run / "ckpt.pth"
    {"generate": generate, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
