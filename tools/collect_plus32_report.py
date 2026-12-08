# -*- coding: utf-8 -*-
"""plus32 학습 과정에서 나온 데이터를 reports/plus32/에 모으고 그래프를 그립니다.

사용법(단계가 끝날 때마다 다시 실행하면 갱신됩니다):
    python tools/collect_plus32_report.py
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "plus32"

# 원본 경로 -> reports/plus32/raw/ 아래 파일 이름
COPIES = {
    ROOT / "data/plus32/manifest.json": "corpus_manifest.json",
    ROOT / "data/bpe_vocab_plus32.json.sample.json": "vocab_sample.json",
    ROOT / "data/plus32/vocab_train.log": "vocab_train.log",
    ROOT / "data/plus32_train.log": "train_log.csv",
    ROOT / ".omc/logs/ac7_resume.log": "ac7_resume_test.log",
}
EVALS = {"plus 13M": OUT / "eval_bpc_plus13m.txt", "plus32": OUT / "eval_bpc_plus32.txt"}
BPC_RE = re.compile(r"^\s*(nsmc|wiki|total)\s*:.*BPC=([0-9.]+)", re.M)


def parse_eval(text):
    """eval_bpc.py 출력에서 {'nsmc': bpc, 'wiki': bpc, 'total': bpc}를 꺼냅니다."""
    found = {name: float(v) for name, v in BPC_RE.findall(text)}
    if set(found) != {"nsmc", "wiki", "total"}:
        raise ValueError(f"eval_bpc 출력 형식이 아닙니다: {sorted(found)}")
    return found


def read_train_log(path):
    """train_plus32.py CSV 로그를 읽습니다. '#' 줄(stop reason)은 따로 돌려줍니다."""
    lines = path.read_text(encoding="utf-8").splitlines()
    notes = [ln for ln in lines if ln.startswith("#")]
    rows = list(csv.DictReader(ln for ln in lines if ln and not ln.startswith("#")))
    if not rows or "step" not in rows[0]:
        raise ValueError(f"{path}: 학습 로그 헤더가 없습니다")
    return rows, notes


def _col(rows, key):
    return [float(r[key]) if r.get(key) not in ("", None) else float("nan") for r in rows]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def chart_corpus(manifest, plt):
    src = manifest["sources"]
    names = ["ko 위키백과", "나무위키", "NSMC (x4)"]
    chars = [src["wiki"]["train_chars"], src["namu"]["train_chars"], src["nsmc"]["train_chars"] * 4]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, [c / 1e6 for c in chars], color=["#4C72B0", "#55A868", "#C44E52"])
    ax.bar_label(bars, labels=[f"{c / 1e6:,.0f}M" for c in chars])
    ax.set_ylabel("train 글자 수 (백만)")
    ax.set_title("plus32 학습 코퍼스 구성")
    fig.tight_layout()
    fig.savefig(OUT / "chart_corpus.png", dpi=150)
    plt.close(fig)


def chart_precision(meas, plt):
    runs = meas["precision_bench"]["runs"]
    order = ["fp32", "tf32", "bf16"]
    best = {p: max(r["tok_per_s"] for r in runs if r["precision"] == p) for p in order}
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(order, [best[p] / 1000 for p in order], color=["#8172B2", "#64B5CD", "#DD8452"])
    ax.bar_label(bars, labels=[f"{best[p] / 1000:.1f}k" for p in order])
    ax.set_ylabel("학습 속도 (천 tok/s)")
    ax.set_title("정밀도별 학습 속도 (RTX 5070, plus32, batch 32)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_precision.png", dpi=150)
    plt.close(fig)


def chart_training(rows, plt):
    tokens = [t / 1e6 for t in _col(rows, "tokens")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, label in (("train_loss", "train"), ("dev_mean", "dev (평균)"),
                       ("val_nsmc", "고정 val NSMC"), ("val_wiki", "고정 val 위키")):
        ax.plot(tokens, _col(rows, key), label=label)
    ax.set_xlabel("학습한 token 수 (백만)")
    ax.set_ylabel("loss (nats/token)")
    ax.set_title("plus32 학습 곡선")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart_train_loss.png", dpi=150)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot(tokens, _col(rows, "lr"))
    a1.set_title("learning rate")
    a1.set_xlabel("token (백만)")
    a2.plot(tokens, [s / 1000 for s in _col(rows, "tok_per_s")])
    a2.set_title("학습 속도 (천 tok/s)")
    a2.set_xlabel("token (백만)")
    fig.tight_layout()
    fig.savefig(OUT / "chart_lr_speed.png", dpi=150)
    plt.close(fig)


def chart_bpc(results, plt):
    import numpy as np
    segs = ["nsmc", "wiki", "total"]
    x = np.arange(len(segs))
    width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, bpc) in enumerate(results.items()):
        bars = ax.bar(x + i * width, [bpc[s] for s in segs], width, label=name)
        ax.bar_label(bars, fmt="%.3f")
    ax.set_xticks(x + width * (len(results) - 1) / 2, ["NSMC 리뷰", "위키", "전체"])
    ax.set_ylabel("BPC (낮을수록 좋음)")
    ax.set_title("고정 val 텍스트 BPC 비교")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "chart_bpc.png", dpi=150)
    plt.close(fig)


def write_summary(manifest, rows, notes, results, meas):
    lines = ["# plus32 학습 데이터 요약", "",
             "`python tools/collect_plus32_report.py`가 자동으로 만듭니다. 손으로 고치지 않습니다.", ""]
    p = meas["params"]
    lines += ["## 모델", "", "| 모델 | 파라미터 |", "|---|---|",
              f"| plus 13M | {p['plus_13m']:,} |", f"| plus32 | {p['plus32']:,} ({p['plus32_config']}) |", ""]
    if manifest:
        lines += ["## 코퍼스", "", "| 출처 | 원본 행 | train 문서 | train 글자 | dev 글자 | val 때문에 제외 |",
                  "|---|---|---|---|---|---|"]
        for key, s in manifest["sources"].items():
            excl = s.get("excluded_val", 0) + s.get("line_hash_articles", 0)
            lines.append(f"| {key} | {s['rows']:,} | {s['train_articles']:,} | {s['train_chars']:,} | "
                         f"{s['dev_chars']:,} | {excl:,} |")
        lines.append("")
    if rows:
        last, best = rows[-1], min(rows, key=lambda r: float(r["dev_mean"]))
        lines += ["## 학습 진행", "",
                  f"- 기록된 eval 수: {len(rows)} / 마지막 step {last['step']} "
                  f"({float(last['tokens']) / 1e6:,.0f}M tokens, {float(last['elapsed_s']) / 3600:.2f} h)",
                  f"- step 0 dev loss: {rows[0]['dev_mean']} -> best dev loss {best['dev_mean']} (step {best['step']})",
                  *[f"- {n.lstrip('# ')}" for n in notes], ""]
    if results:
        lines += ["## 고정 val BPC", "", "| 모델 | NSMC | 위키 | 전체 |", "|---|---|---|---|"]
        lines += [f"| {n} | {b['nsmc']:.4f} | {b['wiki']:.4f} | {b['total']:.4f} |" for n, b in results.items()]
        lines.append("")
    lines += ["## 파일", "",
              "- `measurements.json`: 세션 중 측정값 (정밀도별 속도, fast BPE 속도, vocab probe 시간 등)",
              "- `eval_bpc_*.txt`: `tools/eval_bpc.py` 출력 원문",
              "- `raw/`: 코퍼스 manifest, vocab 표본 구성, vocab 학습 로그, 학습 CSV 로그, resume 테스트 로그 사본",
              "- `chart_*.png`: 위 데이터로 그린 그래프", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for src, name in COPIES.items():
        if src.is_file() and src.stat().st_size > 0:
            shutil.copy2(src, raw / name)
            print(f"COPY    {name}")
        else:
            print(f"MISSING {src.relative_to(ROOT)} (아직 안 만들어짐)")

    meas = json.loads((OUT / "measurements.json").read_text(encoding="utf-8"))
    manifest_path = raw / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    rows, notes = read_train_log(raw / "train_log.csv") if (raw / "train_log.csv").is_file() else ([], [])
    results = {n: parse_eval(p.read_text(encoding="utf-8")) for n, p in EVALS.items() if p.is_file()}

    plt = _plt()
    chart_precision(meas, plt)
    print("CHART   chart_precision.png")
    if manifest:
        chart_corpus(manifest, plt)
        print("CHART   chart_corpus.png")
    if rows:
        chart_training(rows, plt)
        print("CHART   chart_train_loss.png, chart_lr_speed.png")
    if results:
        chart_bpc(results, plt)
        print(f"CHART   chart_bpc.png ({', '.join(results)})")
    write_summary(manifest, rows, notes, results, meas)
    print(f"SUMMARY {(OUT / 'SUMMARY.md').relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
