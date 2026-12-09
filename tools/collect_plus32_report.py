# -*- coding: utf-8 -*-
"""plus32 학습 과정에서 나온 데이터를 reports/plus32/에 모으고 그래프를 그립니다.

사용법(단계가 끝날 때마다 다시 실행하면 갱신됩니다):
    python tools/collect_plus32_report.py
"""
import csv
import json
import math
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
    ROOT / "data/plus32_stdout.log": "train_stdout.txt",
    ROOT / "data/plus32_gpu.csv": "gpu_usage.csv",
    ROOT / ".omc/logs/ac7_resume.log": "ac7_resume_test.log",
}
# 이름 -> (config, 출력 파일, 만드는 명령)
EVALS = {
    "basic 3M (10ep)": ("basic", OUT / "eval_bpc_basic_10ep.txt",
                 "--config basic --ckpt data/extra_ckpt_10ep.pth --vocab data/nsmc_bpe_vocab_basic.json"),
    "plus 13M": ("plus", OUT / "eval_bpc_plus13m.txt",
                 "--config plus --ckpt data/plus_ckpt.pth --vocab data/nsmc_bpe_vocab_basic.json"),
    "plus15 (같은 데이터)": ("plus15", OUT / "eval_bpc_plus15.txt",
                         "--config plus15 --ckpt data/plus15_ckpt.pth --vocab data/bpe_vocab_plus32.json"),
    "plus32": ("plus32", OUT / "eval_bpc_plus32.txt",
               "--config plus32 --ckpt data/plus32_ckpt.pth --vocab data/bpe_vocab_plus32.json"),
}
# 여러 epoch 이어 학습(--continue-from). epoch 1은 처음 학습한 파일 이름을 씁니다.
EPOCH_RUNS = ("plus32", "plus15")
EPOCHS = (1, 2, 3, 4)


def epoch_paths(config, epoch):
    """(eval_bpc 출력, 학습 로그) 경로."""
    if epoch == 1:
        return OUT / f"eval_bpc_{config}.txt", ROOT / f"data/{config}_train.log"
    return OUT / f"eval_bpc_{config}_ep{epoch}.txt", ROOT / f"data/{config}ep{epoch}_train.log"


BPC_RE = re.compile(r"^\s*(nsmc|wiki|total)\s*:.*BPC=([0-9.]+)", re.M)
LOG_COLUMNS = ("step", "tokens", "lr", "train_loss", "dev_mean", "val_nsmc", "val_wiki",
               "tok_per_s", "elapsed_s")
OPTIONAL_COLUMNS = {"lr", "train_loss", "tok_per_s"}  # step 0 eval 줄은 비어 있습니다
DESCRIPTIONS = {
    "measurements.json": "세션 중 측정값 (정밀도별 속도, fast BPE 속도, vocab probe 시간 등)",
    "corpus_manifest.json": "코퍼스 출처별 행·문서·글자 수, val 제외 내역",
    "vocab_sample.json": "vocab 학습 표본 구성",
    "vocab_train.log": "vocab 6000 학습 로그",
    "train_log.csv": "train_plus32.py eval 기록 (loss, lr, 속도, 경과 시간)",
    "ac7_resume_test.log": "중단 후 --resume 테스트 로그",
    "train_stdout.txt": "train_plus32.py 화면 출력 (총 step 계획, eval 줄)",
    "gpu_usage.csv": "학습 중 1분마다 nvidia-smi 기록 (사용률, 메모리, 온도, 전력)",
    "bench_gate_plus32.txt": "빠른 encoder와 교재 encoder 출력 비교 (불일치 0건이어야 함)",
    "encode_plus32.txt": "bin 파일별 token 수와 encode 시간",
    "chat_samples.txt": "tools/chat.py 생성 예시 (greedy, sampling)",
}


def parse_eval(text, config=None):
    """eval_bpc.py 출력에서 {'nsmc': bpc, 'wiki': bpc, 'total': bpc}를 꺼냅니다."""
    if config is not None and not text.startswith(f"config={config} "):
        raise ValueError(f"config={config} 출력이 아닙니다: {text.splitlines()[:1]}")
    found = {name: float(v) for name, v in BPC_RE.findall(text)}
    if set(found) != {"nsmc", "wiki", "total"}:
        raise ValueError(f"eval_bpc 출력 형식이 아닙니다: {sorted(found)}")
    return found


def read_train_log(path):
    """train_plus32.py CSV 로그를 읽습니다. '#' 줄(stop reason)은 따로 돌려줍니다.

    resume 때문에 같은 step이 다시 나오면 앞의 기록을 버리고, step 0이 다시 나오면
    (새 학습이 같은 로그에 이어 붙은 경우) 마지막 학습만 남깁니다.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    header, rows, notes = None, [], []
    for lineno, line in enumerate(lines, 1):
        if not line:
            continue
        if line.startswith("#"):
            notes.append(line)
            continue
        values = next(csv.reader([line]))
        if header is None:
            header = values
            missing = [c for c in LOG_COLUMNS if c not in header]
            if missing:
                raise ValueError(f"{path}:{lineno}: 학습 로그 헤더에 {missing} 열이 없습니다")
            continue
        if len(values) != len(header):
            if lineno == len(lines):  # 기록 중이거나 중단돼 잘린 마지막 줄
                print(f"SKIP    {path.name}:{lineno} 잘린 마지막 줄")
                continue
            raise ValueError(f"{path}:{lineno}: 열 수 {len(values)} != {len(header)}")
        row = dict(zip(header, values))
        for col in LOG_COLUMNS:
            if row[col] == "" and col in OPTIONAL_COLUMNS:
                continue
            try:
                ok = math.isfinite(float(row[col]))
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{path}:{lineno}: {col}={row[col]!r}는 유한한 숫자가 아닙니다")
        step = int(float(row["step"]))
        if step == 0:
            rows, notes = [], []
        rows = [r for r in rows if int(r["step"]) < step]
        rows.append(row)
    if header is None:
        raise ValueError(f"{path}: 학습 로그 헤더가 없습니다")
    return rows, notes


def train_hours(rows):
    """elapsed_s는 프로세스마다 0부터 다시 셉니다. resume 구간을 더한 eval 기록 기준 시간."""
    total = prev = 0.0
    for elapsed in _col(rows, "elapsed_s"):
        if elapsed < prev:
            total += prev
        prev = elapsed
    return (total + prev) / 3600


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
    ax.set_ylim(0, max(b[s] for b in results.values() for s in segs) * 1.3)   # 위쪽 범례가 막대를 가리지 않게
    ax.legend(loc="upper center", ncol=len(results), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_bpc.png", dpi=150)
    plt.close(fig)


def chart_epochs(epochs, logs, plt):
    """왼쪽: epoch별 고정 val BPC(전체). 오른쪽: epoch를 이은 dev loss 곡선(다시 warmup한 자리에서 튐)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    color = {config: f"C{i}" for i, config in enumerate(EPOCH_RUNS)}   # 한쪽이 빠져도 모델별 색은 같습니다
    for config, by_epoch in epochs.items():
        xs = sorted(by_epoch)
        ys = [by_epoch[e]["total"] for e in xs]
        a1.plot(xs, ys, marker="o", label=config, color=color[config])
        for x, y in zip(xs, ys):
            a1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center")
    a1.set_xticks(EPOCHS)
    a1.set_xlabel("epoch")
    a1.set_ylabel("BPC 전체 (낮을수록 좋음)")
    a1.set_title("epoch별 고정 val BPC")
    a1.legend()
    a1.grid(alpha=0.3)
    for config, rows in logs.items():
        a2.plot([t / 1e9 for t in _col(rows, "tokens")], _col(rows, "dev_mean"), label=config, color=color[config])
    a2.set_xlabel("학습한 token 수 (십억)")
    a2.set_ylabel("dev loss (nats/token)")
    a2.set_ylim(None, 4.5)   # step 0의 8.86까지 그리면 epoch마다 튀는 폭이 안 보입니다
    a2.set_title("epoch를 이은 dev loss")
    a2.legend()
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "chart_epochs.png", dpi=150)
    plt.close(fig)


def write_summary(manifest, rows, notes, results, meas, epochs=None):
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
                  f"({float(last['tokens']) / 1e6:,.0f}M tokens)",
                  f"- 학습 시간: {train_hours(rows):.2f} h (eval 기록 기준, resume 구간 합산)",
                  f"- step 0 dev loss: {rows[0]['dev_mean']} -> best dev loss {best['dev_mean']} (step {best['step']})",
                  *[f"- {n.removeprefix('#').strip()}" for n in notes], ""]
    if results:
        lines += ["## 고정 val BPC", "", "| 모델 | NSMC | 위키 | 전체 |", "|---|---|---|---|"]
        lines += [f"| {n} | {b['nsmc']:.4f} | {b['wiki']:.4f} | {b['total']:.4f} |" for n, b in results.items()]
        lines.append("")
    if epochs:
        lines += ["## epoch별 고정 val BPC", "", "| 모델 | epoch | NSMC | 위키 | 전체 |", "|---|---|---|---|---|"]
        lines += [f"| {config} | {e} | {b['nsmc']:.4f} | {b['wiki']:.4f} | {b['total']:.4f} |"
                  for config, by_epoch in epochs.items() for e, b in sorted(by_epoch.items())]
        lines.append("")
    lines += ["## 파일", ""]
    for path in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SUMMARY.md"):
        desc = DESCRIPTIONS.get(path.name) or ("tools/eval_bpc.py 출력 원문" if path.name.startswith("eval_")
                                               else "그래프" if path.suffix == ".png"
                                               else "epoch별 train_plus32.py eval 기록" if path.parent.name == "epochs"
                                               else "")
        lines.append(f"- `{path.relative_to(OUT)}`: {desc}")
    lines.append("")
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
    bad = []
    rows, notes = [], []
    if (raw / "train_log.csv").is_file():
        try:
            rows, notes = read_train_log(raw / "train_log.csv")
        except ValueError as exc:
            print(f"SKIP    {exc}")
            bad.append("train_log.csv")
    results = {}
    for name, (config, path, args) in EVALS.items():
        rel = path.relative_to(ROOT)
        if not path.is_file():
            print(f"MISSING {rel} (python tools/eval_bpc.py {args} > {rel})")
            continue
        try:
            results[name] = parse_eval(path.read_text(encoding="utf-8"), config)
        except ValueError as exc:
            print(f"SKIP    {rel}: {exc}")
            bad.append(rel)

    epochs, logs = {}, {}
    (raw / "epochs").mkdir(exist_ok=True)
    for config in EPOCH_RUNS:
        for e in EPOCHS:
            path, log = epoch_paths(config, e)
            copy = raw / "epochs" / f"{config}_ep{e}.csv"   # data/가 없는 clone에서는 commit된 사본을 읽습니다
            if log.is_file() and log.stat().st_size > 0:
                shutil.copy2(log, copy)
            if not copy.is_file():
                print(f"MISSING {log.relative_to(ROOT)} (dev loss 그래프에서 이 epoch가 빠집니다)")
            else:
                try:
                    logs.setdefault(config, []).extend(read_train_log(copy)[0])
                except ValueError as exc:
                    print(f"SKIP    {exc}")
                    bad.append(log.name)
            if path.is_file():
                try:
                    epochs.setdefault(config, {})[e] = parse_eval(path.read_text(encoding="utf-8"), config)
                except ValueError as exc:
                    print(f"SKIP    {path.name}: {exc}")
                    bad.append(path.name)
            else:
                print(f"MISSING {path.relative_to(ROOT)}")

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
    if epochs:
        chart_epochs(epochs, logs, plt)
        print(f"CHART   chart_epochs.png ({', '.join(f'{c} {sorted(v)}' for c, v in epochs.items())})")
    write_summary(manifest, rows, notes, results, meas, epochs)
    print(f"SUMMARY {(OUT / 'SUMMARY.md').relative_to(ROOT)}")
    if bad:
        print(f"FAIL    읽지 못한 입력 {len(bad)}개: {', '.join(map(str, bad))}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
