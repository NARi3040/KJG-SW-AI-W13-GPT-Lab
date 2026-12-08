# -*- coding: utf-8 -*-
"""plus32 사전 학습용 코퍼스(한국어 위키 + 나무위키 + NSMC)를 만듭니다.

입력 (data/raw/*.parquet는 미리 내려받아 둡니다. 없으면 curl 명령을 안내합니다):
    wikimedia/wikipedia 20231101.ko (CC BY-SA 4.0)
    heegyu/namuwiki-extracted (CC BY-NC-SA 2.0, 비상업)
    data/nsmc_sentiment_train.jsonl, data/{nsmc,wiki}_lm_val.txt, data/wiki_lm_train.txt

사용 (pyarrow 필요: pip install pyarrow):
    python tools/fetch_corpus.py                    # data/plus32/ 생성
    python tools/fetch_corpus.py --check-overlap    # val 텍스트가 train에 섞이지 않았는지 검사

결과: data/plus32/{train,dev}_{wiki,namu,nsmc}.txt, train_wiki_ids.txt, manifest.json
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from contextlib import nullcontext
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from fetch_wiki import MAX_ARTICLE, MIN_ARTICLE, clean

DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = DATA / "plus32"
HF = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}"
WIKI_FILES = {f"wiki-{i:04d}.parquet": HF.format("wikimedia/wikipedia", f"20231101.ko/train/{i:04d}.parquet")
              for i in range(3)}
NAMU_FILES = {"namu-0000.parquet": HF.format("heegyu/namuwiki-extracted", "default/train/0000.parquet")}
VAL_RATIO = 0.1              # fetch_wiki.py의 --val-ratio 기본값
MIN_LINE = 30                # 이보다 짧은 줄은 우연히 겹치므로 비교하지 않습니다.
DEV_RATIO = 0.001
DEV_CAP = 1_000_000          # 위키/나무위키 dev 각각의 최대 문자 수
NSMC_DEV_RATIO = 0.02
BATCH = 4000


def read_required(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"입력 파일이 없거나 비어 있습니다: {path}")
    return path.read_text(encoding="utf-8")


def replay_wiki(texts, train_bytes, val_bytes):
    """fetch_wiki.fetch()를 dump 순서대로 재현하여 val 문서의 row index 목록을 돌려줍니다."""
    target = len(train_bytes.decode()) + len(val_bytes.decode()) + 2
    kept, total = [], 0
    for index, raw in enumerate(texts):
        text = clean(raw or "")[:MAX_ARTICLE]
        if len(text) < MIN_ARTICLE:
            continue
        kept.append((index, text))
        total += len(text) + 1
        if total >= target:
            break
    split = max(1, int(len(kept) * (1 - VAL_RATIO)))
    if ("\n".join(t for _, t in kept[:split]).encode() != train_bytes
            or "\n".join(t for _, t in kept[split:]).encode() != val_bytes):
        raise SystemExit("위키 val 재현 실패: parquet에서 만든 텍스트가 wiki_lm_train/val.txt와 다릅니다. "
                         "val 문서를 특정할 수 없으므로 중단합니다.")
    return [index for index, _ in kept[split:]]


def val_line_set(*val_texts):
    return {line for text in val_texts for line in clean(text).split("\n") if len(line) >= MIN_LINE}


def matching_lines(article, lines):
    return [line for line in article.split("\n") if line in lines]


def iter_batches(files, columns):
    import pyarrow.parquet as pq

    for name in files:
        parquet = pq.ParquetFile(RAW / name)
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            raise SystemExit(f"{name}에 컬럼이 없습니다: {sorted(missing)}")
        for batch in parquet.iter_batches(batch_size=BATCH, columns=columns):
            yield batch.to_pydict()


def report_residue(seed, samples=20):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(RAW / next(iter(NAMU_FILES)))
    rng = random.Random(seed)
    groups = rng.sample(range(parquet.num_row_groups), min(samples, parquet.num_row_groups))
    texts = []
    for group in groups:
        column = parquet.read_row_group(group, columns=["text"]).column("text")
        texts.append(clean(column[rng.randrange(len(column))].as_py() or ""))
    counts = {mark: sum(t.count(mark) for t in texts) for mark in ("[[", "{{", "||")}
    print(f"namu 샘플 {len(texts)}개 ({sum(map(len, texts)):,}자) 마크업 잔여: {counts}", flush=True)
    return counts


def process_articles(pool, files, out, rng, val_lines, skip_rows=frozenset(), ids=None):
    """문서를 정리해 train에 흘려 쓰고, dev 후보만 모아 두었다가 나눕니다."""
    stats = Counter(rows=0, skipped_short=0, excluded_val=0, line_hash_articles=0,
                    train_articles=0, train_chars=0, dev_articles=0, dev_chars=0, max_article_chars=0)
    matched = Counter()
    candidates = []

    def write_train(article, row_id):
        out.write(article + "\n")
        stats["train_articles"] += 1
        stats["train_chars"] += len(article)
        if ids is not None:
            ids.write(f"{row_id}\n")

    columns = ["text"] if ids is None else ["id", "text"]
    for batch in iter_batches(files, columns):
        cleaned = pool.map(clean, [t or "" for t in batch["text"]], chunksize=50)
        for position, article in enumerate(cleaned):
            index = stats["rows"]
            stats["rows"] += 1
            if index in skip_rows:
                stats["excluded_val"] += 1
                continue
            if len(article) < MIN_ARTICLE:
                stats["skipped_short"] += 1
                continue
            hits = matching_lines(article, val_lines)
            if hits:
                stats["line_hash_articles"] += 1
                matched.update(hits)
                continue
            stats["max_article_chars"] = max(stats["max_article_chars"], len(article))
            row_id = batch["id"][position] if ids is not None else None
            if rng.random() < DEV_RATIO:
                candidates.append((article, row_id))
            else:
                write_train(article, row_id)
        print(f"  {files[0].split('-')[0]}: {stats['rows']:,}행", end="\r", flush=True)
    print()

    # 앞쪽 문서만 dev가 되지 않도록 섞은 뒤 상한까지 채우고, 넘친 문서는 train으로 돌려보냅니다.
    rng.shuffle(candidates)
    dev = []
    for article, row_id in candidates:
        if stats["dev_chars"] + len(article) <= DEV_CAP:
            dev.append(article)
            stats["dev_chars"] += len(article)
        else:
            write_train(article, row_id)
    stats["dev_articles"] = len(dev)
    if not stats["train_articles"] or not dev:
        raise SystemExit(f"{files[0]}: train 또는 dev 문서가 하나도 없습니다: {dict(stats)}")
    result = dict(stats, line_hash_dropped=True, top_matching_lines=matched.most_common(20))
    return dev, result


def read_nsmc(path, val_text):
    excluded_texts = {line.strip() for line in val_text.splitlines()}
    reviews, stats = [], Counter(rows=0, skipped_empty=0, excluded_val=0)
    for number, line in enumerate(read_required(path).splitlines(), 1):
        stats["rows"] += 1
        text = json.loads(line).get("text")
        if not isinstance(text, str):
            raise SystemExit(f"{path}:{number}: 'text' 문자열이 없습니다")
        text = " ".join(text.splitlines()).strip()
        if not text:
            stats["skipped_empty"] += 1
        elif text in excluded_texts:
            stats["excluded_val"] += 1
        else:
            reviews.append(text)
    return reviews, stats


def split_nsmc(reviews, rng):
    """고유한 리뷰 문장 중에서 dev를 뽑고, 그 문장의 중복은 모두 train에서 뺍니다."""
    unique = list(dict.fromkeys(reviews))
    dev = set(rng.sample(unique, int(len(unique) * NSMC_DEV_RATIO)))
    return [r for r in reviews if r not in dev], [r for r in unique if r in dev]


def build(seed):
    import pyarrow.parquet as pq

    missing = {n: u for n, u in {**WIKI_FILES, **NAMU_FILES}.items() if not (RAW / n).is_file()}
    if missing:
        for name, url in missing.items():
            print(f"파일이 없습니다. 먼저 받으세요:\n  curl -L --fail -o data/raw/{name} '{url}'")
        raise SystemExit(1)

    val_paths = {name: DATA / name for name in ("nsmc_lm_val.txt", "wiki_lm_val.txt")}
    nsmc_val = read_required(val_paths["nsmc_lm_val.txt"])
    wiki_val = read_required(val_paths["wiki_lm_val.txt"])
    read_required(DATA / "wiki_lm_train.txt")
    val_lines = val_line_set(nsmc_val, wiki_val)
    reviews, nsmc_stats = read_nsmc(DATA / "nsmc_sentiment_train.jsonl", nsmc_val)

    report_residue(seed)

    wiki_rows = sum(pq.ParquetFile(RAW / n).metadata.num_rows for n in WIKI_FILES)
    texts = (t for batch in iter_batches(WIKI_FILES, ["text"]) for t in batch["text"])
    val_rows = replay_wiki(texts, (DATA / "wiki_lm_train.txt").read_bytes(),
                           val_paths["wiki_lm_val.txt"].read_bytes())
    print(f"위키 val 재현 성공: val 문서 {len(val_rows):,}개 제외 (전체 {wiki_rows:,}행)", flush=True)
    wanted = set(val_rows)
    val_ids, offset = [], 0
    for batch in iter_batches(WIKI_FILES, ["id"]):
        val_ids += [row_id for i, row_id in enumerate(batch["id"], offset) if i in wanted]
        offset += len(batch["id"])
        if offset > val_rows[-1]:
            break

    OUT.mkdir(parents=True, exist_ok=True)
    names = [f"{part}_{source}.txt" for part in ("train", "dev") for source in ("wiki", "namu", "nsmc")]
    names.append("train_wiki_ids.txt")

    def tmp(name):
        return open(OUT / (name + ".tmp"), "w", encoding="utf-8")

    sources = {}
    with Pool() as pool:
        for source, files, options in (("wiki", WIKI_FILES, {"skip_rows": wanted}),
                                       ("namu", NAMU_FILES, {})):
            ids_file = tmp("train_wiki_ids.txt") if source == "wiki" else nullcontext()
            with tmp(f"train_{source}.txt") as out, ids_file as ids:
                dev, sources[source] = process_articles(
                    pool, list(files), out, random.Random(f"{seed}-{source}"), val_lines,
                    ids=ids, **options)
            with tmp(f"dev_{source}.txt") as out:
                out.writelines(article + "\n" for article in dev)

    for part, chosen in zip(("train", "dev"), split_nsmc(reviews, random.Random(f"{seed}-nsmc"))):
        with tmp(f"{part}_nsmc.txt") as out:
            out.writelines(r + "\n" for r in chosen)
        nsmc_stats[f"{part}_articles"] = len(chosen)
        nsmc_stats[f"{part}_chars"] = sum(map(len, chosen))
    nsmc_stats["max_article_chars"] = max(map(len, reviews))
    sources["nsmc"] = dict(nsmc_stats)

    manifest = {
        "seed": seed,
        "val_sha256": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in val_paths.items()},
        "wiki_val_excluded": len(val_rows),
        "wiki_val_row_indices": val_rows,
        "wiki_val_row_ids": val_ids,
        "sources": sources,
    }
    with tmp("manifest.json") as out:
        json.dump(manifest, out, ensure_ascii=False, indent=1)
    for name in names + ["manifest.json"]:
        os.replace(OUT / (name + ".tmp"), OUT / name)

    for source, stats in sources.items():
        print(source, {k: v for k, v in stats.items() if k != "top_matching_lines"})


def check_overlap():
    """val 문서/문장이 train에 있으면 1을 돌려줍니다."""
    manifest = json.loads(read_required(OUT / "manifest.json"))
    val_ids = set(manifest["wiki_val_row_ids"])
    train_ids = set(read_required(OUT / "train_wiki_ids.txt").split())
    if not val_ids or val_ids & train_ids:
        print(f"실패: val id {len(val_ids)}개 중 {len(val_ids & train_ids)}개가 train_wiki에 있습니다")
        return 1

    val_lines = val_line_set(read_required(DATA / "nsmc_lm_val.txt"), read_required(DATA / "wiki_lm_val.txt"))
    found = {}
    for source in ("wiki", "namu", "nsmc"):
        path = OUT / f"train_{source}.txt"
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"입력 파일이 없거나 비어 있습니다: {path}")
        with open(path, encoding="utf-8") as f:
            found[source] = Counter(line for line in (raw.rstrip("\n") for raw in f) if line in val_lines)
    counts = {source: sum(c.values()) for source, c in found.items()}
    for source, counter in found.items():
        for line, count in counter.most_common(5):
            print(f"  {source} x{count}: {line[:80]}")
    print("overlap " + " ".join(f"{source}={count}" for source, count in counts.items()))
    return 1 if any(counts.values()) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="dev 분할 시드")
    ap.add_argument("--check-overlap", action="store_true", help="이미 만든 data/plus32를 검사만 합니다")
    args = ap.parse_args()

    if args.check_overlap:
        raise SystemExit(check_overlap())
    build(args.seed)


if __name__ == "__main__":
    main()
