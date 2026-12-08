# -*- coding: utf-8 -*-
import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import fetch_corpus

LONG_LINE = "이 줄은 검증 텍스트에 들어 있는 서른 글자가 넘는 긴 문장입니다."


def _rows():
    # row 3과 7은 200자 미만이라 버려지고, 남은 8개 중 마지막 1개(row 9)가 val입니다.
    return [chr(ord("가") + i) * (50 if i in (3, 7) else 300) for i in range(10)]


def test_replay_wiki_returns_val_row_indices():
    rows = _rows()
    train = "\n".join(rows[i] for i in (0, 1, 2, 4, 5, 6, 8)).encode()
    val = rows[9].encode()
    assert fetch_corpus.replay_wiki(rows + ["힣" * 300], train, val) == [9]


def test_replay_wiki_aborts_on_mismatch():
    with pytest.raises(SystemExit, match="재현 실패"):
        fetch_corpus.replay_wiki(_rows(), ("나" * 300).encode(), ("가" * 300).encode())


def test_line_hash_matches_only_long_val_lines():
    lines = fetch_corpus.val_line_set(f"짧은 줄\n  {LONG_LINE}  ")
    assert lines == {LONG_LINE}
    assert fetch_corpus.matching_lines(f"첫 줄\n짧은 줄\n{LONG_LINE}", lines) == [LONG_LINE]
    assert fetch_corpus.matching_lines(f"첫 줄\n앞에 덧붙인 {LONG_LINE}", lines) == []


@pytest.mark.parametrize("train_ids, namu, wiki, expected", [
    ("1\n2", "무관한 줄", "무관한 줄", 0),
    ("1\n7", "무관한 줄", "무관한 줄", 1),   # val 문서 id가 train에 있음
    ("1\n2", LONG_LINE, "무관한 줄", 1),     # val 줄이 train_namu에 있음
    ("1\n2", "무관한 줄", LONG_LINE, 1),     # val 줄이 train_wiki에 있음
])
def test_check_overlap(tmp_path, monkeypatch, train_ids, namu, wiki, expected):
    monkeypatch.setattr(fetch_corpus, "DATA", tmp_path)
    monkeypatch.setattr(fetch_corpus, "OUT", tmp_path)
    files = {
        "manifest.json": json.dumps({"wiki_val_row_ids": ["7"]}),
        "train_wiki_ids.txt": train_ids,
        "nsmc_lm_val.txt": "재밌다",
        "wiki_lm_val.txt": LONG_LINE,
        "train_namu.txt": namu,
        "train_nsmc.txt": "별로다",
        "train_wiki.txt": wiki,
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text + "\n", encoding="utf-8")
    assert fetch_corpus.check_overlap() == expected


def test_process_articles_drops_val_lines_from_train_and_dev(monkeypatch):
    clean_articles = [chr(ord("가") + i) * 300 for i in range(20)]
    leaked = [f"{article}\n{LONG_LINE}" for article in clean_articles]
    batch = {"id": [str(i) for i in range(40)], "text": clean_articles + leaked}
    monkeypatch.setattr(fetch_corpus, "iter_batches", lambda files, columns: [batch])
    monkeypatch.setattr(fetch_corpus, "DEV_RATIO", 0.5)
    pool = SimpleNamespace(map=lambda f, items, chunksize: [f(item) for item in items])
    out, ids = io.StringIO(), io.StringIO()

    dev, stats = fetch_corpus.process_articles(pool, ["wiki-0000.parquet"], out, random.Random(0), {LONG_LINE},
                                               skip_rows={0}, ids=ids)

    assert sorted(out.getvalue().split() + dev) == clean_articles[1:]
    assert "0" not in ids.getvalue().split()
    assert stats["excluded_val"] == 1
    assert stats["line_hash_articles"] == 20
    assert stats["top_matching_lines"] == [(LONG_LINE, 20)]


def test_split_nsmc_keeps_dev_texts_out_of_train():
    reviews = [f"리뷰 {i}" for i in range(100)] * 3

    train, dev = fetch_corpus.split_nsmc(reviews, random.Random(0))

    assert len(dev) == len(set(dev)) == 2
    assert not set(train) & set(dev)
    assert len(train) == 294
