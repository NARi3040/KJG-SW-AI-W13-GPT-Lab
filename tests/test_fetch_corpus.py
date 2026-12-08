# -*- coding: utf-8 -*-
import json
import sys
from pathlib import Path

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


@pytest.mark.parametrize("train_ids, namu, expected", [
    ("1\n2", "무관한 줄", 0),
    ("1\n7", "무관한 줄", 1),   # val 문서 id가 train에 있음
    ("1\n2", LONG_LINE, 1),     # val 줄이 train_namu에 있음
])
def test_check_overlap(tmp_path, monkeypatch, train_ids, namu, expected):
    monkeypatch.setattr(fetch_corpus, "DATA", tmp_path)
    monkeypatch.setattr(fetch_corpus, "OUT", tmp_path)
    files = {
        "manifest.json": json.dumps({"wiki_val_row_ids": ["7"]}),
        "train_wiki_ids.txt": train_ids,
        "nsmc_lm_val.txt": "재밌다",
        "wiki_lm_val.txt": LONG_LINE,
        "train_namu.txt": namu,
        "train_nsmc.txt": "별로다",
        "train_wiki.txt": LONG_LINE,  # 위키의 줄 겹침은 참고용이라 실패가 아닙니다.
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text + "\n", encoding="utf-8")
    assert fetch_corpus.check_overlap() == expected
