# -*- coding: utf-8 -*-
"""tools/train_vocab.py --sources 표본 추출 테스트."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from train_vocab import sample_sources


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_sample_sources_share_and_join(tmp_path):
    a = _write(tmp_path / "a.txt", [f"위키 문장 {i:05d}" for i in range(4000)])
    b = _write(tmp_path / "b.txt", [f"나무 문장 {i:05d}" for i in range(4000)])
    n = _write(tmp_path / "n.txt", [f"리뷰 {i:05d}" for i in range(4000)])
    corpus, comp = sample_sources([a, b], n, chars=20_000, nsmc_share=0.10, seed=1)

    assert "\n" not in corpus                      # 공백으로만 잇습니다
    nsmc_ratio = comp[str(n)] / sum(comp.values())
    assert 0.07 < nsmc_ratio < 0.13                # 확률 표본이라 근사
    assert 0.8 < sum(comp.values()) / 20_000 < 1.2
    # 같은 seed면 같은 결과
    assert sample_sources([a, b], n, 20_000, 0.10, 1)[0] == corpus


def test_sample_sources_rejects_bad_input(tmp_path):
    a = _write(tmp_path / "a.txt", ["문장"])
    with pytest.raises(SystemExit):
        sample_sources([tmp_path / "missing.txt"], None, 1000, 0.1, 0)
    with pytest.raises(SystemExit):
        sample_sources([a], None, 0, 0.1, 0)
    with pytest.raises(SystemExit):
        sample_sources([a], None, 1000, 1.5, 0)


def test_sample_sources_rejects_zero_byte(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        sample_sources([empty], None, 1000, 0.1, 0)


def test_main_rejects_nonpositive_chars(monkeypatch, tmp_path):
    from train_vocab import main

    monkeypatch.setattr(sys, "argv", ["train_vocab.py", "--chars", "0", "--out", str(tmp_path / "v.json")])
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("fast", [[], ["--fast"]])
def test_main_sources_writes_sample_json_atomically(monkeypatch, tmp_path, fast):
    import json
    from train_vocab import main

    a = _write(tmp_path / "a.txt", ["안녕하세요 테스트 문장입니다 " * 5])
    out = tmp_path / "vocab.json"
    monkeypatch.setattr(sys, "argv", [
        "train_vocab.py", "--vocab-size", "270", "--chars", "100",
        "--sources", str(a), "--out", str(out), "--seed", "7", *fast,
    ])
    main()
    assert out.is_file()
    assert not (tmp_path / "vocab.json.tmp").exists()
    sample = json.loads((tmp_path / "vocab.json.sample.json").read_text(encoding="utf-8"))
    assert sample["seed"] == 7
    assert sample["total"] > 0
    assert str(a) in sample["sources"]
