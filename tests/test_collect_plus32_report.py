# -*- coding: utf-8 -*-
"""tools/collect_plus32_report.py 파서 테스트."""
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "tools"))
from collect_plus32_report import parse_eval, read_train_log, train_hours

EVAL_OUT = """config=plus | params=12,993,792 | ctx=128 | vocab=3000 | stride=64 | batch_size=32 | device=cuda
  nsmc : tokens=75,886 | chars=118,029 | mean_loss=4.797371 | BPC=4.449905
  wiki : tokens=753,209 | chars=1,116,298 | mean_loss=4.073221 | BPC=3.965043
  total: tokens=829,095 | chars=1,234,327 | mean_loss=4.139502 | BPC=4.011407
"""
HEADER = "step,tokens,lr,train_loss,dev_mean,val_nsmc,val_wiki,tok_per_s,elapsed_s\n"


def _log(tmp_path, body):
    path = tmp_path / "train.log"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def test_parse_eval():
    assert parse_eval(EVAL_OUT, "plus") == {"nsmc": 4.449905, "wiki": 3.965043, "total": 4.011407}
    with pytest.raises(ValueError):
        parse_eval(EVAL_OUT, "plus32")          # 13M 출력을 plus32 파일에 저장한 경우
    with pytest.raises(ValueError):
        parse_eval("config=plus | x\n  total: BPC=4.0\n", "plus")
    with pytest.raises(ValueError):
        parse_eval("", "plus")


def test_read_train_log_resume_and_hours(tmp_path):
    # step 40에서 끊긴 뒤 state(step 20)에서 resume: step 40이 다시 기록됩니다
    log = _log(tmp_path, "0,0,0,,8.86,8.86,8.86,,2\n"
                         "20,655360,5e-4,8.78,8.73,8.73,8.73,69814,14\n"
                         "40,1310720,2e-4,8.72,8.71,8.71,8.71,71347,25\n"
                         "40,1310720,2e-4,8.72,8.70,8.71,8.71,60000,10\n"
                         "60,1966080,6e-5,8.70,8.69,8.70,8.70,63235,22\n"
                         "# stop reason=max_steps step=60 best_dev=8.6900\n")
    rows, notes = read_train_log(log)
    assert [r["step"] for r in rows] == ["0", "20", "40", "60"]
    assert rows[2]["dev_mean"] == "8.70"
    assert notes == ["# stop reason=max_steps step=60 best_dev=8.6900"]
    assert train_hours(rows) == pytest.approx((14 + 22) / 3600)


def test_read_train_log_keeps_last_run_and_skips_cut_line(tmp_path):
    log = _log(tmp_path, "0,0,0,,8.86,8.86,8.86,,2\n"
                         "20,655360,5e-4,8.78,8.73,8.73,8.73,69814,14\n"
                         "# stop reason=max_steps step=20 best_dev=8.7300\n"
                         "0,0,0,,8.87,8.87,8.87,,3\n"
                         "20,655360,5e-4,8.7")
    rows, notes = read_train_log(log)
    assert [r["dev_mean"] for r in rows] == ["8.87"]
    assert notes == []


def test_read_train_log_header_only_and_bad(tmp_path):
    assert read_train_log(_log(tmp_path, "")) == ([], [])
    bad = tmp_path / "bad.log"
    bad.write_text("step,tokens\n0,0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_train_log(bad)
    bad.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        read_train_log(bad)


def test_read_train_log_rejects_non_numeric(tmp_path):
    with pytest.raises(ValueError):
        read_train_log(_log(tmp_path, "0,0,0,,nan,8.86,8.86,,2\n"))
    with pytest.raises(ValueError):
        read_train_log(_log(tmp_path, "0,0,0,,-,8.86,8.86,,2\n20,1,1,1,1,1,1,1,1\n"))


def test_write_summary_from_log(tmp_path, monkeypatch):
    import collect_plus32_report as c

    monkeypatch.setattr(c, "OUT", tmp_path)
    rows, notes = read_train_log(_log(tmp_path, "0,0,0,,8.86,8.86,8.86,,2\n"
                                                "20,655360,5e-4,8.78,8.73,8.73,8.73,69814,7200\n"
                                                "# stop reason=early_stop step=20 best_dev=8.7300\n"))
    meas = {"params": {"plus_13m": 1, "plus32": 2, "plus32_config": "x"}}
    c.write_summary(None, rows, notes, {"plus32": {"nsmc": 1.0, "wiki": 2.0, "total": 1.5}}, meas)
    text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "best dev loss 8.73 (step 20)" in text
    assert "학습 시간: 2.00 h" in text
    assert "- stop reason=early_stop step=20 best_dev=8.7300" in text
    assert "| plus32 | 1.0000 | 2.0000 | 1.5000 |" in text


def test_write_summary_epoch_table_and_paths(tmp_path, monkeypatch):
    import collect_plus32_report as c

    monkeypatch.setattr(c, "OUT", tmp_path)
    assert c.epoch_paths("plus15", 1) == (tmp_path / "eval_bpc_plus15.txt", ROOT / "data/plus15_train.log")
    assert c.epoch_paths("plus32", 3) == (tmp_path / "eval_bpc_plus32_ep3.txt", ROOT / "data/plus32ep3_train.log")
    meas = {"params": {"plus_13m": 1, "plus32": 2, "plus32_config": "x"}}
    epochs = {"plus32": {2: {"nsmc": 3.0, "wiki": 2.0, "total": 2.5}, 1: {"nsmc": 4.0, "wiki": 3.0, "total": 3.5}}}
    c.write_summary(None, [], [], {}, meas, epochs)
    text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    # epoch 순서대로 씁니다
    assert "| plus32 | 1 | 4.0000 | 3.0000 | 3.5000 |\n| plus32 | 2 | 3.0000 | 2.0000 | 2.5000 |" in text
