# -*- coding: utf-8 -*-
"""tools/collect_plus32_report.py 파서 테스트."""
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "tools"))
from collect_plus32_report import parse_eval, read_train_log

EVAL_OUT = """config=plus | params=12,993,792 | ctx=128 | vocab=3000 | stride=64 | batch_size=32 | device=cuda
  nsmc : tokens=75,886 | chars=118,029 | mean_loss=4.797371 | BPC=4.449905
  wiki : tokens=753,209 | chars=1,116,298 | mean_loss=4.073221 | BPC=3.965043
  total: tokens=829,095 | chars=1,234,327 | mean_loss=4.139502 | BPC=4.011407
"""


def test_parse_eval():
    assert parse_eval(EVAL_OUT) == {"nsmc": 4.449905, "wiki": 3.965043, "total": 4.011407}
    with pytest.raises(ValueError):
        parse_eval("config=plus\n  total: BPC=4.0\n")


def test_read_train_log(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        "step,tokens,lr,train_loss,dev_mean\n"
        "0,0,0,,8.86\n"
        "20,655360,0.0005,8.78,8.73\n"
        "# stop reason=max_steps step=20 best_dev=8.7300\n",
        encoding="utf-8",
    )
    rows, notes = read_train_log(log)
    assert [r["step"] for r in rows] == ["0", "20"]
    assert notes == ["# stop reason=max_steps step=20 best_dev=8.7300"]
    log.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        read_train_log(log)
