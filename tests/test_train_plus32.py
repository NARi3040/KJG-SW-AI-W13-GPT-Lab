# -*- coding: utf-8 -*-
"""tools/train_plus32.py 테스트.  실행: pytest tests/test_train_plus32.py -v

  1. lr schedule: warmup, peak, cosine 끝은 peak의 10%
  2. window와 epoch 순열은 (seed, epoch)에 대해 결정적
  3. 조기 종료는 total_steps의 50% 이후에만
  4. CPU에서 중간에 끊고 --resume한 결과가 끊지 않은 학습과 같다
"""
import sys

import numpy as np
import pytest
import torch
from conftest import GPT_CONFIG_TINY, ROOT

sys.path.insert(0, str(ROOT / "tools"))

import train_plus32 as tp

CFG = {**GPT_CONFIG_TINY, "context_length": 8, "drop_rate": 0.1}


def test_lr_schedule():
    assert tp.lr_at(0, 1000, 100) == 0.0
    assert tp.lr_at(50, 1000, 100) == pytest.approx(3e-4)
    assert tp.lr_at(100, 1000, 100) == pytest.approx(6e-4)
    assert tp.lr_at(550, 1000, 100) == pytest.approx(3.3e-4)
    assert tp.lr_at(1000, 1000, 100) == pytest.approx(6e-5)


def test_windows_and_order_are_deterministic():
    a = tp.epoch_order(100, 42, 1)
    assert np.array_equal(a, tp.epoch_order(100, 42, 1))
    assert not np.array_equal(a, tp.epoch_order(100, 42, 0))
    assert sorted(a) == list(range(100))
    x, y = tp.get_batch(np.arange(20, dtype=np.uint16), np.array([2, 0]), 4)
    assert x.dtype == torch.int64
    assert x.tolist() == [[8, 9, 10, 11], [0, 1, 2, 3]]
    assert y.tolist() == [[9, 10, 11, 12], [1, 2, 3, 4]]


def write_bins(path, train_tokens):
    rng = np.random.default_rng(0)
    for name, n in [("train", train_tokens)] + [(s, 33) for s in tp.DEV_SEGMENTS + tp.VAL_SEGMENTS]:
        rng.integers(0, 64, n).astype(np.uint16).tofile(path / f"{name}.bin")


def test_early_stop_waits_for_half_of_total_steps(tmp_path, monkeypatch):
    write_bins(tmp_path, 97)
    monkeypatch.setattr(tp, "segment_loss", lambda *a: (4.0, 32))  # dev loss가 전혀 줄지 않음
    tp.main(["--data-dir", str(tmp_path), "--ckpt", str(tmp_path / "ckpt.pth"),
             "--state", str(tmp_path / "last.pth"), "--log", str(tmp_path / "log"),
             "--micro-batch", "2", "--accum", "2", "--precision", "fp32", "--max-epochs", "8",
             "--eval-every", "1"], cfg=CFG, device=torch.device("cpu"))
    # total 24 step. patience 8은 step 8에 차지만 50%인 step 12까지는 계속합니다.
    last = (tmp_path / "log").read_text(encoding="utf-8").splitlines()[-1]
    assert last.startswith("# stop reason=early_stop step=12 ")


def test_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    # window 12개, step당 4개 -> epoch당 3 step. 8 step이면 epoch 경계를 두 번 넘습니다.
    write_bins(tmp_path, 97)

    def run(tag, *extra):
        tp.main(["--data-dir", str(tmp_path), "--ckpt", str(tmp_path / f"{tag}_ckpt.pth"),
                 "--state", str(tmp_path / f"{tag}_last.pth"), "--log", str(tmp_path / f"{tag}.log"),
                 "--micro-batch", "2", "--accum", "2", "--precision", "fp32", "--max-epochs", "3",
                 "--max-steps", "8", "--warmup-steps", "2", "--eval-every", "2", *extra],
                cfg=CFG, device=torch.device("cpu"))

    run("full")

    real_batch = tp.get_batch
    train_calls = []

    def killed_in_step_6(ids, windows, ctx):
        if len(ids) == 97:
            train_calls.append(1)
            if len(train_calls) > 10:  # step 5까지 (step당 2번) 지난 뒤 중단
                raise KeyboardInterrupt
        return real_batch(ids, windows, ctx)

    monkeypatch.setattr(tp, "get_batch", killed_in_step_6)
    with pytest.raises(KeyboardInterrupt):
        run("cut")
    monkeypatch.setattr(tp, "get_batch", real_batch)
    with pytest.raises(SystemExit):
        run("cut")  # --resume 없이 기존 state를 덮어쓰지 않는다
    run("cut", "--resume")

    def rows(tag):
        lines = (tmp_path / f"{tag}.log").read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("step,") and sum(l.startswith("step,") for l in lines) == 1
        assert lines[-1].startswith("# stop reason=max_steps step=8")
        return [l.split(",") for l in lines[1:-1]]

    cut = rows("cut")
    assert [int(r[0]) for r in cut] == [0, 2, 4, 6, 8]
    for r in cut:
        assert float(r[2]) == pytest.approx(tp.lr_at(int(r[0]), 8, 2), rel=1e-5)
    # train/dev/val loss까지 (tok_per_s, elapsed_s 제외) 끊지 않은 실행과 같아야 한다.
    assert [r[:-2] for r in cut] == [r[:-2] for r in rows("full")]

    full, resumed = (torch.load(tmp_path / f"{t}_last.pth", weights_only=False)
                     for t in ("full", "cut"))
    assert (resumed["step"], resumed["epoch"], resumed["position"]) == (8, 2, 8)
    for key, value in full["model_state_dict"].items():
        assert torch.allclose(value, resumed["model_state_dict"][key]), key

    from model import GPTModel
    from train import load_checkpoint
    load_checkpoint(GPTModel(CFG), None, tmp_path / "cut_ckpt.pth", torch.device("cpu"))
