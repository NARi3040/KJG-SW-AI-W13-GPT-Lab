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

    # 다른 크기의 config로 resume하면 PyTorch 오류 대신 --config 안내로 멈춥니다
    other = GPTModel({**CFG, "emb_dim": CFG["emb_dim"] * 2})
    with pytest.raises(SystemExit, match="--config"):
        tp.load_state(tmp_path / "cut_last.pth", resumed["data_key"], other,
                      torch.optim.AdamW(other.parameters()), torch.device("cpu"))


def test_config_option_selects_plus15(tmp_path, monkeypatch):
    from eval_bpc import load_config
    from model import GPTModel

    a = tp.parse_args([])
    assert (a.config, a.ckpt, a.state, a.log) == ("plus32", tp.Path("data/plus32_ckpt.pth"),
                                                  tp.Path("data/plus32_last.pth"), tp.Path("data/plus32_train.log"))
    b = tp.parse_args(["--config", "plus15"])
    assert (b.ckpt, b.state, b.log) == (tp.Path("data/plus15_ckpt.pth"), tp.Path("data/plus15_last.pth"),
                                        tp.Path("data/plus15_train.log"))
    assert tp.parse_args(["--config", "plus15", "--ckpt", "x.pth"]).ckpt == tp.Path("x.pth")
    with pytest.raises(SystemExit):
        tp.parse_args(["--config", "plus"])

    cfg = tp.CONFIGS["plus15"]
    assert load_config("plus15") is cfg
    assert (cfg["vocab_size"], cfg["context_length"]) == (6000, 256)   # plus32 bin을 그대로 씁니다
    assert sum(p.numel() for p in GPTModel(cfg).parameters()) == 15_346_944

    # main()이 --config로 고른 cfg를 build_model에 넘기는지 확인합니다
    seen = []

    def stop(cfg, *a):
        seen.append(cfg)
        raise RuntimeError("stop")

    monkeypatch.setattr(tp, "load_bin", lambda *a: np.zeros(1000, dtype=np.uint16))
    monkeypatch.setattr(tp, "build_model", stop)
    with pytest.raises(RuntimeError, match="stop"):
        tp.main(["--config", "plus15", "--ckpt", str(tmp_path / "c"), "--state", str(tmp_path / "s"),
                 "--log", str(tmp_path / "l"), "--micro-batch", "1", "--accum", "1"],
                device=torch.device("cpu"))
    assert seen == [cfg]


def test_continue_from_finished_run_adds_epochs(tmp_path, monkeypatch):
    # window 12개, step당 4개 -> epoch당 3 step. 1 epoch를 끝낸 뒤 원본은 그대로 두고 epoch 3까지 잇습니다.
    write_bins(tmp_path, 97)

    def run(tag, *extra):
        tp.main(["--data-dir", str(tmp_path), "--ckpt", str(tmp_path / f"{tag}_ckpt.pth"),
                 "--state", str(tmp_path / f"{tag}_last.pth"), "--log", str(tmp_path / f"{tag}.log"),
                 "--micro-batch", "2", "--accum", "2", "--precision", "fp32", "--eval-every", "1", *extra],
                cfg=CFG, device=torch.device("cpu"))

    run("ep1", "--max-epochs", "1", "--warmup-steps", "1")
    src = tmp_path / "ep1_last.pth"
    before = src.read_bytes(), (tmp_path / "ep1_ckpt.pth").read_bytes()

    with pytest.raises(SystemExit):   # 이미 끝난 step보다 목표가 크지 않으면 멈춥니다
        run("bad", "--continue-from", str(src), "--max-epochs", "1")
    with pytest.raises(SystemExit):   # 원본 state에 덮어쓰지 않습니다
        tp.main(["--data-dir", str(tmp_path), "--continue-from", str(src), "--state", str(src),
                 "--ckpt", str(tmp_path / "x.pth"), "--log", str(tmp_path / "x.log")], cfg=CFG,
                device=torch.device("cpu"))
    with pytest.raises(SystemExit):
        tp.parse_args(["--resume", "--continue-from", str(src)])
    with pytest.raises(SystemExit):
        tp.parse_args(["--peak-lr", "nan"])

    run("ep3", "--continue-from", str(src), "--max-epochs", "3", "--warmup-steps", "1", "--peak-lr", "3e-4")
    assert (src.read_bytes(), (tmp_path / "ep1_ckpt.pth").read_bytes()) == before

    lines = (tmp_path / "ep3.log").read_text(encoding="utf-8").splitlines()
    assert lines[-1].startswith("# stop reason=epoch_cap step=9 ")
    rows = [l.split(",") for l in lines[1:-1]]
    assert [int(r[0]) for r in rows] == list(range(3, 10))
    # step 3에서 lr 0으로 다시 시작해 step 4에 peak 3e-4, step 9에 3e-5(peak의 10%)
    assert [float(r[2]) for r in rows][:2] == [0.0, pytest.approx(3e-4)]
    assert float(rows[-1][2]) == pytest.approx(3e-5)
    # 이어 붙인 첫 평가는 epoch 1이 끝난 가중치 그대로입니다
    ep1_last = (tmp_path / "ep1.log").read_text(encoding="utf-8").splitlines()[-2].split(",")
    assert rows[0][4:10] == ep1_last[4:10]

    state = torch.load(tmp_path / "ep3_last.pth", weights_only=False)
    assert (state["step"], state["epoch"], state["start"], state["peak"]) == (9, 2, 3, 3e-4)

    # 이어 붙인 학습이 step 7에서 끊기면 --resume(--continue-from 없이)으로 같은 결과를 냅니다
    real_batch, calls = tp.get_batch, []

    def killed_in_step_7(ids, windows, ctx):
        if len(ids) == 97:
            calls.append(1)
            if len(calls) > 6:
                raise KeyboardInterrupt
        return real_batch(ids, windows, ctx)

    monkeypatch.setattr(tp, "get_batch", killed_in_step_7)
    with pytest.raises(KeyboardInterrupt):
        run("cut", "--continue-from", str(src), "--max-epochs", "3", "--warmup-steps", "1", "--peak-lr", "3e-4")
    monkeypatch.setattr(tp, "get_batch", real_batch)
    with pytest.raises(SystemExit):   # 기록이 있는 --log에는 다시 이어 붙이지 않습니다
        run("cut", "--continue-from", str(src), "--max-epochs", "3", "--state", str(tmp_path / "s2"),
            "--ckpt", str(tmp_path / "c2"))
    run("cut", "--resume")
    cut = (tmp_path / "cut.log").read_text(encoding="utf-8").splitlines()
    assert [l.split(",")[:-2] for l in cut[1:-1]] == [r[:-2] for r in rows]
    assert cut[-1] == lines[-1]

    # 덜 끝난 state, checkpoint 파일은 이어 붙이지 않습니다
    half = torch.load(src, weights_only=False)
    torch.save({**half, "step": 2}, tmp_path / "half_last.pth")
    # patience는 찼지만 50% 전에 끊긴 state도 덜 끝난 것입니다
    torch.save({**half, "step": 1, "patience": tp.PATIENCE + 1}, tmp_path / "early_last.pth")
    for bad in ("half_last.pth", "early_last.pth", "ep1_ckpt.pth"):
        with pytest.raises(SystemExit):
            run(f"no_{bad}", "--continue-from", str(tmp_path / bad), "--max-epochs", "3")

    # 예전 state(start·peak·early_stop 없음)는 기본값으로 읽습니다
    old = {k: v for k, v in torch.load(src, weights_only=False).items()
           if k not in ("start", "peak", "early_stop")}
    torch.save(old, tmp_path / "old_last.pth")
    m, opt = tp.build_model(CFG, torch.device("cpu"), tp.parse_args(["--precision", "fp32"]))
    got = tp.load_state(tmp_path / "old_last.pth", old["data_key"], m, opt, torch.device("cpu"))
    assert (got["start"], got["peak"], got["early_stop"]) == (0, tp.PEAK_LR, True)

    # --fused-adamw는 저장된 optimizer 설정에 덮이지 않습니다 (양방향)
    for flags, want in ((["--fused-adamw"], True), ([], None)):
        m, opt = tp.build_model(CFG, torch.device("cpu"), tp.parse_args(["--precision", "fp32", *flags]))
        tp.load_state(tmp_path / "ep3_last.pth", old["data_key"], m, opt, torch.device("cpu"))
        assert all(g["fused"] is want for g in opt.param_groups)


def test_continue_early_stop_waits_for_half_of_added_steps(tmp_path, monkeypatch):
    write_bins(tmp_path, 97)
    monkeypatch.setattr(tp, "segment_loss", lambda *a: (4.0, 32))

    def run(tag, *extra):
        tp.main(["--data-dir", str(tmp_path), "--ckpt", str(tmp_path / f"{tag}_ckpt.pth"),
                 "--state", str(tmp_path / f"{tag}_last.pth"), "--log", str(tmp_path / f"{tag}.log"),
                 "--micro-batch", "2", "--accum", "2", "--precision", "fp32", "--eval-every", "1", *extra],
                cfg=CFG, device=torch.device("cpu"))

    run("a", "--max-epochs", "1", "--warmup-steps", "1")
    run("b", "--continue-from", str(tmp_path / "a_last.pth"), "--max-epochs", "9")
    # step 3에서 27까지 24 step을 더합니다. patience 8은 step 11에 차지만 더한 구간의 50%인 step 15까지 갑니다.
    last = (tmp_path / "b.log").read_text(encoding="utf-8").splitlines()[-1]
    assert last.startswith("# stop reason=early_stop step=15 ")


def test_no_early_stop_runs_to_cap_and_rescues_stopped_run(tmp_path, monkeypatch):
    write_bins(tmp_path, 97)
    monkeypatch.setattr(tp, "segment_loss", lambda *a: (4.0, 32))

    def run(tag, *extra):
        tp.main(["--data-dir", str(tmp_path), "--ckpt", str(tmp_path / f"{tag}_ckpt.pth"),
                 "--state", str(tmp_path / f"{tag}_last.pth"), "--log", str(tmp_path / f"{tag}.log"),
                 "--micro-batch", "2", "--accum", "2", "--precision", "fp32", "--eval-every", "1", *extra],
                cfg=CFG, device=torch.device("cpu"))

    def last_line(tag):
        return (tmp_path / f"{tag}.log").read_text(encoding="utf-8").splitlines()[-1]

    run("a", "--max-epochs", "1", "--warmup-steps", "1")
    # 같은 조건에서 early stop이 켜져 있으면 step 15에 멈춥니다(위 테스트). 끄면 목표 step 27까지 갑니다.
    run("b", "--continue-from", str(tmp_path / "a_last.pth"), "--max-epochs", "9", "--no-early-stop")
    assert last_line("b").startswith("# stop reason=epoch_cap step=27 ")
    # 끈 설정은 state에 남아, 옵션 없이 다음 구간을 이을 때도 그대로입니다
    assert torch.load(tmp_path / "b_last.pth", weights_only=False)["early_stop"] is False
    # 옵션 없이 b에서 이어 붙여도 꺼진 채라 목표 step 54까지 갑니다(켜져 있으면 step 41에 멈춤)
    run("b2", "--continue-from", str(tmp_path / "b_last.pth"), "--max-epochs", "18")
    assert last_line("b2").startswith("# stop reason=epoch_cap step=54 ")

    # early stop으로 멈춘 학습(step 15)을 --resume --no-early-stop으로 살려 끝까지 갑니다
    run("c", "--continue-from", str(tmp_path / "a_last.pth"), "--max-epochs", "9")
    assert last_line("c").startswith("# stop reason=early_stop step=15 ")
    run("c", "--resume", "--no-early-stop")
    assert last_line("c").startswith("# stop reason=epoch_cap step=27 ")
    rescued = torch.load(tmp_path / "c_last.pth", weights_only=False)
    assert (rescued["step"], rescued["early_stop"]) == (27, False)


def test_early_stop_between_evals_saves_stop_step(tmp_path, monkeypatch):
    write_bins(tmp_path, 97)
    monkeypatch.setattr(tp, "segment_loss", lambda *a: (4.0, 32))
    common = ["--data-dir", str(tmp_path), "--micro-batch", "2", "--accum", "2", "--precision", "fp32"]
    tp.main(common + ["--max-epochs", "1", "--warmup-steps", "1", "--ckpt", str(tmp_path / "a_ckpt.pth"),
                      "--state", str(tmp_path / "a_last.pth"), "--log", str(tmp_path / "a.log")],
            cfg=CFG, device=torch.device("cpu"))
    # step 3에서 90까지. eval은 5 step마다라 patience 8은 step 40에 차고, 구간 50%는 step 47(eval 아님)입니다.
    tp.main(common + ["--continue-from", str(tmp_path / "a_last.pth"), "--max-epochs", "30",
                      "--eval-every", "5", "--ckpt", str(tmp_path / "b_ckpt.pth"),
                      "--state", str(tmp_path / "b_last.pth"), "--log", str(tmp_path / "b.log")],
            cfg=CFG, device=torch.device("cpu"))
    lines = (tmp_path / "b.log").read_text(encoding="utf-8").splitlines()
    assert lines[-1].startswith("# stop reason=early_stop step=47 ")
    assert lines[-2].startswith("47,")   # 멈춘 step에서도 eval하고 state를 저장합니다
    state = torch.load(tmp_path / "b_last.pth", weights_only=False)
    assert state["step"] == 47 and tp.is_finished(state)
    # 그래서 다음 구간을 바로 이을 수 있습니다(예전에는 state가 step 45라 '끝나지 않음'으로 거부됨)
    tp.main(common + ["--continue-from", str(tmp_path / "b_last.pth"), "--max-epochs", "31",
                      "--ckpt", str(tmp_path / "c_ckpt.pth"), "--state", str(tmp_path / "c_last.pth"),
                      "--log", str(tmp_path / "c.log")],
            cfg=CFG, device=torch.device("cpu"))
    assert (tmp_path / "c.log").read_text(encoding="utf-8").splitlines()[-1].startswith("# stop reason=")


def test_fast_attention_matches_course_attention():
    from attention import MultiHeadAttention
    torch.manual_seed(0)
    m = MultiHeadAttention(16, 16, 8, 0.0, 4)
    x = torch.randn(3, 8, 16)
    want = m(x)
    got = tp.fused_attention_forward(m, x)
    assert torch.allclose(got, want, atol=1e-5)
    assert torch.allclose(tp.fused_attention_forward(m, x, causal_mask=False), m(x, causal_mask=False), atol=1e-5)

    # main 경로: 같은 seed면 --fast-attention 모델도 같은 초기 가중치와 같은 출력(dropout 끔)을 냅니다
    args = tp.parse_args(["--precision", "fp32"])
    fast = tp.parse_args(["--precision", "fp32", "--fast-attention"])
    cfg = {**CFG, "drop_rate": 0.0}
    a, _ = tp.build_model(cfg, torch.device("cpu"), args)
    b, _ = tp.build_model(cfg, torch.device("cpu"), fast)
    ids = torch.randint(0, cfg["vocab_size"], (2, 8))
    assert all(blk.att.forward.func is tp.fused_attention_forward for blk in b.trf_blocks)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert torch.allclose(a(ids), b(ids), atol=1e-5)
    # --compile도 state_dict key를 바꾸지 않아 교재 GPTModel에 그대로 load됩니다
    c, _ = tp.build_model(cfg, torch.device("cpu"), tp.parse_args(["--precision", "fp32", "--compile"]))
    assert c.state_dict().keys() == a.state_dict().keys()
