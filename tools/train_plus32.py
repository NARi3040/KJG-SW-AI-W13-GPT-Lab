# -*- coding: utf-8 -*-
"""plus32(31.5M) 모델을 처음부터 사전 학습합니다.

사용:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/train_plus32.py
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/train_plus32.py --resume
    python tools/train_plus32.py --config plus15   # 15.3M 비교 실험, 출력은 data/plus15_*

입력(--data-dir, uint16 token ID): train.bin, dev_{wiki,namu,nsmc}.bin, val_{nsmc,wiki}.bin
best checkpoint는 dev loss로만 고르고, val loss는 기록만 합니다.
"""
import argparse
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from configs import PLUS15_CONFIG, PLUS32_CONFIG
from model import GPTModel
from train import calc_loss_batch
from utils import get_device, set_seed

PEAK_LR = 6e-4
PATIENCE, MIN_DELTA = 8, 0.002
DEV_SEGMENTS = ("dev_wiki", "dev_namu", "dev_nsmc")
VAL_SEGMENTS = ("val_nsmc", "val_wiki")
# RTX 5070 측정값(micro-batch 32). 시작할 때의 ETA 추정에만 씁니다. tf32는 fp32 값을 빌립니다.
TOKENS_PER_SEC = {"bf16": 70_000, "fp32": 49_000, "tf32": 49_000}
COLUMNS = ("step", "tokens", "lr", "train_loss", *DEV_SEGMENTS, "dev_mean",
           *VAL_SEGMENTS, "tok_per_s", "elapsed_s")
CONFIGS = {"plus32": PLUS32_CONFIG, "plus15": PLUS15_CONFIG}
RUN_KEYS = ("step", "epoch", "position", "total_steps", "warmup", "limit", "data_key",
            "best", "stop_ref", "patience")


def lr_at(step, total_steps, warmup, peak=PEAK_LR):
    """step번째 update(1부터)의 lr. 선형 warmup 뒤 cosine으로 peak의 10%까지 내립니다."""
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total_steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def epoch_order(n_windows, seed, epoch):
    return np.random.default_rng(seed + epoch).permutation(n_windows)


def get_batch(ids, windows, ctx):
    """window w는 ids[w*ctx : w*ctx+ctx+1]. 입력과 한 칸 뒤 정답을 int64로 돌려줍니다."""
    chunk = torch.from_numpy(ids[windows[:, None] * ctx + np.arange(ctx + 1)].astype(np.int64))
    return chunk[:, :-1], chunk[:, 1:]


def load_bin(path, ctx, vocab_size):
    if not path.is_file():
        raise SystemExit(f"파일이 없습니다: {path}\n  tools/fast_bpe.py encode를 먼저 실행하세요.")
    size = path.stat().st_size
    if size % 2 or size // 2 < ctx + 1:
        raise SystemExit(f"{path}: uint16 token이 {ctx + 1}개 이상이어야 합니다 ({size} bytes).")
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    if int(ids.max()) >= vocab_size:
        raise SystemExit(f"{path}: token ID {int(ids.max())}가 vocab_size {vocab_size} 이상입니다.")
    return ids


def save_atomic(obj, path):
    torch.save(obj, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


@torch.no_grad()
def segment_loss(model, ids, ctx, batch, device, autocast):
    """segment의 모든 꽉 찬 window에 대한 평균 loss와 채점한 token 수."""
    n = (len(ids) - 1) // ctx
    total = 0.0
    for i in range(0, n, batch):
        x, y = get_batch(ids, np.arange(i, min(i + batch, n)), ctx)
        with autocast():
            total += calc_loss_batch(x, y, model, device).item() * y.numel()
    return total / (n * ctx), n * ctx


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", choices=CONFIGS, default="plus32")
    ap.add_argument("--data-dir", type=Path, default=Path("data/plus32"))
    # 출력 기본값은 config 이름을 따릅니다(data/<config>_ckpt.pth ...). 다른 실험 파일을 덮어쓰지 않게 합니다.
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--state", type=Path, default=None)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--precision", choices=TOKENS_PER_SEC, default="bf16")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=1)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    for name, suffix in (("ckpt", "ckpt.pth"), ("state", "last.pth"), ("log", "train.log")):
        if getattr(args, name) is None:
            setattr(args, name, Path(f"data/{args.config}_{suffix}"))
    for name in ("micro_batch", "accum", "max_steps", "max_epochs", "eval_every"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            ap.error(f"--{name.replace('_', '-')}는 1 이상이어야 합니다: {value}")
    if args.seed < 0:
        ap.error(f"--seed는 0 이상이어야 합니다: {args.seed}")
    return args


def check_outputs(args):
    if args.resume and not args.state.is_file():
        raise SystemExit(f"--resume할 state가 없습니다: {args.state}")
    if not args.resume and (args.state.exists() or args.ckpt.exists()):
        raise SystemExit(f"{args.state} 또는 {args.ckpt}가 이미 있습니다. 덮어쓰지 않습니다.\n"
                         "  이어서 학습하려면 --resume, 새로 시작하려면 파일을 옮기거나 지우세요.")


def build_model(cfg, device, args):
    set_seed(args.seed)
    for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
        backend.allow_tf32 = args.precision == "tf32"
    model = GPTModel(cfg).to(device)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=PEAK_LR, betas=(0.9, 0.95))
    return model, optimizer


def new_run(args, steps_per_epoch, data_key):
    """처음 시작할 때의 진행 상태. 이 dict의 key가 그대로 state 파일에 저장됩니다."""
    total_steps, limit = args.max_epochs * steps_per_epoch, "epoch_cap"
    if args.max_steps is not None and args.max_steps < total_steps:
        total_steps, limit = args.max_steps, "max_steps"
    warmup = args.warmup_steps
    if warmup is None:
        warmup = min(2000, total_steps // 10)
    if not 0 <= warmup < total_steps:
        raise SystemExit(f"warmup {warmup}은 0 이상 total_steps {total_steps} 미만이어야 합니다.")
    return {"step": 0, "epoch": 0, "position": 0, "total_steps": total_steps, "warmup": warmup,
            "limit": limit, "data_key": data_key, "best": math.inf, "stop_ref": math.inf,
            "patience": 0}


def save_state(path, run, weights, device):
    save_atomic({**weights, **run,
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                 "numpy_rng": np.random.get_state()}, path)


def load_state(path, data_key, model, optimizer, device):
    """model, optimizer, RNG를 복원하고 진행 상태 dict를 돌려줍니다."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if tuple(state["data_key"]) != data_key:
        raise SystemExit(f"state의 (window 수, step당 window, seed) {tuple(state['data_key'])}가 "
                         f"지금 {data_key}와 다릅니다.")
    try:
        model.load_state_dict(state["model_state_dict"])
    except RuntimeError as e:
        raise SystemExit(f"{path}의 모델 크기가 지금 config와 다릅니다. --config를 확인하세요.\n  {e}") from e
    optimizer.load_state_dict(state["optimizer_state_dict"])
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    return {key: state[key] for key in RUN_KEYS}


def run_eval(args, run, model, optimizer, segments, device, autocast,
             train_losses, train_seconds, started):
    """segment loss를 재고, best checkpoint와 state를 저장한 뒤 로그 한 줄을 남깁니다."""
    ctx = model.pos_emb.num_embeddings
    step = run["step"]
    model.eval()
    results = {name: segment_loss(model, ids, ctx, args.micro_batch, device, autocast)
               for name, ids in segments.items()}
    model.train()
    dev_mean = (sum(results[n][0] * results[n][1] for n in DEV_SEGMENTS)
                / sum(results[n][1] for n in DEV_SEGMENTS))
    if not math.isfinite(dev_mean):
        raise SystemExit(f"step {step}: dev loss가 {dev_mean}입니다. state를 덮어쓰지 않고 중단합니다.")
    improved = dev_mean < run["best"]
    run["best"] = min(run["best"], dev_mean)
    if dev_mean < run["stop_ref"] - MIN_DELTA:
        run["stop_ref"], run["patience"] = dev_mean, 0
    else:
        run["patience"] += 1
    weights = {"model_state_dict": model.state_dict(),
               "optimizer_state_dict": optimizer.state_dict()}
    if improved:
        save_atomic(weights, args.ckpt)
    save_state(args.state, run, weights, device)

    step_tokens = args.micro_batch * args.accum * ctx
    train_loss = f"{np.mean(train_losses):.4f}" if train_losses else ""
    speed = f"{len(train_losses) * step_tokens / train_seconds:.0f}" if train_losses else ""
    row = [step, step * step_tokens,
           f"{lr_at(step, run['total_steps'], run['warmup']):.6g}", train_loss,
           *(f"{results[n][0]:.4f}" for n in DEV_SEGMENTS), f"{dev_mean:.4f}",
           *(f"{results[n][0]:.4f}" for n in VAL_SEGMENTS), speed,
           f"{time.time() - started:.0f}"]
    # state 저장 뒤에 기록합니다. 로그에 보이는 step은 resume할 수 있습니다.
    append_log(args.log, ",".join(map(str, row)))
    print(" ".join(f"{k}={v}" for k, v in zip(COLUMNS, row)) + (" *best" if improved else ""),
          flush=True)


def append_log(path, line):
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def train_loop(args, run, model, optimizer, train_ids, segments, device, autocast):
    """total_steps 또는 early stop까지 학습합니다."""
    ctx = model.pos_emb.num_embeddings
    n_windows, batch, seed = run["data_key"]
    params = list(model.parameters())
    order = epoch_order(n_windows, seed, run["epoch"])
    started = time.time()
    train_losses, train_seconds = [], 0.0

    model.train()
    if not args.resume:
        run_eval(args, run, model, optimizer, segments, device, autocast,
                 train_losses, train_seconds, started)
    while run["step"] < run["total_steps"] and not (
            run["patience"] >= PATIENCE and run["step"] >= run["total_steps"] / 2):
        tick = time.time()
        if run["position"] + batch > n_windows:
            run["epoch"], run["position"] = run["epoch"] + 1, 0
            order = epoch_order(n_windows, seed, run["epoch"])
        for group in optimizer.param_groups:
            group["lr"] = lr_at(run["step"] + 1, run["total_steps"], run["warmup"])
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.accum):
            windows = order[run["position"]:run["position"] + args.micro_batch]
            x, y = get_batch(train_ids, windows, ctx)
            run["position"] += args.micro_batch
            with autocast():
                loss = calc_loss_batch(x, y, model, device)
            (loss / args.accum).backward()
            step_loss += loss.detach() / args.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        run["step"] += 1
        train_losses.append(float(step_loss))
        train_seconds += time.time() - tick
        if run["step"] % args.eval_every == 0 or run["step"] == run["total_steps"]:
            run_eval(args, run, model, optimizer, segments, device, autocast,
                     train_losses, train_seconds, started)
            train_losses, train_seconds = [], 0.0


def main(argv=None, cfg=None, device=None):
    args = parse_args(argv)
    if cfg is None:
        cfg = CONFIGS[args.config]
    device = device or get_device()
    check_outputs(args)

    ctx = cfg["context_length"]
    train_ids = load_bin(args.data_dir / "train.bin", ctx, cfg["vocab_size"])
    segments = {name: load_bin(args.data_dir / f"{name}.bin", ctx, cfg["vocab_size"])
                for name in DEV_SEGMENTS + VAL_SEGMENTS}

    n_windows = (len(train_ids) - 1) // ctx
    batch = args.micro_batch * args.accum
    steps_per_epoch = n_windows // batch
    if steps_per_epoch == 0:
        raise SystemExit(f"train.bin의 window {n_windows}개가 step 하나({batch}개)보다 적습니다.")
    data_key = (n_windows, batch, args.seed)  # resume 때 같아야 순열 위치가 이어집니다.

    model, optimizer = build_model(cfg, device, args)
    autocast = partial(torch.autocast, device.type, dtype=torch.bfloat16,
                       enabled=args.precision == "bf16")
    if args.resume:
        run = load_state(args.state, data_key, model, optimizer, device)
    else:
        run = new_run(args, steps_per_epoch, data_key)

    for path in (args.ckpt, args.state, args.log):
        path.parent.mkdir(parents=True, exist_ok=True)
    if not args.log.exists() or args.log.stat().st_size == 0:
        args.log.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")

    remaining = (run["total_steps"] - run["step"]) * batch * ctx
    print(f"device {device} | {args.precision} | train {len(train_ids):,} tokens | "
          f"{steps_per_epoch:,} steps/epoch")
    print(f"계획: step {run['step']:,} -> {run['total_steps']:,} (warmup {run['warmup']:,}), "
          f"{remaining:,} tokens, "
          f"ETA 약 {remaining / TOKENS_PER_SEC[args.precision] / 3600:.2f} h (eval 제외)", flush=True)

    train_loop(args, run, model, optimizer, train_ids, segments, device, autocast)

    reason = "early_stop" if run["step"] < run["total_steps"] else run["limit"]
    line = f"# stop reason={reason} step={run['step']} best_dev={run['best']:.4f}"
    append_log(args.log, line)
    print(line)


if __name__ == "__main__":
    main()
