# -*- coding: utf-8 -*-
"""plus32(31.5M) 모델을 처음부터 사전 학습합니다.

사용:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/train_plus32.py
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tools/train_plus32.py --resume
    python tools/train_plus32.py --config plus15   # 15.3M 비교 실험, 출력은 data/plus15_*
    python tools/train_plus32.py --continue-from data/plus32_last.pth --max-epochs 2 --peak-lr 3e-4 \
        --ckpt data/plus32ep2_ckpt.pth --state data/plus32ep2_last.pth --log data/plus32ep2_train.log
        # 끝난 학습에서 이어 epoch 2를 돌립니다. lr은 이어 붙인 구간에서 다시 warmup -> cosine입니다.
    python tools/train_plus32.py --resume --ckpt data/plus32ep2_ckpt.pth --state data/plus32ep2_last.pth \
        --log data/plus32ep2_train.log   # 이어 붙인 학습이 끊겼을 때. --continue-from 없이 ep2 경로 셋을 줍니다.
        # 다시 warmup한 직후 dev loss가 잠깐 오르므로, 여러 epoch를 이을 때는 --no-early-stop을 씁니다.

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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from attention import MultiHeadAttention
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
            "best", "stop_ref", "patience", "start", "peak", "early_stop")
# start, peak, early_stop이 없던 예전 state를 읽을 때 쓰는 값입니다.
RUN_DEFAULTS = {"start": 0, "peak": PEAK_LR, "early_stop": True}


def lr_at(step, total_steps, warmup, peak=PEAK_LR):
    """step번째 update(1부터)의 lr. 선형 warmup 뒤 cosine으로 peak의 10%까지 내립니다."""
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total_steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def run_lr(run, step):
    """lr schedule은 run["start"](이어 붙인 지점)부터 total_steps까지의 구간에 적용합니다."""
    return lr_at(step - run["start"], run["total_steps"] - run["start"], run["warmup"], run["peak"])


def fused_attention_forward(self, x, causal_mask=True, return_attention_weights=False):
    """MultiHeadAttention.forward와 같은 계산을 PyTorch fused kernel로 합니다. 가중치 구조는 그대로입니다."""
    if return_attention_weights:
        raise ValueError("--fast-attention은 attention weight를 돌려주지 않습니다.")
    B, T, _ = x.shape
    q, k, v = (w(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
               for w in (self.W_query, self.W_key, self.W_value))
    context = F.scaled_dot_product_attention(
        q, k, v, dropout_p=self.dropout.p if self.training else 0.0, is_causal=causal_mask)
    return self.out_proj(context.transpose(1, 2).reshape(B, T, self.d_out))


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
    ap.add_argument("--continue-from", type=Path, default=None,
                    help="끝난 학습의 state에서 이어 --max-epochs까지 학습합니다. 원본 파일은 읽기만 합니다.")
    ap.add_argument("--peak-lr", type=float, default=PEAK_LR)
    ap.add_argument("--fast-attention", action="store_true",
                    help="attention을 F.scaled_dot_product_attention으로 계산합니다. checkpoint는 그대로 호환됩니다.")
    ap.add_argument("--compile", action="store_true", help="torch.compile로 학습합니다(시작할 때 컴파일 시간이 듭니다).")
    ap.add_argument("--fused-adamw", action="store_true", help="AdamW를 fused kernel로 계산합니다.")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="early stop 없이 목표 step까지 학습합니다. state에 남아 resume·이어 붙이기에도 이어집니다. "
                         "--resume과 함께 주면 early stop으로 멈춘 학습을 끝까지 이어 갑니다"
                         "(첫 eval 전에 끊기면 state에 아직 남지 않으니 다시 줍니다).")
    args = ap.parse_args(argv)
    if args.resume and args.continue_from is not None:
        ap.error("--resume과 --continue-from은 같이 쓸 수 없습니다.")
    if not (math.isfinite(args.peak_lr) and args.peak_lr > 0):
        ap.error(f"--peak-lr는 0보다 큰 유한한 값이어야 합니다: {args.peak_lr}")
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
    if args.continue_from is not None:
        if not args.continue_from.is_file():
            raise SystemExit(f"--continue-from할 state가 없습니다: {args.continue_from}")
        if args.continue_from.resolve() in (args.state.resolve(), args.ckpt.resolve(), args.log.resolve()):
            raise SystemExit("--continue-from 원본과 --state/--ckpt/--log는 다른 파일이어야 합니다.")
        if args.log.is_file() and len(args.log.read_bytes().splitlines()) > 1:
            raise SystemExit(f"{args.log}에 이미 학습 기록이 있습니다. 이어 붙인 학습은 새 --log에 씁니다.")
    if not args.resume and (args.state.exists() or args.ckpt.exists()):
        raise SystemExit(f"{args.state} 또는 {args.ckpt}가 이미 있습니다. 덮어쓰지 않습니다.\n"
                         "  이어서 학습하려면 --resume, 새로 시작하려면 파일을 옮기거나 지우세요.")


def build_model(cfg, device, args):
    set_seed(args.seed)
    for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
        backend.allow_tf32 = args.precision == "tf32"
    model = GPTModel(cfg).to(device)
    if args.fast_attention:
        for m in model.modules():
            if isinstance(m, MultiHeadAttention):
                m.forward = partial(fused_attention_forward, m)
    if args.compile:
        model.compile()   # in-place라 state_dict key가 바뀌지 않습니다
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=PEAK_LR, betas=(0.9, 0.95), fused=args.fused_adamw or None)
    return model, optimizer


def new_run(args, steps_per_epoch, data_key):
    """처음 시작할 때의 진행 상태. 이 dict의 key가 그대로 state 파일에 저장됩니다."""
    return plan_schedule(args, steps_per_epoch, {"step": 0, "epoch": 0, "position": 0,
                                                 "data_key": data_key})


def plan_schedule(args, steps_per_epoch, run):
    """run["step"]부터 --max-epochs(또는 --max-steps)까지의 lr 구간을 정하고 best·patience를 새로 셉니다."""
    total_steps, limit = args.max_epochs * steps_per_epoch, "epoch_cap"
    if args.max_steps is not None and args.max_steps < total_steps:
        total_steps, limit = args.max_steps, "max_steps"
    span = total_steps - run["step"]
    if span <= 0:
        raise SystemExit(f"이미 step {run['step']}까지 학습했습니다. --max-epochs/--max-steps를 늘리세요 "
                         f"(지금 목표 {total_steps}).")
    warmup = args.warmup_steps
    if warmup is None:
        warmup = min(2000, span // 10)
    if not 0 <= warmup < span:
        raise SystemExit(f"warmup {warmup}은 0 이상 학습할 step 수 {span} 미만이어야 합니다.")
    return {**run, "total_steps": total_steps, "warmup": warmup, "limit": limit,
            "best": math.inf, "stop_ref": math.inf, "patience": 0,
            "start": run["step"], "peak": args.peak_lr, "early_stop": not args.no_early_stop}


def save_state(path, run, weights, device):
    save_atomic({**weights, **run,
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                 "numpy_rng": np.random.get_state()}, path)


def load_state(path, data_key, model, optimizer, device):
    """model, optimizer, RNG를 복원하고 진행 상태 dict를 돌려줍니다."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "data_key" not in state:
        raise SystemExit(f"{path}는 state 파일(*_last.pth)이 아닙니다. checkpoint(*_ckpt.pth)는 이어 학습할 수 없습니다.")
    if tuple(state["data_key"]) != data_key:
        raise SystemExit(f"state의 (window 수, step당 window, seed) {tuple(state['data_key'])}가 "
                         f"지금 {data_key}와 다릅니다.")
    try:
        model.load_state_dict(state["model_state_dict"])
    except RuntimeError as e:
        raise SystemExit(f"{path}의 모델 크기가 지금 config와 다릅니다. --config를 확인하세요.\n  {e}") from e
    opt_state = state["optimizer_state_dict"]
    for group in opt_state["param_groups"]:   # 저장할 때와 달라도 지금 --fused-adamw를 따릅니다
        group["fused"] = optimizer.param_groups[0]["fused"]
    optimizer.load_state_dict(opt_state)
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    return {key: state[key] if key in state else RUN_DEFAULTS[key] for key in RUN_KEYS}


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
    train_loss = f"{torch.stack(train_losses).mean().item():.4f}" if train_losses else ""
    speed = f"{len(train_losses) * step_tokens / train_seconds:.0f}" if train_losses else ""
    row = [step, step * step_tokens,
           f"{run_lr(run, step):.6g}", train_loss,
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


def is_finished(run):
    """total_steps에 닿았거나, (early stop이 켜져 있고) 이어 붙인 구간의 50%를 지난 뒤 patience가 다 찼으면 끝입니다."""
    return run["step"] >= run["total_steps"] or (
        run["early_stop"] and run["patience"] >= PATIENCE
        and run["step"] - run["start"] >= (run["total_steps"] - run["start"]) / 2)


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
    while not is_finished(run):
        tick = time.time()
        if run["position"] + batch > n_windows:
            run["epoch"], run["position"] = run["epoch"] + 1, 0
            order = epoch_order(n_windows, seed, run["epoch"])
        for group in optimizer.param_groups:
            group["lr"] = run_lr(run, run["step"] + 1)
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
        train_losses.append(step_loss)   # GPU tensor 그대로 둡니다. step마다 동기화하지 않습니다
        # 멈추는 step에서도 eval해서 state를 남깁니다. 안 그러면 state가 앞 eval에 머물러 이어 붙일 수 없습니다.
        # 이 eval에서 dev가 나아지면 patience가 0이 되어 학습이 이어집니다(의도한 동작).
        eval_now = run["step"] % args.eval_every == 0 or is_finished(run)
        if eval_now and device.type == "cuda":
            torch.cuda.synchronize()   # 쌓여 있던 GPU 작업까지 train 시간에 넣습니다
        train_seconds += time.time() - tick
        if eval_now:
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
        if args.no_early_stop:
            run["early_stop"] = False
    elif args.continue_from is not None:
        done = load_state(args.continue_from, data_key, model, optimizer, device)
        if not is_finished(done):
            raise SystemExit(f"{args.continue_from}의 학습이 아직 끝나지 않았습니다 "
                             f"(step {done['step']}/{done['total_steps']}). 끝난 뒤에 이어 붙이세요.")
        run = plan_schedule(args, steps_per_epoch, {k: done[k] for k in ("step", "epoch", "position", "data_key")})
        run["early_stop"] = run["early_stop"] and done["early_stop"]   # 앞 구간에서 껐으면 이어 붙여도 꺼진 채입니다
    else:
        run = new_run(args, steps_per_epoch, data_key)

    for path in (args.ckpt, args.state, args.log):
        path.parent.mkdir(parents=True, exist_ok=True)
    if not args.log.exists() or args.log.stat().st_size == 0:
        args.log.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")

    remaining = (run["total_steps"] - run["step"]) * batch * ctx
    print(f"device {device} | {args.precision} | train {len(train_ids):,} tokens | "
          f"{steps_per_epoch:,} steps/epoch | micro-batch {args.micro_batch} x accum {args.accum} | "
          f"fast-attention {args.fast_attention} | compile {args.compile} | "
          f"fused-adamw {args.fused_adamw} | early-stop {run['early_stop']}")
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
