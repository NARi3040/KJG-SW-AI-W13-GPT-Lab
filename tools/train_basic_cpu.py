# -*- coding: utf-8 -*-
"""BASIC_CONFIG를 CPU로 학습하면서 학습 중 데이터를 모두 기록합니다.

사용: python tools/train_basic_cpu.py --minutes 30          (--out data/basic_cpu)

출력 (--out):
    steps.csv    매 step: loss, lr, grad norm, tokens/s, CPU%, RSS
    evals.csv    주기: train/val loss, perplexity
    params.csv   주기: parameter별 grad norm, weight norm, update ratio
    probs.jsonl  주기: 고정 prompt의 next-token 상위 20개 확률과 entropy
    samples.jsonl 주기: 고정 prompt의 생성문
    attention/step_N.npz  주기: 고정 prompt의 layer별 attention weight
    ckpt/step_N.pth       주기: model weight, ckpt.pth는 마지막 model
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # torch import 전에: GPU는 다른 학습이 쓰는 중

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

from sampling import filtered_probs, sample_ids

PROMPTS = ["이 영화는", "배우들의 연기가", "대한민국은"]
SAMPLE_SETTINGS = {"greedy": {"temperature": 0.0}, "t1.0": {"temperature": 1.0},
                   "t0.8_k20_p0.95": {"temperature": 0.8, "top_k": 20, "top_p": 0.95}}


def lr_at(progress, step, peak, warmup=100):
    """warmup step 동안 선형으로 올린 뒤, 시간 진행률(0~1)에 따라 peak의 10%까지 cosine으로 내립니다."""
    cosine = 0.1 + 0.45 * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return peak * cosine * min(1.0, step / warmup)


class Log:
    """header를 한 번 쓰고 행마다 flush하는 CSV."""

    def __init__(self, path, columns):
        self.file = open(path, "x", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(columns)

    def row(self, *values):
        self.writer.writerow(values)
        self.file.flush()


def attention_maps(model, ids):
    """layer별 attention weight (H, T, T). block이 weight를 버리므로 hook으로 입력을 받아 다시 계산합니다."""
    inputs = []
    hooks = [block.att.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
             for block in model.trf_blocks]
    model(torch.tensor([ids]))
    for hook in hooks:
        hook.remove()
    return {f"layer{i}": block.att(x, return_attention_weights=True)[1][0].numpy()
            for i, (block, x) in enumerate(zip(model.trf_blocks, inputs))}


def mean_loss(model, loader, batches=20):
    from train import calc_loss_loader
    return calc_loss_loader(loader, model, "cpu", num_batches=batches)


@torch.no_grad()
def snapshot(step, model, tokenizer, out, probs_file, samples_file):
    """확률, attention, 생성문, checkpoint를 저장합니다."""
    model.eval()
    ctx = model.pos_emb.num_embeddings
    for prompt in PROMPTS:
        probs = torch.softmax(model(torch.tensor([tokenizer.encode(prompt)]))[0, -1], -1)
        top = torch.topk(probs, 20)
        probs_file.write(json.dumps({
            "step": step, "prompt": prompt,
            "entropy": -(probs * probs.clamp_min(1e-12).log()).sum().item(),
            "top": [[i, tokenizer.decode([i]), p] for i, p in zip(top.indices.tolist(), top.values.tolist())],
        }, ensure_ascii=False) + "\n")
        for name, setting in SAMPLE_SETTINGS.items():
            new = sample_ids(model, tokenizer.encode(prompt), 40, ctx, seed=0,
                             eos_id=tokenizer.get_eos_id(), **setting)
            samples_file.write(json.dumps({"step": step, "prompt": prompt, "setting": name,
                                           "text": tokenizer.decode(new)}, ensure_ascii=False) + "\n")
    np.savez_compressed(out / "attention" / f"step_{step}.npz",
                        **attention_maps(model, tokenizer.encode(PROMPTS[1])))
    torch.save({"model_state_dict": model.state_dict()}, out / "ckpt" / f"step_{step}.pth")
    probs_file.flush()
    samples_file.flush()
    model.train()


def main():
    from bpe import BPETokenizer
    from configs import BASIC_CONFIG, assert_vocab_match
    from model import GPTModel
    from train_extra import TokenDataset
    from utils import set_seed

    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--data", default="data/extra_ids_basic_4000001.npz", help="train_extra.py의 token cache")
    ap.add_argument("--vocab", default="data/nsmc_bpe_vocab_basic.json")
    ap.add_argument("--out", default="data/basic_cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    for name in ("minutes", "batch_size", "lr", "eval_every", "threads"):
        value = getattr(args, name)
        if not (math.isfinite(value) and value > 0):
            ap.error(f"--{name.replace('_', '-')}는 0보다 커야 합니다: {value}")

    torch.set_num_threads(args.threads)
    set_seed(42)
    tokenizer = BPETokenizer().load(args.vocab)
    assert_vocab_match(BASIC_CONFIG, tokenizer)
    data = np.load(args.data)
    ctx = BASIC_CONFIG["context_length"]
    for split in ("train", "val"):
        ids = data[split]
        if len(ids) <= ctx * args.batch_size or ids.min() < 0 or ids.max() >= BASIC_CONFIG["vocab_size"]:
            ap.error(f"{args.data}의 {split} token이 너무 적거나 vocabulary 범위를 벗어납니다.")
    train_set = TokenDataset(data["train"], ctx)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
    # 고정 batch를 eval mode로 잽니다. 단, train과 val은 위키 비율이 달라 두 값끼리는 비교하지 않습니다.
    fixed = torch.utils.data.Subset(train_set, range(0, len(train_set), len(train_set) // (20 * args.batch_size) or 1))
    train_eval = DataLoader(fixed, batch_size=args.batch_size)
    val_set = TokenDataset(data["val"], ctx)
    val_eval = DataLoader(torch.utils.data.Subset(val_set, range(0, len(val_set), len(val_set) // (20 * args.batch_size) or 1)),
                          batch_size=args.batch_size)

    out = Path(args.out)
    if (out / "steps.csv").exists():
        ap.error(f"{out}에 이전 기록이 있습니다. 다른 --out을 쓰세요.")
    (out / "attention").mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir(exist_ok=True)
    steps = Log(out / "steps.csv", ["step", "epoch", "tokens", "lr", "loss", "grad_norm",
                                    "tok_per_s", "elapsed_s", "cpu_percent", "rss_mb"])
    evals = Log(out / "evals.csv", ["step", "tokens", "elapsed_s", "train_loss", "val_loss", "val_perplexity"])
    params = Log(out / "params.csv", ["step", "param", "grad_norm", "weight_norm", "update_ratio"])
    probs_file = open(out / "probs.jsonl", "w", encoding="utf-8")
    samples_file = open(out / "samples.jsonl", "w", encoding="utf-8")

    model = GPTModel(BASIC_CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    process = psutil.Process()
    psutil.cpu_percent()
    (out / "run.json").write_text(json.dumps({
        "args": vars(args), "config": BASIC_CONFIG, "torch": torch.__version__,
        "params": sum(p.numel() for p in model.parameters()),
        "train_tokens": len(data["train"]), "val_tokens": len(data["val"]),
        "steps_per_epoch": len(loader)}, indent=2))

    def evaluate(step, tokens, elapsed):
        model.eval()
        with torch.no_grad():
            train_loss, val_loss = mean_loss(model, train_eval), mean_loss(model, val_eval)
        evals.row(step, tokens, round(elapsed, 1), train_loss, val_loss, math.exp(val_loss))
        snapshot(step, model, tokenizer, out, probs_file, samples_file)
        print(f"step {step} | {elapsed / 60:.1f}분 | train {train_loss:.3f} | val {val_loss:.3f}", flush=True)

    evaluate(0, 0, 0.0)
    model.train()
    start, step, epoch, tokens, done = time.time(), 0, 0, 0, False
    while not done:
        for inputs, targets in loader:
            began = time.time()
            step += 1
            lr = lr_at((began - start) / (args.minutes * 60), step, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
            loss.backward()
            done = time.time() - start >= args.minutes * 60
            record = done or step % args.eval_every == 0
            if record:  # clipping 전 grad와 update 전 weight를 남깁니다
                before = {n: (p.grad.norm().item(), p.detach().clone()) for n, p in model.named_parameters()}
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            if not math.isfinite(grad_norm):
                raise SystemExit(f"step {step}: grad norm이 {grad_norm}입니다. 중단합니다.")
            optimizer.step()
            tokens += inputs.numel()
            now = time.time()
            steps.row(step, epoch, tokens, lr, loss.item(), grad_norm, round(inputs.numel() / (now - began)),
                      round(now - start, 2), psutil.cpu_percent(), round(process.memory_info().rss / 2**20, 1))
            if record:
                for name, p in model.named_parameters():
                    grad, old = before[name]
                    params.row(step, name, grad, old.norm().item(),
                               ((p.detach() - old).norm() / old.norm().clamp_min(1e-12)).item())
                evaluate(step, tokens, now - start)
            if done:
                break
        epoch += 1
    torch.save({"model_state_dict": model.state_dict()}, out / "ckpt.pth")
    print(f"완료: step {step}, {out}")


if __name__ == "__main__":
    main()
