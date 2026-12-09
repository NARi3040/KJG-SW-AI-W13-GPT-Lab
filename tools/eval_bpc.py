# -*- coding: utf-8 -*-
"""고정 검증 텍스트(nsmc_lm_val, wiki_lm_val)에 대해 BPC(bits per character)를 계산합니다.

사용:
    python tools/eval_bpc.py --config basic --ckpt data/extra_ckpt_10ep.pth --vocab data/nsmc_bpe_vocab_basic.json
    python tools/eval_bpc.py --config plus --ckpt data/plus_ckpt.pth --vocab data/nsmc_bpe_vocab_basic.json
    python tools/eval_bpc.py --config plus --ckpt data/plus_ckpt.pth --vocab data/nsmc_bpe_vocab_basic.json --check-anchor
    python tools/eval_bpc.py --config plus32 --ckpt data/plus32_ckpt.pth --vocab data/bpe_vocab_plus32.json
"""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
SRC = ROOT / "src"
for _p in (str(SRC), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def iter_windows(n_tokens: int, ctx: int, stride: int):
    """(begin, end, score_from) 윈도를 생성해 인덱스 1..n_tokens-1을 정확히 한 번씩 채점합니다."""
    if n_tokens < 2:
        raise ValueError(f"토큰 수는 2 이상이어야 합니다: {n_tokens}")
    if ctx <= 0:
        raise ValueError(f"ctx는 양수여야 합니다: {ctx}")
    if stride <= 0 or stride > ctx:
        raise ValueError(f"stride는 1..{ctx} 범위여야 합니다: {stride}")

    last_scored = 0
    for begin in range(0, n_tokens - 1, stride):
        end = min(begin + ctx, n_tokens - 1)
        score_from = max(0, last_scored - begin)
        if score_from < end - begin:
            yield begin, end, score_from
            last_scored = end
        if end == n_tokens - 1:
            break


def compute_bpc(total_nll_nats: float, total_chars: int) -> float:
    """총 NLL(nats)과 문자 수로부터 BPC(bits per character)를 계산합니다."""
    if total_chars <= 0:
        raise ValueError(f"total_chars는 양수여야 합니다: {total_chars}")
    if not math.isfinite(total_nll_nats):
        raise ValueError(f"유효하지 않은 total_nll_nats: {total_nll_nats}")
    return total_nll_nats / (math.log(2.0) * total_chars)


def validate_file(path: Path, label: str) -> Path:
    """파일 존재 여부와 비어 있지 않음을 확인합니다."""
    if not path.is_file():
        raise FileNotFoundError(f"{label} 파일이 없습니다: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"{label} 파일이 비어 있습니다: {path}")
    return path


def read_nonempty_lines(path: Path) -> list[str]:
    """공백만 있는 줄을 제외한 줄 목록을 읽습니다(train_extra.py 규칙)."""
    validate_file(path, "텍스트")
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"유효한 줄이 없습니다: {path}")
    return lines


def load_config(name: str) -> dict:
    """src/configs.py에서 config를 지연 로드합니다."""
    import configs

    if name == "basic":
        return configs.BASIC_CONFIG
    if name == "plus":
        return configs.PLUS_CONFIG
    if name == "plus32":
        if not hasattr(configs, "PLUS32_CONFIG"):
            raise RuntimeError("src/configs.py에 PLUS32_CONFIG가 아직 정의되지 않았습니다.")
        return configs.PLUS32_CONFIG
    if name == "plus15":
        return configs.PLUS15_CONFIG
    raise ValueError(f"지원하지 않는 config: {name}")


def make_encoder(tokenizer):
    """tools/fast_bpe.py의 FastEncoder를 우선 사용하고 실패 시 tokenizer.encode로 대체합니다."""
    try:
        from fast_bpe import FastEncoder
        return FastEncoder(tokenizer).encode
    except ImportError as exc:
        print(f"[경고] tools/fast_bpe.py import 실패({exc}); tokenizer.encode로 대체합니다.",
              file=sys.stderr)
        return tokenizer.encode


def encode_lines(lines: list[str], encode_fn) -> tuple[list[int], int]:
    """줄별로 구분자 없이 인코딩하고 총 문자 수를 함께 반환합니다."""
    ids: list[int] = []
    chars = 0
    for line in lines:
        chars += len(line)
        ids.extend(encode_fn(line))
    if len(ids) < 2:
        raise ValueError(f"인코딩된 토큰 수가 너무 적습니다: {len(ids)}")
    return ids, chars


def eval_segment(ids: list[int], chars: int, model, device, ctx: int, stride: int, batch_size: int) -> dict:
    """단일 토큰 스트림을 fp32·동일 길이 배치로 평가해 NLL, 평균 loss, BPC를 반환합니다."""
    if batch_size <= 0:
        raise ValueError(f"batch_size는 양수여야 합니다: {batch_size}")

    groups: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for begin, end, score_from in iter_windows(len(ids), ctx, stride):
        groups[end - begin].append((begin, end, score_from))

    model.eval()
    total_nll = 0.0
    scored_tokens = 0
    with torch.no_grad():
        for win_len, group in groups.items():
            for i in range(0, len(group), batch_size):
                chunk = group[i:i + batch_size]
                inp = torch.tensor([ids[b:e] for b, e, _ in chunk],
                                   dtype=torch.long, device=device)
                tgt = torch.tensor([ids[b + 1:e + 1] for b, e, _ in chunk],
                                   dtype=torch.long, device=device)
                logits = model(inp).float()
                loss_per_pos = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    reduction="none",
                ).view(len(chunk), win_len)

                first_sf = chunk[0][2]
                if all(sf == first_sf for _, _, sf in chunk):
                    total_nll += float(loss_per_pos[:, first_sf:].sum().item())
                    scored_tokens += len(chunk) * (win_len - first_sf)
                else:
                    for r, (_, _, sf) in enumerate(chunk):
                        total_nll += float(loss_per_pos[r, sf:].sum().item())
                        scored_tokens += win_len - sf

    assert scored_tokens == len(ids) - 1, f"채점 토큰 수 불일치: {scored_tokens} != {len(ids) - 1}"
    return {
        "nll_nats": total_nll,
        "tokens": scored_tokens,
        "chars": chars,
        "mean_loss": total_nll / scored_tokens,
        "bpc": compute_bpc(total_nll, chars),
    }


def check_anchors(config_name: str, nsmc_ids: list[int], wiki_ids: list[int],
                  nsmc_chars: int, wiki_chars: int, model, device, ctx: int,
                  batch_size: int, eval_mean_loss_ctx: float | None) -> bool:
    """Sanity anchor (a) val ID 일치 여부와 (b) calc_loss_loader 일치를 확인합니다."""
    from train import calc_loss_loader

    ok = True
    if config_name == "plus":
        npz_path = validate_file(ROOT / "data/extra_ids_plus_10245414.npz", "anchor npz")
        expected = np.load(npz_path)["val"].astype(np.int64)
        actual = np.asarray(nsmc_ids + wiki_ids, dtype=np.int64)
        if actual.shape == expected.shape and np.array_equal(actual, expected):
            print(f"[anchor a] val_ids: PASS ({len(actual):,} tokens)")
        else:
            ok = False
            n = min(len(actual), len(expected))
            diffs = np.flatnonzero(actual[:n] != expected[:n])
            first_idx = int(diffs[0]) if len(diffs) > 0 else n
            print(f"[anchor a] val_ids: FAIL (actual={len(actual):,}, expected={len(expected):,}, "
                  f"first_mismatch={first_idx})")
    else:
        print(f"[anchor a] val_ids: SKIP (기준 npz는 plus만 있습니다, config={config_name})")

    if eval_mean_loss_ctx is None:
        r_nsmc = eval_segment(nsmc_ids, nsmc_chars, model, device, ctx, ctx, batch_size)
        r_wiki = eval_segment(wiki_ids, wiki_chars, model, device, ctx, ctx, batch_size)
        eval_mean_loss_ctx = (r_nsmc["nll_nats"] + r_wiki["nll_nats"]) / (
            r_nsmc["tokens"] + r_wiki["tokens"]
        )

    inps, tgts = [], []
    for ids in (nsmc_ids, wiki_ids):
        for b in range(0, len(ids) - ctx, ctx):
            inps.append(ids[b:b + ctx])
            tgts.append(ids[b + 1:b + ctx + 1])
    loader = DataLoader(
        TensorDataset(torch.tensor(inps, dtype=torch.long),
                      torch.tensor(tgts, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=False,
    )
    model.eval()
    with torch.no_grad():
        loader_loss = calc_loss_loader(loader, model, device)

    diff = abs(eval_mean_loss_ctx - loader_loss)
    status = "PASS" if diff <= 0.01 else "FAIL"
    if status != "PASS":
        ok = False
    print(f"[anchor b] stride={ctx}: eval_bpc={eval_mean_loss_ctx:.6f}, "
          f"calc_loss_loader={loader_loss:.6f}, diff={diff:.6f} -> {status}")
    return ok


def main():
    from bpe import BPETokenizer
    from configs import assert_vocab_match
    from model import GPTModel
    from train import load_checkpoint
    from utils import get_device

    ap = argparse.ArgumentParser(description="고정 검증 텍스트에 대한 BPC 평가기")
    ap.add_argument("--config", choices=("basic", "plus", "plus32", "plus15"), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--check-anchor", action="store_true")
    args = ap.parse_args()

    if args.batch_size <= 0:
        raise SystemExit(f"--batch-size는 양수여야 합니다: {args.batch_size}")

    cfg = load_config(args.config)
    ctx = cfg["context_length"]
    stride = ctx // 2 if args.stride is None else args.stride
    if stride <= 0 or stride > ctx:
        raise SystemExit(f"--stride는 1..{ctx} 범위여야 합니다: {stride}")

    ckpt_path = validate_file(Path(args.ckpt), "checkpoint")
    vocab_path = validate_file(Path(args.vocab), "vocab")
    nsmc_path = validate_file(ROOT / "data/nsmc_lm_val.txt", "nsmc_lm_val")
    wiki_path = validate_file(ROOT / "data/wiki_lm_val.txt", "wiki_lm_val")

    tokenizer = BPETokenizer().load(vocab_path)
    assert_vocab_match(cfg, tokenizer)
    encode_fn = make_encoder(tokenizer)

    nsmc_ids, nsmc_chars = encode_lines(read_nonempty_lines(nsmc_path), encode_fn)
    wiki_ids, wiki_chars = encode_lines(read_nonempty_lines(wiki_path), encode_fn)

    device = get_device()
    model = GPTModel(cfg).to(device)
    load_checkpoint(model, None, ckpt_path, device)
    model.float()
    model.eval()

    params = sum(p.numel() for p in model.parameters())
    vocab_size = len(tokenizer.id_to_token)

    r_nsmc = eval_segment(nsmc_ids, nsmc_chars, model, device, ctx, stride, args.batch_size)
    r_wiki = eval_segment(wiki_ids, wiki_chars, model, device, ctx, stride, args.batch_size)

    total_nll = r_nsmc["nll_nats"] + r_wiki["nll_nats"]
    total_tokens = r_nsmc["tokens"] + r_wiki["tokens"]
    total_chars = r_nsmc["chars"] + r_wiki["chars"]
    total_loss = total_nll / total_tokens
    total_bpc = compute_bpc(total_nll, total_chars)

    print(f"config={args.config} | params={params:,} | ctx={ctx} | vocab={vocab_size} | "
          f"stride={stride} | batch_size={args.batch_size} | device={device}")
    for name, res in (("nsmc", r_nsmc), ("wiki", r_wiki)):
        print(f"  {name:5s}: tokens={res['tokens']:,} | chars={res['chars']:,} | "
              f"mean_loss={res['mean_loss']:.6f} | BPC={res['bpc']:.6f}")
    print(f"  total: tokens={total_tokens:,} | chars={total_chars:,} | "
          f"mean_loss={total_loss:.6f} | BPC={total_bpc:.6f}")

    if args.check_anchor:
        eval_ctx_loss = total_loss if stride == ctx else None
        ok = check_anchors(
            args.config, nsmc_ids, wiki_ids, nsmc_chars, wiki_chars,
            model, device, ctx, args.batch_size, eval_ctx_loss,
        )
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
