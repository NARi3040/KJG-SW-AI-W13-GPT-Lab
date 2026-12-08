# -*- coding: utf-8 -*-
"""NSMC + 한국어 위키백과 샘플로 BPE vocabulary를 학습합니다.

사용:
    python tools/train_vocab.py --vocab-size 3000 --chars 1500000
    python tools/train_vocab.py --vocab-size 3000 --chars 1500000 --out data/nsmc_bpe_vocab_basic.json
    python tools/train_vocab.py --vocab-size 6000 --chars 4000000 --out data/bpe_vocab_plus32.json \
        --sources data/plus32/train_wiki.txt data/plus32/train_namu.txt --nsmc data/plus32/train_nsmc.txt

샘플은 두 코퍼스의 문자 수 비율에 맞춰 나눕니다. vocabulary JSON은 data/에 저장되며 git에 올라가지 않습니다.
--sources를 주면 큰 파일을 통째로 읽지 않고 줄 단위로 무작위 표본을 뽑습니다(plus32용).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))


def read_text(path):
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def count_chars(path):
    """파일을 한 줄씩 읽어 비어 있지 않은 줄의 문자 수를 셉니다."""
    with open(path, encoding="utf-8") as f:
        return sum(len(line.strip()) for line in f)


def sample_lines(path, target_chars, rng):
    """비어 있지 않은 줄을 확률 target/전체로 뽑습니다. 전체를 메모리에 올리지 않습니다."""
    total = count_chars(path)
    if total == 0:
        raise SystemExit(f"빈 파일입니다: {path}")
    p = min(1.0, target_chars / total)
    picked = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and rng.random() < p:
                picked.append(line)
    return picked


def sample_sources(sources, nsmc_path, chars, nsmc_share, seed):
    """sources는 파일 크기 비율로, NSMC는 전체 샘플의 nsmc_share만큼 뽑아 공백으로 잇습니다."""
    if chars <= 0 or not 0.0 <= nsmc_share < 1.0:
        raise SystemExit(f"--chars는 양수, --nsmc-share는 [0, 1) 범위여야 합니다: {chars}, {nsmc_share}")
    paths = [Path(s) for s in sources] + ([Path(nsmc_path)] if nsmc_path else [])
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"파일이 없습니다: {path}")
    rng = random.Random(seed)
    sizes = [path.stat().st_size for path in map(Path, sources)]
    total_size = sum(sizes)
    if total_size == 0:
        raise SystemExit(f"모든 --sources 파일이 비어 있습니다: {', '.join(map(str, sources))}")
    rest = chars * (1.0 - nsmc_share) if nsmc_path else chars
    lines, composition = [], {}
    for path, size in zip(sources, sizes):
        picked = sample_lines(path, rest * size / total_size, rng)
        composition[str(path)] = sum(map(len, picked))
        lines += picked
    if nsmc_path:
        picked = sample_lines(nsmc_path, chars * nsmc_share, rng)
        composition[str(nsmc_path)] = sum(map(len, picked))
        lines += picked
    rng.shuffle(lines)
    # 줄을 공백으로 이어 per-line encode에서 나오지 않는 줄바꿈 merge를 만들지 않습니다.
    return " ".join(lines), composition


def main():
    from bpe import BPETokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=3000)
    ap.add_argument("--chars", type=int, default=1_500_000, help="학습에 쓸 샘플 문자 수")
    ap.add_argument("--out", default="data/nsmc_bpe_vocab_basic.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fast", action="store_true", help="결과가 같은 증분 trainer(tools/fast_bpe.py)를 씁니다")
    ap.add_argument("--sources", nargs="+", default=None, help="줄 단위 무작위 표본을 뽑을 텍스트 파일들")
    ap.add_argument("--nsmc", default=None, help="--sources와 함께: 비율을 고정해 뽑을 NSMC 파일")
    ap.add_argument("--nsmc-share", type=float, default=0.10, help="샘플 중 NSMC 문자 비율")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.vocab_size <= 260:
        raise SystemExit(f"--vocab-size는 260보다 커야 합니다: {args.vocab_size}")
    if args.chars <= 0:
        raise SystemExit(f"--chars는 양수여야 합니다: {args.chars}")

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"이미 존재합니다: {out} (--force로 재학습)")
        return

    if args.sources:
        corpus, composition = sample_sources(args.sources, args.nsmc, args.chars,
                                             args.nsmc_share, args.seed)
        print(f"vocab {args.vocab_size} | 샘플 {len(corpus):,}자 | " +
              ", ".join(f"{Path(k).name} {v:,}" for k, v in composition.items()))
    else:
        nsmc = read_text("data/nsmc_lm_train.txt")
        wiki = read_text("data/wiki_lm_train.txt")
        if not wiki:
            raise SystemExit("data/wiki_lm_train.txt가 없습니다. 먼저 tools/fetch_wiki.py를 실행하세요.")
        total = len(nsmc) + len(wiki)
        n_nsmc = int(args.chars * len(nsmc) / total)
        corpus = nsmc[:n_nsmc] + "\n" + wiki[:args.chars - n_nsmc]
        print(f"vocab {args.vocab_size} | 샘플 {len(corpus):,}자 "
              f"(nsmc {n_nsmc:,} + wiki {args.chars - n_nsmc:,})")

    t0 = time.time()
    tokenizer = BPETokenizer(vocab_size=args.vocab_size)
    if args.fast:
        from fast_bpe import train_fast
        train_fast(tokenizer, corpus)
    else:
        tokenizer.train(corpus)
    tmp_out = Path(f"{out}.tmp")
    try:
        tokenizer.save(tmp_out)
        os.replace(tmp_out, out)
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise
    if args.sources:
        sample_path = Path(f"{out}.sample.json")
        sample_tmp = Path(f"{sample_path}.tmp")
        payload = {
            "sources": composition,
            "total": sum(composition.values()),
            "seed": args.seed,
            "nsmc_share": args.nsmc_share,
        }
        try:
            sample_tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(sample_tmp, sample_path)
        except BaseException:
            sample_tmp.unlink(missing_ok=True)
            raise
    print(f"{time.time() - t0:.1f}초 | 어휘 {len(tokenizer.id_to_token)}개, "
          f"merge {len(tokenizer.merges)}개 -> {out}")


if __name__ == "__main__":
    main()
