# -*- coding: utf-8 -*-
"""NSMC + 한국어 위키백과 샘플로 BPE vocabulary를 학습합니다.

사용:
    python tools/train_vocab.py --vocab-size 3000 --chars 1500000
    python tools/train_vocab.py --vocab-size 3000 --chars 1500000 --out data/nsmc_bpe_vocab_basic.json

샘플은 두 코퍼스의 문자 수 비율에 맞춰 나눕니다. vocabulary JSON은 data/에 저장되며 git에 올라가지 않습니다.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def read_text(path):
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def main():
    from bpe import BPETokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=3000)
    ap.add_argument("--chars", type=int, default=1_500_000, help="학습에 쓸 샘플 문자 수")
    ap.add_argument("--out", default="data/nsmc_bpe_vocab_basic.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"이미 존재합니다: {out} (--force로 재학습)")
        return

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
    tokenizer = BPETokenizer(vocab_size=args.vocab_size).train(corpus)
    tokenizer.save(out)
    print(f"{time.time() - t0:.1f}초 | 어휘 {len(tokenizer.id_to_token)}개, "
          f"merge {len(tokenizer.merges)}개 -> {out}")


if __name__ == "__main__":
    main()
