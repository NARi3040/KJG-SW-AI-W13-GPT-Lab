# -*- coding: utf-8 -*-
"""BPETokenizer와 출력이 같은 빠른 encoder(FastEncoder)와 trainer(train_fast).

사용:
    # 과제 encode와 비교 (불일치가 있으면 exit 1)
    python tools/fast_bpe.py --bench data/nsmc_bpe_vocab_basic.json --lines 2000

    # 텍스트 파일을 uint16 token ID 파일로 encode (빈 줄 제외, 줄 단위, 구분자 없음)
    python tools/fast_bpe.py encode --vocab V.json --out OUT.bin [--repeat K] FILE...
"""
import argparse
import heapq
import os
import random
import sys
import time
from array import array
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer, BYTE_OFFSET, NUM_BYTES

FIRST_MERGE_ID = BYTE_OFFSET + NUM_BYTES
DEFAULT_BENCH_FILES = [str(ROOT / "data" / "wiki_lm_val.txt"),
                       str(ROOT / "data" / "nsmc_lm_val.txt")]
EDGE_STRINGS = ["", "a", "aaaa", "aaaaa", "ㅋㅋㅋㅋㅋ", "😀👍🏽 영화 🎬",
                "이 movie는 10/10, 완전 GOOD!!  ㅠㅠ\t..."]


class FastEncoder:
    """rank가 가장 낮은 pair(같으면 왼쪽)부터 병합합니다. 줄 길이 n에 대해 O(n log n)."""

    def __init__(self, tokenizer):
        self.ranks = {pair: r for r, pair in enumerate(tokenizer.merges)}
        if len(self.ranks) != len(tokenizer.merges):
            raise ValueError("merges에 중복 pair가 있습니다")
        # 병합이 앞선 token만 참조해야 순차 적용(과제 encode)과 결과가 같습니다.
        for pair, r in self.ranks.items():
            if len(pair) != 2 or not all(0 <= i < FIRST_MERGE_ID + r for i in pair):
                raise ValueError(f"잘못된 merge {r}: {pair}")

    def encode(self, text):
        tok = [b + BYTE_OFFSET for b in text.encode("utf-8")]
        n, get = len(tok), self.ranks.get
        nxt = list(range(1, n + 1))   # n = 끝
        prv = list(range(-1, n - 1))  # -1 = 처음
        heap = [(r, i) for i, r in enumerate(map(get, zip(tok, tok[1:]))) if r is not None]
        heapq.heapify(heap)
        while heap:
            rank, i = heapq.heappop(heap)
            j = nxt[i]
            # 지워진 node는 tok이 None이라 어떤 pair와도 일치하지 않습니다.
            if j == n or get((tok[i], tok[j])) != rank:
                continue
            tok[i], tok[j] = FIRST_MERGE_ID + rank, None
            k = nxt[i] = nxt[j]
            if k < n:
                prv[k] = i
                r = get((tok[i], tok[k]))
                if r is not None:
                    heapq.heappush(heap, (r, i))
            h = prv[i]
            if h >= 0:
                r = get((tok[h], tok[i]))
                if r is not None:
                    heapq.heappush(heap, (r, h))
        return [t for t in tok if t is not None]


def train_fast(tokenizer, corpus):
    """tokenizer.train(corpus)와 같은 상태를 만듭니다. merge마다 전체를 다시 세지 않고 바뀐 pair만 갱신합니다."""
    tokenizer._init_special_tokens()
    tok = [b + BYTE_OFFSET for b in corpus.encode("utf-8")]
    n = len(tok)
    nxt = list(range(1, n + 1))   # n = 끝
    prv = list(range(-1, n - 1))  # -1 = 처음
    counts, where = {}, {}        # pair -> 개수, pair -> 시작 위치(왼쪽부터, 낡은 항목 포함)

    def add(pair, pos):
        if pair in counts:
            counts[pair] += 1
            where[pair].append(pos)
        else:
            counts[pair], where[pair] = 1, [pos]

    for i, pair in enumerate(zip(tok, tok[1:])):
        add(pair, i)
    # 한 번 만들어진 pair의 개수는 줄기만 하므로 heap의 값은 항상 실제 이상입니다(꺼낼 때 갱신).
    heap = [(-c, p) for p, c in counts.items() if c >= 2]
    heapq.heapify(heap)

    while len(tokenizer.id_to_token) < tokenizer.vocab_size and heap:
        stored, pair = heapq.heappop(heap)
        count = counts.get(pair, 0)
        if count != -stored:
            if count >= 2:
                heapq.heappush(heap, (-count, pair))
            continue
        a, b = pair
        new_id = len(tokenizer.id_to_token)
        new_token = tokenizer.id_to_token[a] + tokenizer.id_to_token[b]
        tokenizer.id_to_token[new_id] = new_token
        tokenizer.token_to_id[new_token] = new_id
        tokenizer.merges.append(pair)

        fresh = set()  # new_id를 포함하는 pair. 개수는 이번 병합이 끝나야 확정됩니다.
        for i in where.pop(pair):
            j = nxt[i]
            # 지워진 node는 tok이 None이라 겹치는 자리(aaa)와 낡은 위치가 여기서 걸러집니다.
            if tok[i] != a or j == n or tok[j] != b:
                continue
            h, k = prv[i], nxt[j]
            if h >= 0:
                counts[(tok[h], a)] -= 1
            if k < n:
                counts[(b, tok[k])] -= 1
                prv[k] = i
            tok[i], tok[j] = new_id, None
            nxt[i] = k
            if h >= 0:
                key = (tok[h], new_id)
                add(key, h)
                fresh.add(key)
            if k < n:
                key = (new_id, tok[k])
                add(key, i)
                fresh.add(key)
        del counts[pair]
        for key in fresh:
            if counts[key] >= 2:
                heapq.heappush(heap, (-counts[key], key))
    return tokenizer


def iter_lines(paths):
    """train_extra.encode_corpus와 같은 줄 분리(splitlines, 빈 줄 제외)를 streaming으로."""
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                for line in raw.splitlines():
                    if line.strip():
                        yield line


def sample_lines(paths, n, seed=42):
    """reservoir sampling: 파일 전체를 메모리에 올리지 않고 n줄을 뽑습니다."""
    rng, sample = random.Random(seed), []
    for i, line in enumerate(iter_lines(paths)):
        if i < n:
            sample.append(line)
        else:
            j = rng.randrange(i + 1)
            if j < n:
                sample[j] = line
    return sample


def check_files(paths):
    for p in paths:
        if not Path(p).is_file() or Path(p).stat().st_size == 0:
            raise SystemExit(f"파일이 없거나 비어 있습니다: {p}")


def load_tokenizer(path):
    check_files([path])
    tokenizer = BPETokenizer().load(path)
    size = len(tokenizer.id_to_token)
    if size != FIRST_MERGE_ID + len(tokenizer.merges) or max(tokenizer.id_to_token) >= size:
        raise SystemExit(f"vocabulary의 token 수와 merges가 맞지 않습니다: {path}")
    return tokenizer


def bench(vocab, n_lines, files):
    check_files(files)
    tokenizer = load_tokenizer(vocab)
    fast = FastEncoder(tokenizer)
    lines = sample_lines(files, n_lines)
    if not lines:
        raise SystemExit("비교할 줄이 없습니다 (빈 줄만 있음)")
    texts = EDGE_STRINGS + lines
    chars = sum(map(len, texts))

    t0 = time.perf_counter()
    got = [fast.encode(t) for t in texts]
    t1 = time.perf_counter()
    want = [tokenizer.encode(t) for t in texts]
    t2 = time.perf_counter()

    mismatches = sum(a != b for a, b in zip(got, want))
    print(f"lines {len(lines):,} + edge {len(EDGE_STRINGS)} | chars {chars:,}")
    print(f"mismatches {mismatches}")
    print(f"course {chars / (t2 - t1):,.0f} chars/s | fast {chars / (t1 - t0):,.0f} chars/s")
    print(f"speedup {(t2 - t1) / (t1 - t0):.1f}x")
    return 1 if mismatches else 0


_ENCODER = None


def _init_worker(vocab_path):
    global _ENCODER
    _ENCODER = FastEncoder(BPETokenizer().load(vocab_path))


def _encode_line(line):
    return array("H", _ENCODER.encode(line)).tobytes()


def encode_files(vocab, files, out, repeat=1, workers=16):
    check_files(files)
    tokenizer = load_tokenizer(vocab)
    vocab_size = len(tokenizer.id_to_token)
    if vocab_size > 1 << 16:
        raise SystemExit(f"vocab {vocab_size}은 uint16에 담을 수 없습니다")
    FastEncoder(tokenizer)  # 잘못된 merges는 worker를 띄우기 전에 실패시킵니다

    tmp = str(out) + ".tmp"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with open(tmp, "wb") as f:
            with Pool(workers, initializer=_init_worker, initargs=(str(vocab),)) as pool:
                for buf in pool.imap(_encode_line, iter_lines(files), chunksize=64):
                    ids = np.frombuffer(buf, dtype=np.uint16)
                    if ids.size and ids.max() >= vocab_size:
                        raise ValueError(f"vocab 밖의 token ID: {ids.max()}")
                    f.write(buf)
                    count += len(ids)
            if not count:
                raise SystemExit("encode할 줄이 없습니다 (빈 줄만 있음)")
            # 다시 encode하지 않고 첫 번째 사본을 이어 붙입니다.
            f.flush()
            size = f.tell()
            with open(tmp, "rb") as src:
                for _ in range(repeat - 1):
                    src.seek(0)
                    left = size
                    while left:
                        chunk = src.read(min(left, 1 << 24))
                        f.write(chunk)
                        left -= len(chunk)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return count * repeat


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"1 이상이어야 합니다: {value}")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", metavar="VOCAB", help="과제 encode와 비교")
    ap.add_argument("--lines", type=positive_int, default=2000, help="--bench에서 뽑을 줄 수")
    ap.add_argument("--files", nargs="+", default=DEFAULT_BENCH_FILES, help="--bench 입력")
    sub = ap.add_subparsers(dest="command")
    enc = sub.add_parser("encode", help="파일을 uint16 token ID로 encode")
    enc.add_argument("--vocab", required=True)
    enc.add_argument("--out", required=True)
    enc.add_argument("--repeat", type=positive_int, default=1)
    enc.add_argument("--workers", type=positive_int, default=16)
    enc.add_argument("inputs", nargs="+", metavar="FILE")
    args = ap.parse_args(argv)

    if args.command == "encode":
        n = encode_files(args.vocab, args.inputs, args.out, args.repeat, args.workers)
        print(f"tokens {n:,} -> {args.out}")
        return 0
    if args.bench:
        return bench(args.bench, args.lines, args.files)
    ap.error("--bench VOCAB 또는 encode가 필요합니다")


if __name__ == "__main__":
    sys.exit(main())
