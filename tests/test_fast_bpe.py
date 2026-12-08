# -*- coding: utf-8 -*-
"""tools/fast_bpe.py 테스트.  실행: pytest tests/test_fast_bpe.py -v

검증하는 불변조건
  1. FastEncoder.encode는 BPETokenizer.encode와 token ID가 같다
  2. encode 하위 명령은 줄 단위 encode 결과를 uint16으로 이어 쓰고, --repeat만큼 반복한다
  3. train_fast는 BPETokenizer.train과 merges, id_to_token, token_to_id가 같다
"""
import random
import sys

import numpy as np
import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT / "tools"))

from bpe import BPETokenizer
from fast_bpe import EDGE_STRINGS, FastEncoder, main, sample_lines, train_fast

SMOKE_VOCAB = ROOT / "data" / "nsmc_bpe_vocab_smoke.json"


def assert_same(tokenizer, texts):
    fast = FastEncoder(tokenizer)
    for text in texts:
        assert fast.encode(text) == tokenizer.encode(text), repr(text)


def test_edge_strings_smoke_vocab():
    assert_same(BPETokenizer().load(SMOKE_VOCAB), EDGE_STRINGS)


def test_edge_strings_tiny_trained_vocab():
    """반복 문자가 많은 말뭉치라 겹치는 pair와 merge의 merge가 생긴다."""
    tokenizer = BPETokenizer(vocab_size=300).train(
        "aaaaaaaa ㅋㅋㅋㅋㅋㅋㅋ 😀😀😀 이 영화는 정말 좋다 abababab " * 5)
    assert tokenizer.merges
    assert_same(tokenizer, EDGE_STRINGS + ["aaaaaaa", "ababab ㅋㅋㅋ 이 영화는"])


def test_real_lines_basic_vocab():
    vocab = ROOT / "data" / "nsmc_bpe_vocab_basic.json"
    files = [ROOT / "data" / "wiki_lm_val.txt", ROOT / "data" / "nsmc_lm_val.txt"]
    if not all(p.exists() for p in [vocab, *files]):
        pytest.skip("basic vocabulary 또는 val 텍스트가 없습니다")
    assert_same(BPETokenizer().load(vocab), sample_lines(files, 500))


def test_encode_subcommand_roundtrip(tmp_path):
    src = tmp_path / "in.txt"
    # 빈 줄/공백 줄은 제외, U+2028도 train_extra의 splitlines처럼 줄 경계다.
    text = "이 영화는 좋다\n\n   \naaaaa ㅋㅋㅋ 😀 둘째 줄\n끝"
    src.write_text(text, encoding="utf-8")
    tokenizer = BPETokenizer().load(SMOKE_VOCAB)
    want = [i for line in text.splitlines() if line.strip() for i in tokenizer.encode(line)]

    out = tmp_path / "sub" / "out.bin"
    base = ["encode", "--vocab", str(SMOKE_VOCAB), "--out", str(out), "--workers", "2"]
    assert main(base + [str(src)]) == 0
    assert np.fromfile(out, dtype=np.uint16).tolist() == want

    assert main(base + ["--repeat", "2", str(src), str(src)]) == 0
    assert np.fromfile(out, dtype=np.uint16).tolist() == (want + want) * 2
    assert not (tmp_path / "sub" / "out.bin.tmp").exists()


def test_encode_rejects_bad_input(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    out = tmp_path / "out.bin"
    base = ["encode", "--vocab", str(SMOKE_VOCAB), "--out", str(out)]
    for args in ([str(empty)], [str(tmp_path / "none.txt")], ["--repeat", "0", str(empty)]):
        with pytest.raises(SystemExit):
            main(base + args)
    assert not out.exists()


def test_encode_whitespace_only_leaves_no_tmp(tmp_path):
    ws = tmp_path / "ws.txt"
    ws.write_text("   \n\t\n", encoding="utf-8")
    out = tmp_path / "ws.bin"
    with pytest.raises(SystemExit):
        main(["encode", "--vocab", str(SMOKE_VOCAB), "--out", str(out), "--workers", "1", str(ws)])
    assert not out.exists()
    assert not (tmp_path / "ws.bin.tmp").exists()


def assert_same_training(corpus, vocab_size):
    want = BPETokenizer(vocab_size=vocab_size).train(corpus)
    got = train_fast(BPETokenizer(vocab_size=vocab_size), corpus)
    assert got.merges == want.merges, (corpus[:40], vocab_size)
    assert got.id_to_token == want.id_to_token
    assert got.token_to_id == want.token_to_id


@pytest.mark.parametrize("corpus", [
    "", "a", "aa", "aaa", "aaaaaaa", "a" * 64, "abababab", "abababa",
    "aaaabaaaabaaa aaaaaa ababaabab", "ㅋㅋㅋㅋㅋㅋㅋ ㅠㅠㅠ 😀😀😀😀😀" * 3,
])
def test_train_fast_overlapping_runs(corpus):
    # 263은 vocab_size에서 멈추고, 400은 pair가 먼저 바닥나는 크기
    for vocab_size in (263, 400):
        assert_same_training(corpus, vocab_size)


def test_train_fast_random_small_alphabet():
    """글자가 2~3종이면 동점과 겹침이 계속 생긴다."""
    rng = random.Random(0)
    for _ in range(300):
        alphabet = rng.choice(["ab", "abc"])
        assert_same_training("".join(rng.choices(alphabet, k=rng.randrange(80))), 300)


def test_train_fast_korean_text():
    path = ROOT / "data" / "nsmc_lm_train.txt"
    if not path.exists():
        pytest.skip("nsmc_lm_train.txt가 없습니다")
    text = path.read_text(encoding="utf-8")
    assert_same_training(text[:20_000], 600)
    assert_same_training(text[50_000:50_300], 2000)  # pair가 바닥날 때까지
