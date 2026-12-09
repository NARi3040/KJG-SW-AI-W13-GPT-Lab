# -*- coding: utf-8 -*-
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from eval_bpc import compute_bpc, eval_segment, iter_windows


class UniformLogitsModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        return torch.zeros(b, t, self.vocab_size, dtype=torch.float32, device=idx.device)


@pytest.mark.parametrize("n_tokens", [2, 5, 257, 1000])
@pytest.mark.parametrize("ctx", [4, 128])
def test_iter_windows_covers_all_targets_once(n_tokens, ctx):
    for stride in (max(1, ctx // 2), ctx):
        scored = []
        for begin, end, score_from in iter_windows(n_tokens, ctx, stride):
            assert 0 <= begin < end <= n_tokens - 1
            assert end - begin <= ctx
            assert 0 <= score_from < end - begin
            scored.extend(range(begin + 1 + score_from, end + 1))
        assert scored == list(range(1, n_tokens))


@pytest.mark.parametrize("n_tokens,vocab_size,chars", [
    (10, 17, 25),
    (257, 64, 400),
])
def test_uniform_logits_bpc_exact(n_tokens, vocab_size, chars):
    ids = [i % vocab_size for i in range(n_tokens)]
    model = UniformLogitsModel(vocab_size)
    res = eval_segment(ids, chars, model, torch.device("cpu"), ctx=32, stride=16, batch_size=4)
    expected_bpc = math.log2(vocab_size) * (n_tokens - 1) / chars
    assert res["tokens"] == n_tokens - 1
    assert abs(res["bpc"] - expected_bpc) < 1e-6


def test_validation_errors():
    with pytest.raises(ValueError):
        list(iter_windows(1, 4, 2))
    with pytest.raises(ValueError):
        compute_bpc(1.0, 0)


def test_load_config_basic_matches_course_config():
    import configs
    from eval_bpc import load_config
    assert load_config("basic") is configs.BASIC_CONFIG
    with pytest.raises(ValueError):
        load_config("nope")
