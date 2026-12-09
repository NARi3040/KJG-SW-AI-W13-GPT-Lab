import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from sampling import filtered_probs
from sampling_compare import grid, rank, read_scores, repetition, tied

# log 확률이라 temperature=1의 softmax가 이 값 그대로입니다.
LOGITS = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()


@pytest.mark.parametrize("kwargs, expected", [
    ({}, [0.5, 0.3, 0.15, 0.05]),
    ({"temperature": 0.0}, [1, 0, 0, 0]),
    ({"top_k": 2}, [0.625, 0.375, 0, 0]),
    ({"top_p": 0.7}, [0.625, 0.375, 0, 0]),
    ({"top_p": 0.9}, [0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95, 0]),
    ({"top_p": 0.01}, [1, 0, 0, 0]),
    ({"temperature": 0.5, "top_k": 2}, [25 / 34, 9 / 34, 0, 0]),
])
def test_filtered_probs(kwargs, expected):
    assert filtered_probs(LOGITS, **kwargs).tolist() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("kwargs", [
    {"temperature": -1}, {"temperature": float("nan")}, {"top_k": 0}, {"top_p": 0}, {"top_p": 1.1},
])
def test_filtered_probs_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        filtered_probs(LOGITS, **kwargs)


def test_grid_and_rank():
    assert len(grid()) == 27
    scores = {"greedy": [10], "unset_t1.0": [10], "a": [3], "b": [9], "c": [5]}
    assert rank(scores) == ("b", "c")
    assert tied(scores, "b") == []
    assert tied({**scores, "d": [9]}, "b") == ["d"]


def test_repetition():
    assert repetition([1, 2, 3, 4]) == 0
    assert repetition([1, 1, 1, 1]) == 0.5


def test_read_scores_requires_every_id(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("id,fluency,coherence\n0,3,4\n")
    assert read_scores(path, 1) == {0: (3, 4)}
    with pytest.raises(SystemExit):
        read_scores(path, 2)
    path.write_text("id,fluency,coherence\n0,6,4\n")
    with pytest.raises(SystemExit):
        read_scores(path, 1)
