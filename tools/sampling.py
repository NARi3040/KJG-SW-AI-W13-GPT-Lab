# -*- coding: utf-8 -*-
"""temperature / top-k / top-p 샘플링. tools/train_basic_cpu.py, tools/sampling_compare.py가 씁니다."""
import math

import torch


def filtered_probs(logits, temperature=1.0, top_k=None, top_p=None):
    """마지막 위치 logits (vocab,) -> 샘플링에 쓰는 확률. temperature=0이면 greedy(one-hot).

    적용 순서는 temperature -> top-k -> top-p (Hugging Face와 같음).
    """
    if not (math.isfinite(temperature) and temperature >= 0):
        raise ValueError(f"temperature는 0 이상의 유한한 값이어야 합니다: {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k는 1 이상이어야 합니다: {top_k}")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError(f"top_p는 0보다 크고 1 이하여야 합니다: {top_p}")
    if not torch.isfinite(logits).all():
        raise ValueError("logits에 NaN/inf가 있습니다.")

    if temperature == 0:
        return torch.zeros_like(logits).scatter_(0, logits.argmax().view(1), 1.0)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if top_p is not None:
        ordered, index = torch.sort(probs, descending=True)
        # 앞선 token들의 누적 확률이 top_p에 닿으면 버립니다. 1등은 항상 남습니다.
        drop = ordered.cumsum(0) - ordered >= top_p
        probs = probs.scatter(0, index[drop], 0.0)
        probs = probs / probs.sum()
    return probs


@torch.no_grad()
def sample_ids(model, ids, max_new_tokens, context_size, seed, eos_id=None, **sampling):
    """ids (list[int]) 뒤에 생성한 token ID만 돌려줍니다. model은 eval 상태여야 합니다."""
    rng = torch.Generator().manual_seed(seed)
    ids, start = list(ids), len(ids)
    for _ in range(max_new_tokens):
        logits = model(torch.tensor([ids[-context_size:]]))[0, -1]
        next_id = torch.multinomial(filtered_probs(logits, **sampling), 1, generator=rng).item()
        if next_id == eos_id:
            break
        ids.append(next_id)
    return ids[start:]
