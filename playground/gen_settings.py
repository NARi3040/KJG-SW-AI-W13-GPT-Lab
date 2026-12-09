# -*- coding: utf-8 -*-
"""
생성 설정(temperature·top-k·top-p) 비교 (CPU). 분류·val loss와는 무관, 이어쓰기 결과만 비교.
실행: python playground/gen_settings.py [--model light_final]     결과: data/compare10/gen_settings.md

지표
- 깨진 글자 %: 생성 글자 중 '�' 비율 (바이트 BPE가 한글 한 글자를 다 못 맞히면 깨짐)
- 반복률 %: 한 문장 안에서 이미 나온 토큰 2-gram이 다시 나온 비율 (높을수록 같은 말 반복)
- 다양성 %: 같은 앞부분에서 5번 생성했을 때 서로 다른 문장 비율 (greedy는 항상 1개라 20%)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models import NAMES, OUT, load_all, sample_ids  # noqa: E402

PROMPTS = ["이 영화는", "배우 연기가", "스토리가", "솔직히"]
N, NEW = 5, 30
SETTINGS = [("greedy", dict(temperature=0)),
            ("T 1.0 (제한 없음)", dict(temperature=1.0, top_k=0, top_p=1.0)),
            ("T 0.8 · top-k 5", dict(temperature=0.8, top_k=5)),
            ("T 0.8 · top-k 20", dict(temperature=0.8, top_k=20)),
            ("T 0.8 · top-k 50", dict(temperature=0.8, top_k=50)),
            ("T 0.8 · top-p 0.7", dict(temperature=0.8, top_k=0, top_p=0.7)),
            ("T 0.8 · top-p 0.9", dict(temperature=0.8, top_k=0, top_p=0.9)),
            ("T 0.8 · top-p 0.95", dict(temperature=0.8, top_k=0, top_p=0.95))]


def rep_rate(ids):
    grams = list(zip(ids, ids[1:]))
    return 1 - len(set(grams)) / max(len(grams), 1)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="light_final", choices=list(NAMES))
    a = ap.parse_args()
    _, tok, cfg, _, gen = load_all()[a.model]
    lines = [f"#### 생성 설정 비교 — {NAMES[a.model]} (앞부분 {len(PROMPTS)}개 × {N}번, {NEW}토큰)", "",
             "| 설정 | 깨진 글자 | 반복률 | 다양성 | 예시 (\"이 영화는\") |", "|---|---|---|---|---|"]
    for label, opt in SETTINGS:
        texts, reps, uniq = [], [], 0
        for pr in PROMPTS:
            ids0 = torch.tensor(tok.encode(pr)).unsqueeze(0)
            outs = []
            for s in range(N):
                torch.manual_seed(1000 + s)
                new = sample_ids(gen, ids0, cfg, NEW, **{"top_k": 0, "top_p": 1.0, **opt})[0, ids0.shape[1]:].tolist()
                outs.append(tok.decode(new)); reps.append(rep_rate(new))
            uniq += len(set(outs)); texts += outs
            if pr == PROMPTS[0]:
                ex = pr + outs[0].replace("\n", " ").replace("|", "/")
        chars = "".join(texts)
        broken = chars.count("�") / max(len(chars), 1)
        lines.append(f"| {label} | {broken*100:.1f}% | {sum(reps)/len(reps)*100:.1f}% | "
                     f"{uniq/(len(PROMPTS)*N)*100:.0f}% | {ex} |")
        print(lines[-1])
    (OUT / "gen_settings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
