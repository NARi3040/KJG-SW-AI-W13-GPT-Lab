# -*- coding: utf-8 -*-
"""한국어 위키백과 텍스트를 사전 학습용으로 내려받습니다.

출처: HuggingFace `wikimedia/wikipedia` 20231101.ko (CC BY-SA 4.0)
      https://huggingface.co/datasets/wikimedia/wikipedia

사용:
    python tools/fetch_wiki.py --chars 3000000
    python tools/fetch_wiki.py --chars 3000000 --force   # 다시 받기

결과: data/wiki_lm_train.txt, data/wiki_lm_val.txt (data/*.txt는 git에 올라가지 않습니다)
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = ("https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia"
       "&config=20231101.ko&split=train&offset={offset}&length=100")
TRAIN_PATH = ROOT / "data" / "wiki_lm_train.txt"
VAL_PATH = ROOT / "data" / "wiki_lm_val.txt"
MIN_ARTICLE = 200      # 너무 짧은 문서(목록, 넘겨주기)는 버립니다.
MAX_ARTICLE = 20_000   # 긴 문서 하나가 코퍼스를 독점하지 않게 자릅니다.


def clean(text):
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def fetch(target_chars, val_ratio):
    articles, total, offset = [], 0, 0
    while total < target_chars:
        url = API.format(offset=offset)
        with urllib.request.urlopen(url, timeout=60) as response:
            rows = json.loads(response.read())["rows"]
        if not rows:
            break
        for item in rows:
            text = clean(item["row"]["text"])[:MAX_ARTICLE]
            if len(text) < MIN_ARTICLE:
                continue
            articles.append(text)
            total += len(text) + 1
            if total >= target_chars:
                break
        offset += len(rows)
        print(f"  {len(articles):,}개 문서, {total:,}자", flush=True)

    split = max(1, int(len(articles) * (1 - val_ratio)))
    TRAIN_PATH.write_text("\n".join(articles[:split]), encoding="utf-8")
    VAL_PATH.write_text("\n".join(articles[split:]), encoding="utf-8")
    train_chars = sum(len(a) + 1 for a in articles[:split])
    print(f"저장: {TRAIN_PATH.name} {train_chars:,}자 / {VAL_PATH.name} {total - train_chars:,}자")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, default=3_000_000, help="목표 문자 수 (기본 300만)")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--force", action="store_true", help="이미 받은 파일도 다시 생성")
    args = ap.parse_args()

    if TRAIN_PATH.exists() and VAL_PATH.exists() and not args.force:
        print(f"이미 존재합니다: {TRAIN_PATH.name}, {VAL_PATH.name} (--force로 재생성)")
        return
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"한국어 위키백과에서 {args.chars:,}자를 받습니다 (CC BY-SA 4.0)")
    fetch(args.chars, args.val_ratio)


if __name__ == "__main__":
    main()
