# -*- coding: utf-8 -*-
"""
추가 한국어 리뷰(네이버 쇼핑 · Steam)를 과제 형식의 데이터셋으로 만듭니다.
출처: https://github.com/bab2min/corpus/tree/master/sentiment
형식은 download_data.py(NSMC)와 같게 맞춤
  - 사전 학습: 리뷰 한 줄씩, 줄바꿈으로 이은 txt (train / val)
  - 감성 분류: {"text": ..., "label": 0 또는 1} jsonl (train / val / test)
실행: python tools/prepare_extra_data.py <steam.txt> <naver_shopping.txt> [출력 폴더]
"""
import json
import random
import re
import sys
from pathlib import Path

SEED = 42
VAL_RATIO = 0.08
TEST_RATIO = 0.10


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


def read_rows(path, to_label):
    rows, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            head, text = line.rstrip("\n").split("\t", 1)
            text = clean_text(text)
            label = to_label(head.strip())
            if not text or label is None or text in seen:
                continue
            seen.add(text)
            rows.append({"text": text, "label": label})
    return rows


def steam_label(head):
    return int(head) if head in {"0", "1"} else None


def shopping_label(head):
    # 별점 4~5 = 긍정(1), 1~2 = 부정(0), 3점은 원본에서 이미 빠져 있음
    if head in {"4", "5"}:
        return 1
    if head in {"1", "2"}:
        return 0
    return None


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_text(path, rows):
    text = "\n".join(r["text"] for r in rows)
    Path(path).write_text(text, encoding="utf-8")
    return len(text)


def split(rows, seed):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_test = int(len(rows) * TEST_RATIO)
    n_val = int(len(rows) * VAL_RATIO)
    return rows[n_test + n_val:], rows[n_test:n_test + n_val], rows[:n_test]


def build(name, rows, out):
    train, val, test = split(rows, SEED)
    write_jsonl(out / f"{name}_sentiment_train.jsonl", train)
    write_jsonl(out / f"{name}_sentiment_val.jsonl", val)
    write_jsonl(out / f"{name}_sentiment_test.jsonl", test)
    # 분류 val/test 리뷰가 사전 학습 글에 섞이지 않도록 train 부분만 사전 학습에 씀 (NSMC와 같은 규칙)
    n_lm_val = max(1, int(len(train) * VAL_RATIO))
    c_tr = write_text(out / f"{name}_lm_train.txt", train[n_lm_val:])
    c_va = write_text(out / f"{name}_lm_val.txt", train[:n_lm_val])
    pos = sum(r["label"] for r in rows)
    print(f"[{name}] 리뷰 {len(rows):,}개 (긍정 {pos:,} / 부정 {len(rows) - pos:,})")
    print(f"  분류 train {len(train):,} / val {len(val):,} / test {len(test):,}")
    print(f"  사전 학습 train {c_tr:,}자 / val {c_va:,}자")
    return train[n_lm_val:], train[:n_lm_val]


def main():
    steam_path, shop_path = sys.argv[1], sys.argv[2]
    out = Path(sys.argv[3] if len(sys.argv) > 3 else "data/extra")
    out.mkdir(parents=True, exist_ok=True)

    steam_rows = read_rows(steam_path, steam_label)
    shop_rows = read_rows(shop_path, shopping_label)
    st_tr, st_va = build("steam", steam_rows, out)
    sh_tr, sh_va = build("shopping", shop_rows, out)

    # 검증은 NSMC(영화 리뷰)로만 할 때 쓰는 사전 학습 글: 두 데이터 리뷰 전부 (val/test 나누지 않음)
    all_rows = steam_rows + shop_rows
    random.Random(SEED).shuffle(all_rows)
    c_all = write_text(out / "extra_all_lm.txt", all_rows)
    print(f"[extra_all = steam + shopping 전부] 사전 학습 {len(all_rows):,}개 리뷰, {c_all:,}자")

    # 두 데이터를 섞은 사전 학습용 글 (NSMC 글에 이어 붙여 쓰는 용도)
    both_tr, both_va = st_tr + sh_tr, st_va + sh_va
    random.Random(SEED).shuffle(both_tr)
    random.Random(SEED).shuffle(both_va)
    c_tr = write_text(out / "extra_lm_train.txt", both_tr)
    c_va = write_text(out / "extra_lm_val.txt", both_va)
    print(f"[extra = steam + shopping] 사전 학습 train {c_tr:,}자 / val {c_va:,}자")


if __name__ == "__main__":
    main()
