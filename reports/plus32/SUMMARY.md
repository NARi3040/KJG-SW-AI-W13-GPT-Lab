# plus32 학습 데이터 요약

`python tools/collect_plus32_report.py`가 자동으로 만듭니다. 손으로 고치지 않습니다.

## 모델

| 모델 | 파라미터 |
|---|---|
| plus 13M | 12,993,792 |
| plus32 | 31,482,880 (vocab 6000, ctx 256, emb 512, 8 layers, 8 heads) |

## 코퍼스

| 출처 | 원본 행 | train 문서 | train 글자 | dev 글자 | val 때문에 제외 |
|---|---|---|---|---|---|
| wiki | 647,897 | 461,109 | 569,408,535 | 587,167 | 401 |
| namu | 565,293 | 523,263 | 2,605,115,384 | 999,863 | 7 |
| nsmc | 137,996 | 131,073 | 4,638,506 | 96,032 | 4,273 |

## 고정 val BPC

| 모델 | NSMC | 위키 | 전체 |
|---|---|---|---|
| plus 13M | 4.4499 | 3.9650 | 4.0114 |

## 파일

- `bench_gate_plus32.txt`: 빠른 encoder와 교재 encoder 출력 비교 (불일치 0건이어야 함)
- `chart_bpc.png`: 그래프
- `chart_corpus.png`: 그래프
- `chart_precision.png`: 그래프
- `encode_plus32.txt`: bin 파일별 token 수와 encode 시간
- `eval_bpc_plus13m.txt`: tools/eval_bpc.py 출력 원문
- `measurements.json`: 세션 중 측정값 (정밀도별 속도, fast BPE 속도, vocab probe 시간 등)
- `raw/ac7_resume_test.log`: 중단 후 --resume 테스트 로그
- `raw/corpus_manifest.json`: 코퍼스 출처별 행·문서·글자 수, val 제외 내역
- `raw/vocab_sample.json`: vocab 학습 표본 구성
