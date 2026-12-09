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

## 학습 진행

- 기록된 eval 수: 54 / 마지막 step 52742 (1,728M tokens)
- 학습 시간: 6.93 h (eval 기록 기준, resume 구간 합산)
- step 0 dev loss: 8.8688 -> best dev loss 3.6075 (step 52000)
- stop reason=epoch_cap step=52742 best_dev=3.6075

## 고정 val BPC

| 모델 | NSMC | 위키 | 전체 |
|---|---|---|---|
| basic 3M (10ep) | 4.6712 | 4.7886 | 4.7774 |
| plus 13M | 4.4499 | 3.9650 | 4.0114 |
| plus15 (같은 데이터) | 4.0522 | 3.0144 | 3.1136 |
| plus32 | 3.8509 | 2.7879 | 2.8896 |

## epoch별 고정 val BPC

| 모델 | epoch | NSMC | 위키 | 전체 |
|---|---|---|---|---|
| plus32 | 1 | 3.8509 | 2.7879 | 2.8896 |
| plus32 | 2 | 3.7809 | 2.7069 | 2.8096 |
| plus32 | 3 | 3.7452 | 2.6681 | 2.7711 |
| plus32 | 4 | 3.7207 | 2.6404 | 2.7437 |
| plus15 | 1 | 4.0522 | 3.0144 | 3.1136 |
| plus15 | 2 | 3.9701 | 2.9182 | 3.0188 |
| plus15 | 3 | 3.9249 | 2.8695 | 2.9704 |
| plus15 | 4 | 3.8946 | 2.8404 | 2.9412 |

## 파일

- `bench_gate_plus32.txt`: 빠른 encoder와 교재 encoder 출력 비교 (불일치 0건이어야 함)
- `chart_bpc.png`: 그래프
- `chart_corpus.png`: 그래프
- `chart_epochs.png`: 그래프
- `chart_lr_speed.png`: 그래프
- `chart_precision.png`: 그래프
- `chart_train_loss.png`: 그래프
- `chat_samples.txt`: tools/chat.py 생성 예시 (greedy, sampling)
- `encode_plus32.txt`: bin 파일별 token 수와 encode 시간
- `eval_bpc_basic_10ep.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_basic_3ep.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_basic_cpu30m.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus13m.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus15.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus15_ep2.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus15_ep3.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus15_ep4.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus32.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus32_ep2.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus32_ep3.txt`: tools/eval_bpc.py 출력 원문
- `eval_bpc_plus32_ep4.txt`: tools/eval_bpc.py 출력 원문
- `measurements.json`: 세션 중 측정값 (정밀도별 속도, fast BPE 속도, vocab probe 시간 등)
- `raw/ac7_resume_test.log`: 중단 후 --resume 테스트 로그
- `raw/corpus_manifest.json`: 코퍼스 출처별 행·문서·글자 수, val 제외 내역
- `raw/epochs/plus15_ep1.csv`: epoch별 train_plus32.py eval 기록
- `raw/epochs/plus15_ep2.csv`: epoch별 train_plus32.py eval 기록
- `raw/epochs/plus15_ep3.csv`: epoch별 train_plus32.py eval 기록
- `raw/epochs/plus15_ep4.csv`: epoch별 train_plus32.py eval 기록
- `raw/epochs/plus32_ep1.csv`: epoch별 train_plus32.py eval 기록
- `raw/epochs/plus32_ep2.csv`: epoch별 train_plus32.py eval 기록
- `raw/epochs/plus32_ep3.csv`: epoch별 train_plus32.py eval 기록
- `raw/epochs/plus32_ep4.csv`: epoch별 train_plus32.py eval 기록
- `raw/gpu_usage.csv`: 학습 중 1분마다 nvidia-smi 기록 (사용률, 메모리, 온도, 전력)
- `raw/train_log.csv`: train_plus32.py eval 기록 (loss, lr, 속도, 경과 시간)
- `raw/train_stdout.txt`: train_plus32.py 화면 출력 (총 step 계획, eval 줄)
- `raw/vocab_sample.json`: vocab 학습 표본 구성
- `raw/vocab_train.log`: vocab 6000 학습 로그
