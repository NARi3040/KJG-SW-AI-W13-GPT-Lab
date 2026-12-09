# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | 임동호 | 개인 브랜치 `lim_dev`에서 Day별 구현·커밋 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

- BPE 토크나이저가 글을 UTF-8 바이트 ID로 바꾼 뒤, 자주 붙어 나오는 쌍을 합쳐 토큰 ID 줄을 만듦 (어휘 300 / 1000 / 3000).
- 슬라이딩 윈도로 `max_length`씩 잘라 input과, 한 칸 민 target을 만듦. 창 하나에 자리마다 "다음 토큰 맞히기" 문제가 들어 있음.
- 토큰 임베딩과 위치 임베딩을 더한 x가 TransformerBlock을 N번 지남. 블록 안에서 causal multi-head attention이 앞 토큰 정보를 섞고, FFN이 토큰마다 정리하며, LayerNorm과 잔차 연결이 깊은 층의 학습을 안정시킴.
- final_norm → out_head로 자리마다 다음 토큰 점수(logits)를 만들고, 정답 토큰에 준 확률로 cross entropy loss를 계산해 역전파함.
- 사전 학습 후 out_head를 `emb_dim → 2`로 바꾸고 마지막 블록·final_norm·새 out_head만 학습해, 마지막 non-pad 위치의 logits로 긍정/부정을 분류함 (미세 튜닝).

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (6.43s, 로컬 터미널)
  - shape trace (SMOKE, batch 2, seq 8): tok_emb (2, 8, 64) → trf_blocks (2, 8, 64) → final_norm (2, 8, 64) → logits (2, 8, 300), 파라미터 140,160
  - 노트북 안의 `selfcheck()` 셀은 Windows cp949 디코딩 오류로 출력이 깨져서 터미널에서 실행함 (5장)
- 초기 loss와 `ln(vocab_size)` 비교: 5.861 vs 5.704 (Smoke, vocab 300)
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - Day 4: mask 적용 후 가중치 행렬의 대각선 위가 모두 0. 미래 토큰을 바꿔도 과거(0~2) 출력 동일 = True
  - Day 5: `causal_mask=True`는 상삼각이 0, `False`는 미래 위치에도 비율이 퍼짐. 미래 토큰 변경 시 과거(0~4) 출력 동일 = True
- tiny-batch overfit: 초기 loss 5.718 -> 최종 loss 0.0030 (200 step, batch (2, 8), lr 3e-3)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | 사전 학습 5천 자 + 분류 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch) | 사전 학습 10만 자 + 분류 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 (2 epoch) | 사전 학습 약 138만 자 (분류 미실행) | 8.156 → 6.759 | 8.162 → 6.805 |

- loss 변화는 첫 평가 → 마지막 평가 시점 (Smoke step 60, Light step 700, Basic step 600)
- Basic은 BPE 학습 1,802초, encode 568초가 걸림. 어휘는 `data/nsmc_bpe_vocab_basic.json`에 저장되어 다음부터 재사용

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 CPU (Windows, Python 3.12.10, torch 2.15.0+cpu, VS Code 노트북)
- loss curve: (이미지 첨부)

  ![Smoke loss](data/loss_smoke.png) ![Light loss](data/loss_light.png) ![Basic loss](data/loss_basic.png)

- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt `이 영화는`, greedy (Ep 2, step 600)
  - `이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. 정말 재미있다. ...`
  - Light greedy는 `이 영화는건는건는게 힘도 아이 없는건는건지가 ...`처럼 같은 조각이 반복됨. Basic에서 문장 형태가 더 자연스러워짐
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
  - Smoke: Smoke backbone, train 2,000 / val 500, max_length 32, 2 epoch, AdamW lr 5e-4, 학습 parameter 50,050 / 전체 121,090
  - Light: Light backbone (`data/light_ckpt.pth`), train 4,000 / val 800, max_length 64, 3 epoch, AdamW lr 5e-4, 학습 parameter 198,402 / 전체 532,482 (마지막 블록·final_norm·새 out_head)
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: val loss 0.732 → 0.699, 검증 정확도 49.69% (찍는 수준)
  - Light: train loss 0.797 → 0.480, val loss 0.848 → 0.712, 정확도 train 67.50% / val 56.25% (2 epoch에서 val 56.56%)
  - Light 예측 예시 5개 중 4개 맞음 (틀린 것: `개재미없다. 감독의 연출력의 한계` 정답 부정 → 예측 긍정)
  - 마지막 non-pad 위치 사용 시 패딩 길이가 달라도 결과 동일 = True, 교재의 `[:, -1, :]` = False

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `UnicodeDecodeError: 'cp949' codec can't decode byte 0xe2` | 노트북에서 `selfcheck(n)` 실행 | pytest 출력(UTF-8)을 읽는 스레드에서 디코딩 실패 | Windows 한글 환경 기본 인코딩(cp949)으로 subprocess 출력을 읽음 | 노트북 대신 터미널에서 `python tools/selfcheck.py --all` 실행 → 84 passed |
| `view size is not compatible with input tensor's size and stride` | (2, 4, 3, 5) transpose 후 `view(2, 4, 15)` | `is_contiguous() = False` | transpose는 메모리를 옮기지 않고 읽는 순서만 바꿈 | `contiguous()` 후 view → (2, 4, 15) 성공 |
| `prepare_for_classification`이 첫 parameter 하나만 얼리고 반환됨 | `prepare_for_classification(GPTModel(tiny))` | 학습 가능 집합이 {trf_blocks.1, final_norm, out_head}가 아님 | out_head 교체·return 줄이 첫 for문 안에 들여쓰기됨 | 들여쓰기 수정 후 `test_finetune` 11 passed |
| `model.blocks` 속성 없음 (실행 전 리뷰에서 발견) | `model.blocks[-1]` | GPTModel에는 `trf_blocks`만 있음 | Day 7에서 정한 속성 이름과 다름 | `model.trf_blocks[-1]`로 수정 |
| Basic BPE 학습이 끝나지 않음 (`KeyboardInterrupt`로 중단) | corpus 약 138만 자, vocab 3000 | 병합 1번마다 전체 ID 줄의 쌍을 다시 셈 × 약 2,740번 | 단순 BPE라 데이터·어휘가 커지면 오래 걸림 | 중단하지 않고 다시 실행 → 1,802초에 완료, 어휘 파일 저장 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 | Day별 지정 범위 (1~6장) | 노트북 핵심 질문을 보고 해당 절 읽기 | selfcheck 질문에 내 말로 답 작성 |
| AI (Claude) | 개념 설명: BPE, 슬라이딩 윈도, Q·K·V, √D, LayerNorm, 잔차, 역전파, 미세 튜닝·동결·패딩 | 교재·노트북을 읽고 헷갈린 부분만 질문 | 작은 tensor 예시와 노트북 셀 출력으로 확인, 공부노트에 정리 |
| AI (Claude) | TODO 구현 힌트(빈칸 방식)와 코드 리뷰 (들여쓰기, 속성 이름, `device` 맞추기, PEP 8 띄어쓰기) | 직접 코드를 작성한 뒤 리뷰 요청 | Day별 pytest 통과 확인 |
| AI (Claude) | 복습 퀴즈 출제와 selfcheck 답안 피드백 | 퀴즈를 먼저 풀고 틀린 문제만 질문 | 교재·코드로 정답 근거 재확인 |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
