# 과제 - mini GPT LLM 구현

PyTorch 기본 모듈로 작은 GPT 계열 언어 모델을 구현하며 대규모 언어 모델(LLM)의 기본 개념과 동작 원리를 이해하는 교육용 과제입니다.

목표는 자연스러운 문장 생성이나 분류 정확도 경쟁이 아닙니다. 다음 흐름을 코드와 실험으로 연결하고, 각 구성 요소가 왜 필요한지 설명하는 것이 목표입니다.

```text
text -> BPE token -> next-token Dataset -> embedding
     -> causal self-attention -> TransformerBlock x N -> logits -> loss / generation
     -> out_head 교체 -> 마지막 non-pad 위치 -> 감성 분류
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - GPT LLM 구현」을 먼저 읽으세요.

## 빠른 시작

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
pip install -r requirements.txt
python download_data.py

python tools/selfcheck.py --day 1
```

Day 1은 코드 없이 LLM과 GPT의 기본 개념을 공부하는 날입니다. TODO 구현은 Day 2의 BPE부터 시작합니다. 처음에는 전체 테스트가 실패하는 것이 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\gpt-lab-v2
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

모델 학습에는 GPU 런타임을 권장합니다. `gpt-lab.ipynb`를 Colab에서 열고 **런타임 -> 런타임 유형 변경**에서 GPU를 선택한 뒤 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/gpt-lab-v2`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_data.py`가 NSMC 원본을 내려받아 다음 파일을 `data/`에 만듭니다. 노트북은 파일이 없으면 자동으로 실행합니다. 생성된 데이터와 checkpoint는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

| 파일 | 용도 |
| --- | --- |
| `data/nsmc_lm_train.txt`, `data/nsmc_lm_val.txt` | next-token 사전 학습 텍스트 |
| `data/nsmc_sentiment_{train,val,test}.jsonl` | 감성 분류 데이터 |
| `data/nsmc_bpe_vocab_smoke.json`, `data/nsmc_bpe_vocab_light.json` | 제공 BPE vocabulary |

### 추가 데이터 (선택)

NSMC 외에 한국어 위키백과(CC BY-SA 4.0)를 더해 사전 학습을 확장할 수 있습니다. 내려받은 데이터와 캐시는 git에 올라가지 않습니다.

```bash
python tools/fetch_wiki.py --chars 3000000                      # data/wiki_lm_{train,val}.txt 생성
python tools/train_vocab.py --vocab-size 3000 --chars 1500000   # 위키 포함 Basic vocabulary
python tools/train_extra.py --config basic --chars 4000000 --epochs 3
```

`train_extra.py`는 `--config`에 맞는 vocabulary(기본 Light 1000)를 쓰고, encode한 token ID를 `data/extra_ids_*.npz`에 캐시합니다. `--config smoke|light|basic|plus`(plus는 실험용 13M 모델), `--batch-size`, `--lr`, `--eval-every`로 조정합니다.

#### plus32 (실험용 32M)

과제 baseline이 아닌 실험용 모델입니다. 31.5M parameter(vocab 6000, context 256, emb 512, head 8, layer 8)를 처음부터 학습합니다. `pyarrow`는 이 도구에만 필요하므로 `requirements.txt`에 넣지 않았습니다. NSMC 데이터와 `data/wiki_lm_{train,val}.txt`(`fetch_wiki.py`)를 먼저 준비합니다.

```bash
pip install pyarrow
HF=https://huggingface.co/datasets; P=resolve/refs%2Fconvert%2Fparquet
for i in 0000 0001 0002; do curl -L --fail --create-dirs -o data/raw/wiki-$i.parquet "$HF/wikimedia/wikipedia/$P/20231101.ko/train/$i.parquet"; done
curl -L --fail --create-dirs -o data/raw/namu-0000.parquet "$HF/heegyu/namuwiki-extracted/$P/default/train/0000.parquet"
python tools/fetch_corpus.py                    # data/plus32/ 생성
python tools/fetch_corpus.py --check-overlap    # val 텍스트가 train에 없는지 검사

D=data/plus32; V=data/bpe_vocab_plus32.json
# --fast: 교재 trainer와 결과가 같은 증분 trainer(5M 글자 약 30초, 교재 trainer는 2시간 이상)
python tools/train_vocab.py --fast --vocab-size 6000 --chars 5000000 --out $V \
    --sources $D/train_wiki.txt $D/train_namu.txt --nsmc $D/train_nsmc.txt --nsmc-share 0.10 --seed 42
python tools/fast_bpe.py --bench $V --lines 10000 --files $D/train_wiki.txt $D/train_namu.txt $D/train_nsmc.txt
# NSMC는 4번 나열해 4배로 넣습니다.
python tools/fast_bpe.py encode --vocab $V --out $D/train.bin $D/train_wiki.txt $D/train_namu.txt \
    $D/train_nsmc.txt $D/train_nsmc.txt $D/train_nsmc.txt $D/train_nsmc.txt
for s in wiki namu nsmc; do python tools/fast_bpe.py encode --vocab $V --out $D/dev_$s.bin $D/dev_$s.txt; done
for s in nsmc wiki; do python tools/fast_bpe.py encode --vocab $V --out $D/val_$s.bin data/${s}_lm_val.txt; done

# 백그라운드 학습. 중단했다면 같은 명령의 train_plus32.py 뒤에 --resume을 붙입니다.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python tools/train_plus32.py >> data/plus32_stdout.log 2>&1 &

# 학습이 끝난 뒤 평가와 생성
python tools/eval_bpc.py --config plus --ckpt data/plus_ckpt.pth --vocab data/nsmc_bpe_vocab_basic.json
python tools/eval_bpc.py --config plus32 --ckpt data/plus32_ckpt.pth --vocab $V
python tools/chat.py --config plus32 --ckpt data/plus32_ckpt.pth
```

데이터 출처와 라이선스:

- 한국어 위키백과 20231101 (HF `wikimedia/wikipedia`): CC BY-SA 4.0
- 나무위키 (HF `heegyu/namuwiki-extracted`): CC BY-NC-SA 2.0 KR. 비상업 조건이므로 수업 용도로만 씁니다.
- NSMC (네이버 영화 리뷰 감성 말뭉치)

비교 조건:

- 검증 텍스트(`nsmc_lm_val.txt`, `wiki_lm_val.txt`)는 고정하며 학습의 어떤 결정에도 쓰지 않습니다. best checkpoint는 dev loss로 고릅니다.
- vocabulary가 다르면 token당 loss를 비교할 수 없으므로 BPC(bits per character, 낮을수록 좋음)로 비교합니다.
- 위키 val 문서와, val의 줄(30자 이상)을 포함한 문서는 train에서 제외합니다. val과 같은 NSMC 리뷰도 제외합니다.

| 모델 | params | train tokens | BPC nsmc | BPC wiki | BPC total |
| --- | ---: | ---: | ---: | ---: | ---: |
| basic (10 epoch¹) | 2,954,112 | 2,434,640 × 10 | 4.671 | 4.789 | 4.777 |
| plus (13M) | 12,993,792 | 6,417,413 | 4.450 | 3.965 | 4.011 |
| plus32 (1 epoch) | 31,482,880 | 1,728,249,856 | 3.851 | 2.788 | 2.890 |
| plus15 (1 epoch) | 15,346,944 | 1,728,249,856 | 4.052 | 3.014 | 3.114 |
| plus15 (4 epoch) | 15,346,944 | 1,728,249,856 × 4 | 3.895 | 2.840 | 2.941 |
| plus32 (4 epoch) | 31,482,880 | 1,728,249,856 × 4 | 3.721 | 2.640 | 2.744 |

4 epoch 행은 epoch마다 `--continue-from ... --peak-lr 3e-4`로 lr을 다시 warmup해 이어 학습한 결과입니다. early stop이 걸린 구간(plus32 epoch 2, plus15 epoch 3)은 `--resume --no-early-stop`으로 끝까지 이었고, 그 뒤 epoch는 `--no-early-stop`으로 학습했습니다. epoch별 값과 그래프는 `reports/plus32/SUMMARY.md`, `reports/plus32/chart_epochs.png`에 있습니다.

¹ basic은 `data/extra_ckpt_10ep.pth`입니다. 10 epoch는 파일 이름 기준이며 학습 로그가 남아 있지 않습니다. 위키 val을 다시 만들기 전 데이터로 학습해, val 줄 1개가 train에 겹칩니다.

### 학습한 모델로 생성 (선택)

```bash
python tools/chat.py --ckpt data/extra_ckpt_10ep.pth
```

프롬프트를 이어서 씁니다(질문 응답이 아니라 continuation). `--temperature 0.0`은 greedy, `--top-k`로 후보를 제한합니다.

### temperature / top-k / top-p 비교 (선택, CPU 전용)

basic 모델을 CPU로 30분 학습하면서 step별 loss·grad norm·CPU/RAM, 주기별 loss·parameter 통계·다음 token 확률·attention을 `data/basic_cpu/`에 기록합니다. `psutil`과 위 `train_extra.py --config basic`이 만든 token cache가 필요합니다.

```bash
python tools/train_basic_cpu.py --minutes 30
python tools/sampling_compare.py generate   # reports/sampling/blind.txt: 설정을 가린 생성문 145개
# blind.txt를 읽고 reports/sampling/scores.csv에 id,fluency,coherence(각 1~5)를 적은 뒤
python tools/sampling_compare.py report     # reports/sampling/RESULTS.md와 그래프
```

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 2 | `src/bpe.py` | `get_pair_counts`, `merge_pair`, `BPETokenizer.train`의 병합 루프 |
| 3 | `src/dataset.py` | `GPTDatasetV1.__init__`의 슬라이딩 윈도 루프 |
| 4 | `src/attention_practice.py` | `scaled_dot_product_attention` (Day 5에서 재사용) |
| 5 | `src/attention.py` | `MultiHeadAttention.forward` |
| 6 | `src/model.py` | `LayerNorm.forward`, `FeedForward.__init__`의 `self.layers`, `TransformerBlock.forward` |
| 7 | `src/model.py` | `GPTModel.forward`, `generate_text_simple` |
| 7 | `src/train.py` | `calc_loss_batch` |
| 8 | `src/finetune.py` | `prepare_for_classification`, `last_token_logits` |

이름과 구조는 교재 코드(`GPTDatasetV1`, `MultiHeadAttention`, `GPTModel`, `train_model_simple`, `train_classifier_simple` 등)를 따릅니다. BPE의 특수 token·encode·decode·save·load, `create_dataloader_v1`, 각 모듈의 생성자, GELU, `train_model_simple`·평가·checkpoint·sampling(`src/train.py`), 감성 데이터셋과 `train_classifier_simple`(`src/finetune.py`), 실행 규모별 설정(`src/configs.py`)은 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

TODO의 docstring에는 입력·출력 shape, 지켜야 할 조건, 자주 하는 실수가 있습니다. 그것만으로 막히면 `HINTS.md`의 힌트를 1단계부터 하나씩 여세요. 몇 단계 힌트를 사용했는지 `REPORT.md`의 "참고와 AI 사용"에 기록합니다.

## Day별 진행

Day는 학습 순서를 구분하는 이름입니다. 현재 Day의 테스트와 개념 질문을 확인했다면 날짜를 기다리지 말고 다음 Day로 진행하세요.

각 Day의 TODO를 작성하기 전에 교재 『밑바닥부터 만들면서 배우는 LLM』의 해당 범위를 먼저 읽습니다. 읽을 범위와 교재와 다른 점은 과제 문서의 각 Day 절에 있습니다.

| Day | 주제 | 먼저 읽을 교재 | 확인 명령 |
| ---: | --- | --- | --- |
| 1 | LLM과 GPT 기본 개념 (코드 없음) | 1장 전체(1.1~1.8) | `python tools/selfcheck.py --day 1` |
| 2 | byte-level BPE | 2.1~2.5 | `python tools/selfcheck.py --day 2` |
| 3 | Next-token Dataset과 Embedding | 2.6~2.8 | `python tools/selfcheck.py --day 3` |
| 4 | Single-head Attention | 3.1~3.4, 3.5.1 | `python tools/selfcheck.py --day 4` |
| 5 | Causal Multi-Head Attention | 3.5.2~3.5.3, 3.6 | `python tools/selfcheck.py --day 5` |
| 6 | LayerNorm, FeedForward, TransformerBlock | 4.1~4.5 | `python tools/selfcheck.py --day 6` |
| 7 | GPTModel, loss, greedy generation, Smoke 실행 | 4.6~4.7, 5.1.1~5.1.3, 5.2, 5.4 | `python tools/selfcheck.py --day 7 --trace` |
| 8 | 감성 분류 head, Light 실행, 여건에 따른 Basic 확장 | 6.1~6.3, 6.5~6.7 | `python tools/selfcheck.py --day 8` |

Day 1의 교재 1장 읽기 안내와 참고 자료(영상, 인터랙티브 시각화, 한국어 자료)는 과제 문서 7.1절에 있습니다. 모든 Day를 마치면 `python tools/selfcheck.py --all`로 전체 테스트를 확인하고 `REPORT.md`를 완성합니다.

실행 규모는 Unit -> Smoke -> Light -> Basic 순서로 넓힙니다. 설정은 `src/configs.py`에 있으며, tokenizer와 모델의 vocabulary 크기가 같은지 `assert_vocab_match`로 확인합니다.

| 규모 | 데이터·설정 | 진행 기준 |
| --- | --- | --- |
| Smoke | 5천 자, vocab 300, context 32 | 반드시 실행 |
| Light | 10만 자, vocab 1000, context 64 | Smoke 통과 후 이어서 실행 |
| Basic | 사전 학습 텍스트 전체(약 140만 자), vocab 3000, context 128 | 여건이 허락하는 범위까지 실행 |

## AI 활용

AI는 개념 이해, PyTorch API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용할 수 있습니다. 받은 설명은 작은 tensor, 테스트, PyTorch 공식 동작 중 하나로 직접 검증하고 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

- 직접 구현 대상 TODO 완성과 전체 테스트 통과
- Smoke 실행 후 Light, 가능한 범위의 Basic 실행과 결과 기록
- BPE, embedding, causal self-attention, TransformerBlock, next-token loss, autoregressive generation, classification의 역할을 코드 없이 설명
- `REPORT.md`와 AI·참고 기록 작성

자연스러운 생성 결과, 높은 분류 정확도, 하이퍼파라미터 탐색 결과는 완료 기준이 아닙니다.
