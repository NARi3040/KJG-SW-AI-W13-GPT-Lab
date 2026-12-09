"""
분류 파인튜닝 때 causal mask를 끄면(양방향 어텐션) 정확도가 어떻게 바뀌는지 비교.
사전학습 가중치는 그대로(causal로 학습된 것), 분류 학습·평가 단계에서만 마스크를 바꿈.

모드
  causal_last : 기존 그대로 (causal mask + 마지막 유효 토큰)        ← compare10 결과와 같아야 함
  causal_mean : causal mask 그대로 + 유효 토큰 평균 풀링 (풀링 효과만 따로 보기)
  bidir_last  : 마스크 없음(padding만 가림) + 마지막 유효 토큰
  bidir_mean  : 마스크 없음(padding만 가림) + 유효 토큰 평균 풀링

마스크를 끌 때 padding 토큰은 key에서 가림 (안 가리면 오른쪽 padding을 보게 되어 padding 길이에 따라 결과가 바뀜).
분류 조건은 compare_models.py와 동일 (4,000개·3에폭·LR 5e-4·seed 42·마지막 블록+final_norm+head 학습, test 2,000·hard 3,000).
model.py·attention.py·finetune.py는 수정하지 않고 실행 중에만 함수를 바꿔 끼움.

실행: python playground/mask_ablation.py --modes causal_last bidir_last bidir_mean --models light_default light_final light_data
결과: data/mask_ablation/<mode>/clf_*.pth, meta.json  /  표: python playground/mask_ablation.py --table
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "playground"))

import torch                      # noqa: E402
import attention                  # noqa: E402
import finetune                   # noqa: E402
import model as model_mod         # noqa: E402
_orig_last = finetune.last_token_logits   # compare_models가 평균 풀링으로 바꿔 끼우기 전의 원래 함수
import compare_models as cm       # noqa: E402

BASE = ROOT / "data" / "mask_ablation"
STATE = {"bidir": False, "ids": None, "pad": 0}

# ── 1) GPTModel.forward: 입력 토큰을 기억해 두었다가 어텐션에서 padding 위치를 알 수 있게 함
_orig_gpt_forward = model_mod.GPTModel.forward


def gpt_forward(self, in_idx):
    STATE["ids"] = in_idx
    return _orig_gpt_forward(self, in_idx)


# ── 2) MultiHeadAttention.forward: bidir이면 causal 대신 padding key만 가리는 마스크
def mha_forward(self, x, causal_mask=True, return_attention_weights=False):
    B, T, _ = x.shape
    H, D = self.num_heads, self.head_dim
    q = self.W_query(x).view(B, T, H, D).transpose(1, 2)
    k = self.W_key(x).view(B, T, H, D).transpose(1, 2)
    v = self.W_value(x).view(B, T, H, D).transpose(1, 2)
    if STATE["bidir"]:
        pad = STATE["ids"][:, :T] == STATE["pad"]           # (B, T) True = padding
        pad[:, 0] &= ~pad.all(1)                             # 전부 pad인 샘플은 0번 칸은 열어 둠 (NaN 방지)
        mask = pad[:, None, None, :]                         # (B, 1, 1, T) → key 방향으로만 가림
    else:
        mask = self.mask[:T, :T].bool() if causal_mask else None
    ctx, w = attention.scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.dropout)
    ctx = self.out_proj(ctx.transpose(1, 2).contiguous().view(B, T, H * D))
    return (ctx, w) if return_attention_weights else ctx


# ── 3) 평균 풀링: head가 선형이므로 위치별 logits 평균 = hidden 평균에 head 적용과 같음
def mean_logits(model, input_batch, pad_token_id=0):
    logits = model(input_batch)                              # (B, T, 2)
    m = (input_batch != pad_token_id).float()
    m[:, 0] = torch.where(m.sum(1) == 0, 1.0, m[:, 0])       # 전부 pad면 0번 위치 사용
    return (logits * m[..., None]).sum(1) / m.sum(1, keepdim=True)


def set_mode(mode):
    STATE["bidir"] = mode.startswith("bidir")
    finetune.last_token_logits = mean_logits if mode.endswith("mean") else _orig_last


model_mod.GPTModel.forward = gpt_forward
attention.MultiHeadAttention.forward = mha_forward

MODES = ["causal_last", "causal_mean", "bidir_last", "bidir_mean"]


def run(modes, models):
    for mode in modes:
        set_mode(mode)
        cm.OUT = BASE / mode
        cm.OUT.mkdir(parents=True, exist_ok=True)
        mp = cm.OUT / "meta.json"
        meta = json.load(open(mp, encoding="utf-8")) if mp.exists() else {}
        for name in models:
            kind = "light" if name.startswith("light") else "basic"
            STATE["pad"] = cm.tokenizer_for(kind).get_pad_id()
            print(f"===== {mode} | {cm.NAMES[name]} =====", flush=True)
            cm.prepare(name, None, meta)
            json.dump(meta, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def table(models):
    lines = ["| 모델 | 방식 | test 2,000 | hard 3,000 | 반전 | 부정어 | 반어법 |", "|---|---|---|---|---|---|---|"]
    label = {"causal_last": "마스크 있음 (기존)", "causal_mean": "마스크 있음 + 평균 풀링", "bidir_last": "마스크 없음 + 마지막 토큰", "bidir_mean": "마스크 없음 + 평균 풀링"}
    for name in models:
        for mode in MODES:
            mp = BASE / mode / "meta.json"
            m = json.load(open(mp, encoding="utf-8")).get(name) if mp.exists() else None
            if not m:
                continue
            ht = m["hard_by_type"]
            lines.append(f"| {cm.NAMES[name]} | {label[mode]} | {m['test_acc']*100:.1f}% | {m['hard_acc']*100:.1f}% | "
                         + " | ".join(f"{ht[t]*100:.1f}%" for t in cm.HARD_TYPES) + " |")
    txt = "\n".join(lines)
    (BASE / "table.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--models", nargs="+", default=["light_default", "light_final", "light_data"])
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if not a.table:
        run(a.modes, a.models)
    table(a.models)
