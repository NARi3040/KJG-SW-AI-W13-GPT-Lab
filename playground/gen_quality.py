# -*- coding: utf-8 -*-
"""
사전 학습 모델의 "다음 토큰이 자연스러운가" 평가 (파인튜닝 전 모델, CPU). src/ 는 건드리지 않음.
data/ckpts/*.pth (finetune_all.py가 저장한 사전 학습 가중치)를 불러와서:
  1) perplexity = e^(영화 val loss)  — 다음 토큰을 평균 몇 개 후보 중에서 헷갈리는지. 낮을수록 자연스러움
  2) 같은 시작 문장·같은 seed·같은 샘플링(temperature 0.8, top-k 50)으로 문장 생성 → 직접 읽어 비교
  3) distinct-1 / distinct-2 — 생성 문장 안에서 서로 다른 토큰(1개·2개 묶음) 비율. 낮으면 같은 말 반복
실행: python playground/gen_quality.py        결과: data/genqual/results.json, data/genqual/samples.txt
"""
import json, math, sys, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "playground"))
import torch
from bpe import BPETokenizer
from configs import LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA
from dataset import create_dataloader_v1
from model import GPTModel
from train import calc_loss_loader, generate, text_to_token_ids
from utils import set_seed
from block_order_sweep import FWD, add_macaron_parts
from finetune_all import EXPS, ckpt_name

PROMPTS = ["이 영화는", "배우 연기가", "스토리가", "솔직히"]
N_SAMPLES, NEW_TOK, TEMP, TOPK = 3, 30, 0.8, 50
OUT = ROOT / "data" / "genqual"

def build(e):
    cfg = dict(LIGHT_CONFIG, emb_dim=e["emb"], drop_rate=e["drop"])
    m = GPTModel(cfg)
    if e["order"] != "att_ffn":
        for blk in m.trf_blocks:
            if e["order"].startswith("macaron"):
                add_macaron_parts(blk, cfg["emb_dim"], e["order"])
            blk.forward = types.MethodType(FWD[e["order"]], blk)
    return m, cfg

def distinct(seqs, n):
    vals = []
    for s in seqs:
        grams = [tuple(s[i:i + n]) for i in range(len(s) - n + 1)]
        if grams: vals.append(len(set(grams)) / len(grams))
    return sum(vals) / len(vals) if vals else float("nan")

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    ctx = LIGHT_CONFIG["context_length"]
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    res, lines = {}, []
    for e in EXPS:
        for ep in e["save_at"]:
            k = ckpt_name(e, ep); p = ROOT / "data" / "ckpts" / f"{k}.pth"
            if not p.exists():
                print(f"[없음] {k}"); continue
            m, cfg = build(e); m.load_state_dict(torch.load(p)); m.eval()
            with torch.no_grad():
                vl = calc_loss_loader(va, m, "cpu")
            conts, texts = [], []
            for pr in PROMPTS:
                ids = text_to_token_ids(pr, tok)
                for s in range(N_SAMPLES):
                    set_seed(1000 + s)
                    out = generate(m, ids, NEW_TOK, cfg["context_length"], temperature=TEMP, top_k=TOPK)
                    new = out[0, ids.shape[1]:].tolist()
                    conts.append(new); texts.append(pr + tok.decode(new))
            r = {"group": e["group"], "val_loss": vl, "perplexity": math.exp(vl),
                 "distinct1": distinct(conts, 1), "distinct2": distinct(conts, 2), "samples": texts}
            res[k] = r
            lines.append(f"\n### {k} ({e['group']}) | ppl {r['perplexity']:.1f} | d1 {r['distinct1']:.3f} | d2 {r['distinct2']:.3f}")
            lines += ["  " + t.replace(chr(10), " / ") for t in texts]
            print(f"{k:<30} ppl {r['perplexity']:7.1f} | distinct-1 {r['distinct1']:.3f} | distinct-2 {r['distinct2']:.3f}")
            json.dump(res, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            (OUT / "samples.txt").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    main()
