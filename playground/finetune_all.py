# -*- coding: utf-8 -*-
"""
지금까지 실험한 사전 학습 설정마다 감성 분류(파인튜닝) 정확도 구하기 (CPU). src/ 는 건드리지 않음.

실행 (저장소 폴더에서, 가상환경 켠 상태):
    python playground/finetune_all.py                 # 전부 (이미 끝난 건 건너뜀)
    python playground/finetune_all.py --only lr1e-3 drop0.3
    python playground/finetune_all.py --table         # 표만 다시 출력

1) 사전 학습: 각 실험 스크립트와 똑같은 순서·seed로 다시 학습 → 가중치는 data/ckpts/{이름}.pth (state_dict)
   (실험 때는 체크포인트를 안 남겨서 다시 돌림. 마지막 val loss가 실험 기록과 같은지 같이 확인)
2) 파인튜닝: 노트북 감성 분류 셀(run_sentiment)과 같은 조건
   NSMC 감성 train 4,000개 · 3 에폭 · LR 5e-4 · batch 16 · 마지막 블록+final_norm+새 출력층만 학습, seed 42
3) 정확도: val 800개(노트북과 같음) + test 2,000개(더 안정적인 숫자)
결과: data/finetune/results.json (실험마다 바로 저장)
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "playground"))

CK = ROOT / "data" / "ckpts"
OUT = ROOT / "data" / "finetune"
SEED = 42
FT = {"n_train": 4000, "n_val": 800, "n_test": 2000, "epochs": 3, "lr": 5e-4, "batch": 16}
SOURCES = {"nsmc": "nsmc_lm_train.txt", "shop": "shopping_lm_train.txt", "steam": "steam_lm_train.txt"}


def E(name, group, lr=3e-4, epochs=12, emb=128, drop=0.1, order="att_ffn", data=None, save_at=None, ref=None):
    """data=None이면 nsmc 앞 10만 자 그대로(corpus[:100000]), 아니면 data_mix 방식 ["출처:글자수", ...]"""
    return dict(name=name, group=group, lr=lr, epochs=epochs, emb=emb, drop=drop, order=order,
                data=data, save_at=save_at or [epochs], ref=ref)


# 우선순위 순서 (짧은 것 먼저). 기준(base) = 축128·LR 3e-4·dropout 0.1·어텐션→FFN·영화 10만·12에폭
EXPS = [
    E("base", "기준", ref="sweep/lr0.0003.json"),
    E("lr1e-4", "학습률", lr=1e-4, ref="sweep/lr0.0001.json"),
    E("lr1e-3", "학습률", lr=1e-3, ref="sweep/lr0.001.json"),
    E("lr3e-3", "학습률·dropout0.1", lr=3e-3, ref="sweep/lr0.003.json"),
    E("drop0.0", "dropout", lr=3e-3, drop=0.0, ref="dropout/drop0.0.json"),
    E("drop0.2", "dropout", lr=3e-3, drop=0.2, ref="dropout/drop0.2.json"),
    E("drop0.3", "dropout", lr=3e-3, drop=0.3, ref="dropout/drop0.3.json"),
    E("ffn_att", "블록 순서", order="ffn_att", ref="block_order/ffn_att_lr0.0003.json"),
    E("parallel", "블록 순서", order="parallel", ref="block_order/parallel_lr0.0003.json"),
    E("macaron", "블록 순서", order="macaron", ref="block_order/macaron_lr0.0003.json"),
    E("macaron_half", "블록 순서", order="macaron_half", ref="block_order/macaron_half_lr0.0003.json"),
    E("emb64", "모델 크기", emb=64, epochs=36, save_at=[12, 36], ref="model_size/emb64_chars100000.json"),
    E("emb32", "모델 크기", emb=32, epochs=36, save_at=[12, 36], ref="model_size/emb32_chars100000.json"),
    E("mix_nsmc+shop", "데이터", data=["nsmc", "shop"], ref="data_mix/nsmc+shop.json"),
    E("mix_shop", "데이터", data=["shop"], ref="data_mix/shop.json"),
    E("mix_steam", "데이터", data=["steam"], ref="data_mix/steam.json"),
    E("mix_nsmc+shop+steam", "데이터", data=["nsmc", "shop", "steam"], ref="data_mix/nsmc+shop+steam.json"),
    E("mix_shop300k", "데이터", data=["shop:300000"], ref="data_mix/shop300k.json"),
    E("mix_steam300k", "데이터", data=["steam:300000"], ref="data_mix/steam300k.json"),
    E("mix_nsmc+shop300k+steam300k", "데이터", data=["nsmc", "shop:300000", "steam:300000"],
      ref="data_mix/nsmc+shop300k+steam300k.json"),
]


def head_lines(text, n):
    cut = text[:n]
    return cut[: cut.rfind("\n") + 1] if "\n" in cut else cut


def ckpt_name(e, ep):
    return e["name"] if ep == e["epochs"] and len(e["save_at"]) == 1 else f"{e['name']}_ep{ep}"


def pretrain(e, tok, raw, val_corpus):
    import torch
    from configs import LIGHT_CONFIG, LIGHT_TRAIN
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import calc_loss_loader, calc_loss_batch
    from utils import set_seed
    from block_order_sweep import FWD, add_macaron_parts

    cfg = dict(LIGHT_CONFIG, emb_dim=e["emb"], drop_rate=e["drop"])
    ctx = cfg["context_length"]
    if e["data"] is None:
        corpus = raw["nsmc"][:100_000]
    else:
        parts = []
        for item in e["data"]:
            src, _, n = item.partition(":")
            parts.append(head_lines(raw[src], int(n) if n else 100_000))
        corpus = "".join(parts)
    tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:10_000], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    set_seed(SEED)
    model = GPTModel(cfg)
    if e["order"] != "att_ffn":
        for blk in model.trf_blocks:
            if e["order"].startswith("macaron"):
                add_macaron_parts(blk, cfg["emb_dim"], e["order"])
            blk.forward = types.MethodType(FWD[e["order"]], blk)
    opt = torch.optim.AdamW(model.parameters(), lr=e["lr"], weight_decay=LIGHT_TRAIN["weight_decay"])

    def evaluate():   # 실험 스크립트와 똑같이 (train 로더를 돌려서 섞기 순서까지 동일하게)
        model.eval()
        with torch.no_grad():
            t = calc_loss_loader(tr, model, "cpu", num_batches=len(va))
            v = calc_loss_loader(va, model, "cpu")
        model.train()
        return t, v

    evaluate()
    import copy
    vals, snaps = {}, {}
    start = time.time()
    for ep in range(1, e["epochs"] + 1):
        for x, y in tr:
            opt.zero_grad()
            loss = calc_loss_batch(x, y, model, "cpu")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
            opt.step()
        t, v = evaluate()
        vals[ep] = v
        if ep in e["save_at"]:
            torch.save(model.state_dict(), CK / f"{ckpt_name(e, ep)}.pth")
            snaps[ep] = copy.deepcopy(model)   # 파인튜닝은 메모리에 있는 복사본으로
            print(f"  사전 학습 ep {ep} 저장 | val {v:.3f} | {time.time()-start:.0f}초")
    return vals, snaps


def finetune(backbone, tok):
    import torch
    from torch.utils.data import DataLoader
    from configs import LIGHT_CONFIG
    from finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                          train_classifier_simple, calc_accuracy_loader)
    from utils import set_seed

    ctx, pad = LIGHT_CONFIG["context_length"], tok.get_pad_id()
    rows = lambda f, n: load_sentiment_jsonl(ROOT / "data" / f, limit=n)
    set_seed(SEED)
    tr_dl = DataLoader(NSMCDataset(rows("nsmc_sentiment_train.jsonl", FT["n_train"]), tok, max_length=ctx,
                                   pad_token_id=pad), batch_size=FT["batch"], shuffle=True, drop_last=True)
    va_dl = DataLoader(NSMCDataset(rows("nsmc_sentiment_val.jsonl", FT["n_val"]), tok, max_length=ctx,
                                   pad_token_id=pad), batch_size=64, shuffle=False)
    te_dl = DataLoader(NSMCDataset(rows("nsmc_sentiment_test.jsonl", FT["n_test"]), tok, max_length=ctx,
                                   pad_token_id=pad), batch_size=64, shuffle=False)
    model = prepare_for_classification(backbone, num_classes=2)
    opt = torch.optim.AdamW(model.parameters(), lr=FT["lr"], weight_decay=0.1)
    train_classifier_simple(model, tr_dl, va_dl, opt, "cpu", num_epochs=FT["epochs"],
                            eval_freq=10**9, eval_iter=5, pad_token_id=pad)   # 중간 출력 생략
    return {"train_acc": calc_accuracy_loader(tr_dl, model, "cpu", pad_token_id=pad),
            "val_acc": calc_accuracy_loader(va_dl, model, "cpu", pad_token_id=pad),
            "test_acc": calc_accuracy_loader(te_dl, model, "cpu", pad_token_id=pad)}


def table(res):
    print("\n이름                          그룹               사전학습 val  실험기록 val  파인튜닝 val acc  test acc")
    for e in EXPS:
        for ep in e["save_at"]:
            k = ckpt_name(e, ep)
            if k in res:
                r = res[k]
                ref = f"{r['ref_val']:.3f}" if r.get("ref_val") is not None else "-"
                print(f"{k:<30}{e['group']:<18}{r['pretrain_val']:<14.3f}{ref:<14}"
                      f"{r['val_acc']*100:<18.1f}{r['test_acc']*100:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
    rf = OUT / "results.json"
    res = json.load(open(rf, encoding="utf-8")) if rf.exists() else {}
    if a.table:
        table(res); return

    import torch
    from bpe import BPETokenizer
    from configs import LIGHT_DATA
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    raw = {k: (ROOT / "data" / f).read_text(encoding="utf-8") for k, f in SOURCES.items()}
    val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")

    t_all = time.time()
    for e in EXPS:
        if a.only and e["name"] not in a.only:
            continue
        keys = [ckpt_name(e, ep) for ep in e["save_at"]]
        if all(k in res for k in keys):
            print(f"[건너뜀] {e['name']} (이미 결과 있음)"); continue
        print(f"\n===== {e['name']} ({e['group']}) | 경과 {(time.time()-t_all)/60:.1f}분 =====")
        vals, snaps = pretrain(e, tok, raw, val_corpus)
        ref = json.load(open(ROOT / "data" / e["ref"], encoding="utf-8")) if e["ref"] and (ROOT / "data" / e["ref"]).exists() else None
        for ep, k in zip(e["save_at"], keys):
            t0 = time.time()
            acc = finetune(snaps[ep], tok)
            ref_val = ref["val"][ref["epoch"].index(ep)] if ref and ep in ref["epoch"] else None
            res[k] = dict(group=e["group"], pretrain_epoch=ep, pretrain_val=vals[ep],
                          ref_val=ref_val, **acc)
            json.dump(res, open(rf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"  파인튜닝 {k}: val acc {acc['val_acc']*100:.1f}% | test acc {acc['test_acc']*100:.1f}% "
                  f"| {time.time()-t0:.0f}초")
    table(res)
    print(f"\n총 {(time.time()-t_all)/60:.1f}분")


if __name__ == "__main__":
    main()
