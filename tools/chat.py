# -*- coding: utf-8 -*-
"""학습한 checkpoint로 대화형 생성을 실행합니다.

사용:
    python tools/chat.py
    python tools/chat.py --ckpt data/extra_ckpt_10ep.pth --temperature 0.8 --top-k 20
    echo '이 영화는' | python tools/chat.py --max-new-tokens 60

주의: 이 모델은 다음 token을 이어 쓰는 사전 학습 모델입니다. 질문에 답하지 않고
프롬프트와 같은 문체(NSMC 리뷰)로 이어 씁니다. 명령은 /quit 입니다.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    from bpe import BPETokenizer
    from configs import BASIC_CONFIG, LIGHT_CONFIG, PLUS15_CONFIG, PLUS32_CONFIG, PLUS_CONFIG, SMOKE_CONFIG
    from model import GPTModel
    from train import generate, load_checkpoint, text_to_token_ids, token_ids_to_text
    from utils import get_device

    configs = {"smoke": SMOKE_CONFIG, "light": LIGHT_CONFIG,
               "basic": BASIC_CONFIG, "plus": PLUS_CONFIG,
               "plus32": PLUS32_CONFIG, "plus15": PLUS15_CONFIG}
    default_vocab = {"smoke": "data/nsmc_bpe_vocab_smoke.json",
                     "light": "data/nsmc_bpe_vocab_light.json",
                     "basic": "data/nsmc_bpe_vocab_basic.json",
                     "plus": "data/nsmc_bpe_vocab_basic.json",
                     "plus32": "data/bpe_vocab_plus32.json",
                     "plus15": "data/bpe_vocab_plus32.json"}

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=configs, default="basic")
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--ckpt", default="data/extra_ckpt_10ep.pth")
    ap.add_argument("--max-new-tokens", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    vocab_path = Path(args.vocab or default_vocab[args.config])
    ckpt_path = Path(args.ckpt)
    for path in (vocab_path, ckpt_path):
        if not path.exists():
            raise SystemExit(f"파일이 없습니다: {path}\n"
                             f"  tools/train_vocab.py와 tools/train_extra.py(plus32는 README의 plus32 절)를 먼저 실행하세요.")
    cfg = configs[args.config]
    tokenizer = BPETokenizer().load(vocab_path)
    if len(tokenizer.id_to_token) != cfg["vocab_size"]:
        raise SystemExit(f"vocabulary({len(tokenizer.id_to_token)})와 "
                         f"{args.config} config(vocab {cfg['vocab_size']})가 다릅니다.")
    device = get_device()
    model = GPTModel(cfg).to(device)
    load_checkpoint(model, None, ckpt_path, device)
    model.eval()
    print(f"device {device} | config {args.config} | ckpt {ckpt_path.name} | "
          f"temperature {args.temperature} top_k {args.top_k}")

    def reply(prompt):
        idx = text_to_token_ids(prompt, tokenizer).to(device)
        out = generate(model, idx, args.max_new_tokens, cfg["context_length"],
                       temperature=args.temperature, top_k=args.top_k,
                       eos_id=tokenizer.get_eos_id())
        return token_ids_to_text(out, tokenizer)

    if not sys.stdin.isatty():
        for line in sys.stdin:
            if line.strip():
                print(reply(line.strip()))
        return

    print("프롬프트를 입력하면 이어서 씁니다. 종료: /quit")
    while True:
        try:
            prompt = input("나> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt in {"", "/quit", "/exit"}:
            break
        print("모델>", reply(prompt))


if __name__ == "__main__":
    main()
