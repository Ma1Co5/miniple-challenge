"""Chat with a MiniPLE checkpoint in the terminal (demo for track E).

Same chat template and greedy decoding as the evaluation (sft_eval.py), so what
you see here is what IFEval and the preregistered prompts measured. Works on
CUDA, Apple Silicon (mps) or plain CPU; on a laptop expect a few tokens per second.

    python chat.py                                   # best model: runs/sft_synth/final.pt
    python chat.py --checkpoint runs/sft_assistant/final.pt
    python chat.py --checkpoint baselines/50b/final_l3_mix.pt   # the base model, for comparison
    python chat.py --prompt "Write a haiku about rain, all in lowercase."   # one question, then exit

Inside the chat:  /reset  starts a new conversation,  /exit  (or Ctrl+D) quits,
Ctrl+C while the model is writing stops that answer (useful when it loops).
The model sees the whole conversation; long conversations are cut to the last
2,048 tokens, the context the model was trained with.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from sft_data import ChatTokens, load_tokenizer
from sft_eval import STOP_NAMES, load_model
from train import autocast_context, choose_device, choose_dtype

# Harmless on Apple Silicon (fp16 autocast with fp32 norm weights): hide it during the demo.
warnings.filterwarnings("ignore", message="Mismatch dtype between input and weight")


def user_turn_ids(text_ids: Sequence[int], chat: ChatTokens, first: bool) -> list[int]:
    """Template up to the point where the assistant starts writing (identical to training)."""
    start = [chat.bos] if first else []
    return [*start, chat.user_start, *text_ids, chat.user_end, chat.assistant_start]


@torch.inference_mode()
def reply(model, context: list[int], stops: set[int], max_new_tokens: int, device, dtype,
          on_token=None) -> tuple[list[int], str]:
    """Greedy decoding until a stop token (<|assistant_end|>, <|bos|>, <|user_start|>) or the budget."""
    ids, out = list(context), []
    window = model.cfg.max_seq_len
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-window:]], device=device)
        with autocast_context(device, dtype):
            hidden = model._decoder(x)
            logits = F.linear(hidden[:, -1], model.token_embedding.weight)
        token = int(logits.float().argmax(-1))
        if token in stops:
            return out, "stop"
        out.append(token)
        ids.append(token)
        if on_token:
            on_token(out)
    return out, "max_tokens"


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/sft_synth/final.pt"))
    p.add_argument("--prompt", default=None, help="Ask one question and exit")
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--tokenizer-dir", type=Path, default=Path("baselines/validation"))
    args = p.parse_args(argv)
    if not args.checkpoint.exists():
        sys.exit(f"Checkpoint not found: {args.checkpoint}")

    device = choose_device(args.device)
    dtype = choose_dtype("auto", device)
    print(f"Loading {args.checkpoint} on {device} ...", flush=True)
    model, info = load_model(args.checkpoint, device)
    tokenizer, _ = load_tokenizer(args.tokenizer_dir)
    chat = ChatTokens.from_tokenizer(tokenizer)
    stops = {getattr(chat, name) for name in STOP_NAMES}
    kind = "SFT" if info.get("sft") else "base model (no SFT: it will not answer like an assistant)"
    print(f"Ready: {kind}, greedy decoding, up to {args.max_new_tokens} new tokens per answer.")

    def decode(ids):
        return tokenizer.decode(list(ids), skip_special_tokens=False)

    def answer(question: str, context: list[int]) -> list[int]:
        text_ids = tokenizer.encode(question, add_special_tokens=False).ids
        context = context + user_turn_ids(text_ids, chat, first=not context)
        printed = [0]

        def stream(out):  # print only the new characters, as they are produced
            text = decode(out)
            if text.endswith("\ufffd"):  # half of a multi-byte character: wait for the next token
                return
            sys.stdout.write(text[printed[0]:])
            sys.stdout.flush()
            printed[0] = len(text)

        started = time.time()
        sys.stdout.write("\nMiniPLE: ")
        collected: list[int] = []

        def keep(out):
            collected[:] = out
            stream(out)
        try:
            out, why = reply(model, context, stops, args.max_new_tokens, device, dtype, keep)
        except KeyboardInterrupt:
            out, why = list(collected), "interrupted"
        seconds = time.time() - started
        note = {"stop": "", "interrupted": "  [interrupted with Ctrl+C]",
                "max_tokens": "  [stopped at the token limit: the model did not end its answer]"}[why]
        print(f"\n({len(out)} tokens, {len(out) / max(seconds, 1e-9):.1f} tokens/s){note}")
        return context + out + [chat.assistant_end]

    if args.prompt is not None:
        answer(args.prompt, [])
        return

    print("Type a message. /reset = new conversation, /exit = quit.")
    context: list[int] = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in {"/exit", "/quit"}:
            break
        if question == "/reset":
            context = []
            print("(new conversation)")
            continue
        context = answer(question, context)


if __name__ == "__main__":
    main()
