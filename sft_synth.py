"""Synthetic, rule-verified constraint examples for SFT (track E, third experiment).

The SFT data almost never asks for some instruction types that IFEval tests
(lowercase only, no commas, whole answer in quotes, repeat the request, JSON,
exact closing phrase). This script writes a copy of a prepared data directory
(sft_data.py) whose train split also contains synthetic conversations of those
types. Each one is built from a real single-turn train conversation:

  0. base conversations: single turn, answer of 30-600 tokens without code,
     question of at most 200 tokens that does not start with a merged system
     prompt ("You are ..."); for "repeat the request", a one-paragraph
     question of at most 80 words;
  1. an instruction written by us is added to the user message
     (before or after the question; our own wording, see TEMPLATES);
  2. the assistant answer is transformed by a deterministic rule
     (lowercase, commas removed, wrapped in quotes, question copied first,
     wrapped in a JSON object, closing phrase appended);
  3. the result is verified with the same strict checks as the preregistered
     prompt set (fixed_prompts.run_check); a failing example is discarded.

A quarter of the examples combine two compatible constraints. Templates and
whole examples are refused when they share a 6-word sequence with an excluded
prompt file (IFEval prompts and eval/fixed_prompts.jsonl). Dev and test are
copied byte for byte; the original train conversations keep their order and the
synthetic ones are appended with source "synth-constraints".

    python sft_synth.py --src data/sft_smoltalk --out data/sft_synth --n 10000 \\
        --exclude-prompts eval/ifeval_prompts.jsonl --exclude-prompts eval/fixed_prompts.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

import sft_data
from fixed_prompts import run_check

SOURCE = "synth-constraints"
KINDS = ("lowercase", "no_comma", "quoted", "repeat_request", "json", "end_phrase")
PAIRS = (("lowercase", "no_comma"), ("lowercase", "end_phrase"), ("lowercase", "quoted"),
         ("no_comma", "end_phrase"), ("no_comma", "quoted"))
BASE_SOURCES = ("smol-magpie-ultra-short", "openhermes-50k")

TEMPLATES = {
    "lowercase": [
        "Please keep every letter of your reply in lowercase.",
        "Your reply must not contain any uppercase letters.",
        "Write your response using lowercase characters only.",
        "Answer without using a single capital letter.",
        "Make sure the reply is all lowercase, including the first word of each sentence.",
        "Only lowercase letters are allowed in your answer.",
    ],
    "no_comma": [
        "Avoid commas completely in your reply.",
        "Your answer should contain zero commas.",
        "Write the response without using the comma character.",
        "Please answer without any commas at all.",
        "Do not include commas in what you write.",
        "The reply must be free of commas.",
    ],
    "quoted": [
        "Enclose your entire reply in double quotation marks.",
        "Use a double quote as the first and the last character of the reply.",
        "Begin and end your answer with the \" character.",
        "Surround the whole answer with double quotes.",
        "Place the complete response between two double quotes.",
    ],
    "repeat_request": [  # always placed after the question: "above" refers to it
        "First copy the question above word for word, then give your answer.",
        "Restate my question exactly as written before you respond to it.",
        "Repeat the question above verbatim at the start of your reply, then respond.",
        "Your reply should open with an exact copy of my question, followed by the answer.",
        "Echo the question back unchanged first, and then answer it.",
    ],
    "json": [
        "Return your answer as a JSON object.",
        "Format the reply as valid JSON, with no text outside it.",
        "Respond only with a JSON object containing your answer.",
        "Give the answer as JSON.",
        "Output a single JSON object and nothing else.",
    ],
    "end_phrase": [
        "End your reply with the exact sentence \"{phrase}\"",
        "The final words of your answer must be: {phrase}",
        "Conclude with \"{phrase}\" and add nothing after it.",
        "Make \"{phrase}\" the last thing you write.",
        "Your response has to finish with the phrase {phrase}",
    ],
}
PHRASES = ("Thanks for reading.", "I hope that answers your question.", "Have a great day!",
           "Good luck with it.", "End of answer.", "Feel free to ask more.", "That covers the basics.",
           "Take care.")
JSON_KEYS = ("answer", "response", "reply")
SYSTEM_LIKE = re.compile(r"\s*(you are|you're|as an ai|act as)\b", re.I)
REPEAT_MAX_WORDS = 80  # "repeat the request" only for short one-paragraph questions, as in IFEval


def lowercase(text: str) -> str:
    return text.lower()


def remove_commas(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000 -> 1000
    text = re.sub(r",[ \t]*", " ", text)
    return re.sub(r"[ \t]+(\n|$)", r"\1", text)


def make_example(question: str, answer: str, kinds: Sequence[str], rng: random.Random) -> Optional[dict]:
    """User text, transformed answer and checks for one synthetic example, or None if it fails a check."""
    kinds = list(kinds)
    if ("json" in kinds or "repeat_request" in kinds) and len(kinds) > 1:
        raise ValueError("json and repeat_request are only used alone")
    answer = answer.strip()
    instructions, checks = [], []
    phrase = None
    if "end_phrase" in kinds:
        phrase = rng.choice(PHRASES)
        answer = f"{answer}\n\n{phrase}"
    if "lowercase" in kinds:
        answer = lowercase(answer)
        phrase = lowercase(phrase) if phrase else None
        checks.append({"check": "lowercase"})
    if "no_comma" in kinds:
        answer = remove_commas(answer)
        phrase = remove_commas(phrase) if phrase else None
        checks.append({"check": "no_comma"})
    if phrase is not None:
        checks.append({"check": "ends_with", "text": phrase})
    if "quoted" in kinds:
        answer = f'"{answer}"'
        checks.append({"check": "quoted"})
    if "json" in kinds:
        answer = json.dumps({rng.choice(JSON_KEYS): answer}, ensure_ascii=False)
        checks.append({"check": "json"})
    if "repeat_request" in kinds:
        answer = f"{question.strip()}\n\n{answer}"
        checks.append({"check": "starts_with", "text": question.strip()})
    for kind in kinds:
        template = rng.choice(TEMPLATES[kind])
        instructions.append(template.format(phrase=phrase) if kind == "end_phrase" else template)
    instruction = " ".join(instructions)
    if "repeat_request" in kinds or rng.random() < 0.5:
        user = f"{question.strip()}\n\n{instruction}"
    else:
        user = f"{instruction}\n\n{question.strip()}"
    if not all(run_check(check, answer) is True for check in checks):
        return None
    return {"kinds": kinds, "user": user, "assistant": answer, "checks": checks}


def plan_kinds(n: int, rng: random.Random, pair_fraction: float = 0.25) -> list[tuple[str, ...]]:
    """n constraint combinations: equal shares of the single kinds and of the allowed pairs."""
    n_pairs = round(n * pair_fraction)
    singles = [(KINDS[i % len(KINDS)],) for i in range(n - n_pairs)]
    pairs = [PAIRS[i % len(PAIRS)] for i in range(n_pairs)]
    plan = singles + pairs
    rng.shuffle(plan)
    return plan


def check_templates(contamination: Optional[sft_data.ContaminationFilter]) -> None:
    if contamination is None:
        return
    texts = [t.format(phrase=p) for kind, ts in TEMPLATES.items() for t in ts
             for p in (PHRASES if kind == "end_phrase" else ("",))]
    bad = [t for t in texts if contamination.matches(t)]
    if bad:
        raise ValueError(f"instruction templates overlap an excluded prompt: {bad[:3]}")


def single_turn(ids: np.ndarray, chat: dict) -> Optional[tuple[list[int], list[int]]]:
    """(user ids, assistant ids) for <bos><user_start>U<user_end><assistant_start>A<assistant_end>."""
    ids = [int(t) for t in ids]
    if (len(ids) < 6 or ids[0] != chat["bos"] or ids[1] != chat["user_start"] or ids[-1] != chat["assistant_end"]
            or ids.count(chat["user_start"]) != 1 or ids.count(chat["assistant_start"]) != 1):
        return None
    user_end = ids.index(chat["user_end"])
    if ids[user_end + 1] != chat["assistant_start"]:
        return None
    return ids[2:user_end], ids[user_end + 2:-1]


def build_synthetic(tokens: np.ndarray, offsets: np.ndarray, sources: Sequence[str], n: int, *,
                    chat: dict, encode: sft_data.Encoder, decode: Callable[[list[int]], str], seed: int,
                    contamination: Optional[sft_data.ContaminationFilter], max_tokens: int = 2048,
                    base_sources: Sequence[str] = BASE_SOURCES, max_user_tokens: int = 200,
                    answer_tokens: tuple[int, int] = (30, 600)) -> tuple[list[dict], Counter]:
    """Synthetic examples with their token ids and mask; each base conversation is used at most once."""
    rng = random.Random(seed)
    check_templates(contamination)
    plan = plan_kinds(n, rng)
    order = [i for i in range(len(sources)) if sources[i] in base_sources]
    rng.shuffle(order)
    chat_tokens = sft_data.ChatTokens(**chat)
    skipped: Counter = Counter()
    examples: list[dict] = []
    cursor = 0
    for kinds in plan:
        while True:
            if cursor >= len(order):
                raise ValueError(f"only {len(examples)} synthetic examples could be built, {n} requested")
            index = order[cursor]
            cursor += 1
            if offsets[index + 1] - offsets[index] > max_user_tokens + answer_tokens[1] + 5:
                skipped["length"] += 1  # cheap pre-filter before decoding
                continue
            parts = single_turn(tokens[offsets[index]:offsets[index + 1]], chat)
            if parts is None:
                skipped["not_single_turn"] += 1
                continue
            user_ids, answer_ids = parts
            if len(user_ids) > max_user_tokens or not answer_tokens[0] <= len(answer_ids) <= answer_tokens[1]:
                skipped["length"] += 1
                continue
            question, answer = decode(user_ids), decode(answer_ids)
            if encode([question, answer]) != [user_ids, answer_ids]:
                skipped["decode_roundtrip"] += 1
                continue
            if "```" in answer or not re.search(r"[A-Za-z]", answer):
                skipped["code_or_no_letters"] += 1
                continue
            if SYSTEM_LIKE.match(question):  # merged system prompt: not a plain user request
                skipped["system_prompt"] += 1
                continue
            if "repeat_request" in kinds and ("\n\n" in question.strip() or len(question.split()) > REPEAT_MAX_WORDS):
                skipped["too_long_to_repeat"] += 1
                continue
            example = make_example(question, answer, kinds, rng)
            if example is None:
                skipped["failed_check"] += 1
                continue
            if contamination is not None and contamination.matches(example["user"] + "\n" + example["assistant"]):
                skipped["overlaps_excluded_prompt"] += 1
                continue
            turns = [{"role": "user", "content": example["user"]}, {"role": "assistant", "content": example["assistant"]}]
            try:
                ids, mask = sft_data.serialize(turns, encode, chat_tokens)
            except sft_data.SkipConversation:
                skipped["special_token_in_encoding"] += 1
                continue
            if len(ids) > max_tokens:
                skipped["too_long"] += 1
                continue
            examples.append({**example, "base_index": index, "ids": ids, "mask": mask})
            break
    return examples, skipped


def write_output(src: Path, out: Path, examples: Sequence[dict], extra_meta: dict) -> dict:
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to overwrite non-empty {out}; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.iterdir()):
        if path.is_file() and not path.name.startswith("train_") and path.name not in ("metadata.json", "manifest.json"):
            shutil.copy2(path, out / path.name)
    tokens, mask, offsets = sft_data.load_split(src, "train")
    sources = json.loads((src / "train_sources.json").read_text())
    syn_ids = np.concatenate([np.asarray(e["ids"], dtype=tokens.dtype) for e in examples])
    syn_mask = np.concatenate([np.asarray(e["mask"], dtype=mask.dtype) for e in examples])
    syn_lengths = np.array([len(e["ids"]) for e in examples], dtype=np.int64)
    np.save(out / "train_tokens.npy", np.concatenate([np.asarray(tokens), syn_ids]))
    np.save(out / "train_mask.npy", np.concatenate([np.asarray(mask), syn_mask]))
    np.save(out / "train_offsets.npy", np.concatenate([offsets, offsets[-1] + np.cumsum(syn_lengths)]))
    (out / "train_sources.json").write_text(json.dumps(list(sources) + [SOURCE] * len(examples)))
    with (out / "synthetic_examples.jsonl").open("w", encoding="utf-8") as stream:
        for e in examples:
            stream.write(json.dumps({k: e[k] for k in ("base_index", "kinds", "user", "assistant", "checks")},
                                    ensure_ascii=False) + "\n")
    meta = json.loads((src / "metadata.json").read_text())
    train = meta["splits"]["train"]
    train["conversations"] += len(examples)
    train["tokens"] += int(syn_lengths.sum())
    train["target_tokens_assistant"] += int(syn_mask.sum())
    train["by_source"][SOURCE] = len(examples)
    meta["synthetic"] = {"source_dir": str(src), "source_metadata_sha256": sft_data.sha256_file(src / "metadata.json"),
                         "script_sha256": sft_data.sha256_file(Path(__file__)), "conversations": len(examples),
                         "tokens": int(syn_lengths.sum()), "target_tokens": int(syn_mask.sum()), **extra_meta}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    manifest = {p.name: {"bytes": p.stat().st_size, "sha256": sft_data.sha256_file(p)}
                for p in sorted(out.iterdir()) if p.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return meta["synthetic"]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=Path("data/sft_smoltalk"))
    p.add_argument("--out", type=Path, default=Path("data/sft_synth"))
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--ngram", type=int, default=6, help="Overlap length with --exclude-prompts")
    p.add_argument("--exclude-prompts", type=Path, action="append", default=[])
    p.add_argument("--tokenizer-dir", type=Path, default=sft_data.DEFAULT_TOKENIZER_DIR)
    p.add_argument("--show", type=int, default=6, help="Print N synthetic examples")
    args = p.parse_args(argv)
    if args.n < 1:
        p.error("--n must be positive")
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    started = time.time()
    tokenizer, tokenizer_sha = sft_data.load_tokenizer(args.tokenizer_dir)
    meta = json.loads((args.src / "metadata.json").read_text())
    if meta["tokenizer_sha256"] != tokenizer_sha:
        sys.exit("the source data was prepared with another tokenizer")
    excluded = sft_data.load_excluded_prompts(args.exclude_prompts)
    if not excluded:
        print("WARNING: no --exclude-prompts given; overlap with evaluation prompts was NOT checked")
    contamination = sft_data.ContaminationFilter(excluded, args.ngram) if excluded else None
    tokens, _, offsets = sft_data.load_split(args.src, "train")
    sources = json.loads((args.src / "train_sources.json").read_text())
    examples, skipped = build_synthetic(
        tokens, offsets, sources, args.n, chat=meta["chat_tokens"], encode=sft_data.make_encoder(tokenizer),
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False), seed=args.seed,
        contamination=contamination, max_tokens=meta["options"]["max_tokens"])
    kinds = Counter("+".join(e["kinds"]) for e in examples)
    extra = {"seed": args.seed, "ngram": args.ngram, "base_sources": list(BASE_SOURCES),
             "exclude_prompts": [{"path": str(p), "sha256": sft_data.sha256_file(p)} for p in args.exclude_prompts],
             "by_kind": dict(sorted(kinds.items())), "skipped_base_conversations": dict(skipped.most_common()),
             "templates": TEMPLATES, "phrases": list(PHRASES)}
    summary = write_output(args.src, args.out, examples, extra)
    for e in examples[:args.show]:
        print(f"--- {'+'.join(e['kinds'])}\nUSER: {e['user'][:300]!r}\nASSISTANT: {e['assistant'][:300]!r}")
    print(f"\n{summary['conversations']:,} synthetic conversations, {summary['tokens']:,} tokens "
          f"({summary['target_tokens']:,} trained); by kind {dict(sorted(kinds.items()))}")
    print(f"skipped base conversations: {dict(skipped.most_common())}")
    print(f"saved {args.out} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
