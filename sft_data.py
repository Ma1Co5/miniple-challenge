"""Prepare Smol-SmolTalk conversations for supervised fine-tuning (track E).

What this script does, in order:
  1. Downloads HuggingFaceTB/smol-smoltalk at a pinned revision.
  2. Cleans each conversation: system prompt policy, alternating user/assistant
     turns, no empty messages, no literal special-token text.
  3. Serializes it in the nanochat chat format of the frozen tokenizer:

       <|bos|><|user_start|> user text <|user_end|><|assistant_start|> answer <|assistant_end|> ...

  4. Builds the loss mask: 1 only on assistant answer tokens and on
     <|assistant_end|> (the model must learn to stop), 0 everywhere else.
  5. Splits by conversation: the dataset's own test split becomes our dev and
     test sets; exact duplicates (after text normalization) of any dev/test
     conversation or first prompt are removed from train.
  6. Optionally removes conversations that overlap evaluation prompts
     (for example IFEval) by 13-word n-grams.
  7. Saves token ids, masks and offsets as .npy files plus metadata.json.

Mask convention used everywhere in this project:
    mask[i] == 1  means  ids[i] is a training target, predicted from ids[:i].
    Training pairs are  x = ids[:-1],  y = ids[1:],  y_mask = mask[1:].

The prepared data always stores the assistant-only mask. The "all tokens"
ablation is derived at training time with target_mask(mask, "all"), so both
experimental arms read exactly the same conversations.

Examples:
    # quick test on a few thousand rows (fine on a laptop)
    python sft_data.py --out-dir data/sft_test --max-source-rows 5000 --inspect 2

    # full preparation, pinned revision, IFEval prompts excluded
    python sft_data.py --out-dir data/sft_smoltalk --revision <sha> \\
        --exclude-prompts eval/ifeval_prompts.jsonl

    # look at saved conversations, token by token
    python sft_data.py --inspect-only --out-dir data/sft_smoltalk --split train --inspect 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

DATASET_REPO = "HuggingFaceTB/smol-smoltalk"
FORMAT_VERSION = 1
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TOKENIZER_DIR = Path("baselines/validation")
SPLITS = ("train", "dev", "test")

BOS = "<|bos|>"
USER_START = "<|user_start|>"
USER_END = "<|user_end|>"
ASSISTANT_START = "<|assistant_start|>"
ASSISTANT_END = "<|assistant_end|>"
# Every special token of the frozen tokenizer. Message text containing any of
# these strings is rejected: the tokenizer would turn it into a real control token.
SPECIAL_TOKEN_TEXTS = (
    BOS, USER_START, USER_END, ASSISTANT_START, ASSISTANT_END,
    "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>",
)

Encoder = Callable[[Sequence[str]], list[list[int]]]


class SkipConversation(Exception):
    """A conversation that cannot be used; `reason` is counted in metadata."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ChatTokens:
    bos: int
    user_start: int
    user_end: int
    assistant_start: int
    assistant_end: int

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "ChatTokens":
        ids = {}
        for name, text in (("bos", BOS), ("user_start", USER_START), ("user_end", USER_END),
                           ("assistant_start", ASSISTANT_START), ("assistant_end", ASSISTANT_END)):
            token_id = tokenizer.token_to_id(text)
            if token_id is None:
                raise RuntimeError(f"Tokenizer has no special token {text!r}")
            ids[name] = token_id
        return cls(**ids)

    def as_set(self) -> set[int]:
        return {self.bos, self.user_start, self.user_end, self.assistant_start, self.assistant_end}


# --------------------------------------------------------------------------- cleaning

def normalize_messages(messages: Iterable[dict], system_policy: str = "merge") -> tuple[list[dict], str]:
    """Return (turns, first_user_text) or raise SkipConversation.

    turns alternate user/assistant, start with user and end with assistant.
    system_policy: merge = prepend system text to the first user message;
                   drop  = discard system text;
                   skip  = discard the whole conversation if it has a system prompt.
    first_user_text is the original first user message (before any merge),
    used for duplicate detection.
    """
    if system_policy not in {"merge", "drop", "skip"}:
        raise ValueError("system_policy must be merge, drop or skip")
    msgs = list(messages)
    if not msgs:
        raise SkipConversation("empty")
    system_texts = []
    while msgs and msgs[0].get("role") == "system":
        system_texts.append(msgs.pop(0).get("content") or "")
    turns = []
    for message in msgs:
        role, content = message.get("role"), message.get("content")
        if role == "system":
            raise SkipConversation("system_not_first")
        if role not in {"user", "assistant"}:
            raise SkipConversation("unknown_role")
        if not isinstance(content, str) or not content.strip():
            raise SkipConversation("empty_message")
        turns.append({"role": role, "content": content})
    if not turns or turns[0]["role"] != "user":
        raise SkipConversation("does_not_start_with_user")
    for previous, current in zip(turns, turns[1:]):
        if previous["role"] == current["role"]:
            raise SkipConversation("roles_not_alternating")
    if turns[-1]["role"] != "assistant":
        raise SkipConversation("does_not_end_with_assistant")
    for text in [*system_texts, *(turn["content"] for turn in turns)]:
        if any(special in text for special in SPECIAL_TOKEN_TEXTS):
            raise SkipConversation("contains_special_token_text")

    first_user_text = turns[0]["content"]
    system = "\n\n".join(text.strip() for text in system_texts if text.strip())
    if system:
        if system_policy == "skip":
            raise SkipConversation("has_system_prompt")
        if system_policy == "merge":
            turns[0] = {"role": "user", "content": f"{system}\n\n{turns[0]['content']}"}
    return turns, first_user_text


# --------------------------------------------------------------------------- serialization

def serialize(turns: Sequence[dict], encode: Encoder, chat: ChatTokens) -> tuple[list[int], list[int]]:
    """Token ids and assistant-only target mask for one cleaned conversation.

    The mask is 1 on the answer tokens and on <|assistant_end|>, and 0 on
    <|bos|>, every user token, <|user_start|>, <|user_end|> and
    <|assistant_start|> (at inference we write <|assistant_start|> ourselves).
    """
    encoded = encode([turn["content"] for turn in turns])
    specials = chat.as_set()
    ids, mask = [chat.bos], [0]
    for turn, tokens in zip(turns, encoded):
        if any(token in specials for token in tokens):
            raise SkipConversation("special_token_in_encoding")
        if turn["role"] == "user":
            ids += [chat.user_start, *tokens, chat.user_end]
            mask += [0] * (len(tokens) + 2)
        else:
            ids += [chat.assistant_start, *tokens, chat.assistant_end]
            mask += [0] + [1] * (len(tokens) + 1)
    return ids, mask


def target_mask(mask: np.ndarray, loss_on: str = "assistant") -> np.ndarray:
    """Mask actually used for training. "all" trains on every token except the
    first <|bos|> (nothing predicts it); "assistant" returns the stored mask."""
    if loss_on == "assistant":
        return mask
    if loss_on == "all":
        result = np.ones_like(mask)
        result[0] = 0
        return result
    raise ValueError("loss_on must be 'assistant' or 'all'")


def shift_for_training(ids: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inputs, next-token targets and target mask: x = ids[:-1], y = ids[1:], m = mask[1:]."""
    if len(ids) != len(mask) or len(ids) < 2:
        raise ValueError("ids and mask must have the same length >= 2")
    return ids[:-1], ids[1:], mask[1:]


# --------------------------------------------------------------------------- duplicates and contamination

def normalize_text(text: str) -> str:
    """Lowercase words only: robust to spacing, punctuation and case changes."""
    return " ".join(re.findall(r"\w+", text.lower()))


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def conversation_key(turns: Sequence[dict]) -> str:
    return _digest("\n".join(f"{t['role']}:{normalize_text(t['content'])}" for t in turns))


def prompt_key(first_user_text: str) -> str:
    return _digest(normalize_text(first_user_text))


class ContaminationFilter:
    """Flags text sharing an n-word sequence with any excluded evaluation prompt.

    Prompts shorter than n words are matched by normalized substring instead.
    """

    def __init__(self, prompts: Iterable[str], n: int = 13):
        if n < 1:
            raise ValueError("n must be positive")
        self.n = n
        self.grams: set[str] = set()
        self.short: list[str] = []
        self.count = 0
        for prompt in prompts:
            words = normalize_text(prompt).split()
            if not words:
                continue
            self.count += 1
            if len(words) < n:
                self.short.append(" ".join(words))
            else:
                self.grams.update(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))

    def matches(self, text: str) -> bool:
        words = normalize_text(text).split()
        if self.grams and any(" ".join(words[i:i + self.n]) in self.grams
                              for i in range(len(words) - self.n + 1)):
            return True
        if self.short:
            padded = f" {' '.join(words)} "
            return any(f" {prompt} " in padded for prompt in self.short)
        return False


def load_excluded_prompts(paths: Sequence[Path]) -> list[str]:
    """Read prompts from JSONL files (field "prompt" or "text") or plain text (one per line)."""
    prompts = []
    for path in paths:
        for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            if path.suffix == ".jsonl":
                record = json.loads(line)
                text = record.get("prompt", record.get("text"))
                if not isinstance(text, str):
                    raise ValueError(f"{path}:{line_number} has no string 'prompt' or 'text' field")
                prompts.append(text)
            else:
                prompts.append(line)
    return prompts


# --------------------------------------------------------------------------- processing

@dataclass
class Example:
    ids: np.ndarray
    mask: np.ndarray
    source: str
    turns: list[dict]
    prompt_key: str


class SplitBuilder:
    """Cleans, filters, deduplicates and tokenizes the rows of one split."""

    def __init__(self, name: str, encode: Encoder, chat: ChatTokens, *, system_policy: str,
                 max_tokens: int, contamination: Optional[ContaminationFilter],
                 blocked_conversations: set[str], blocked_prompts: set[str]):
        self.name = name
        self.encode = encode
        self.chat = chat
        self.system_policy = system_policy
        self.max_tokens = max_tokens
        self.contamination = contamination
        self.blocked_conversations = blocked_conversations
        self.blocked_prompts = blocked_prompts
        self.seen_conversations: set[str] = set()
        self.prompt_keys: set[str] = set()
        self.examples: list[Example] = []
        self.skipped: Counter = Counter()
        self.rows = 0

    def add_batch(self, rows: Sequence[dict]) -> None:
        pending = []
        for row in rows:
            self.rows += 1
            try:
                turns, first_user = normalize_messages(row["messages"], self.system_policy)
            except SkipConversation as skip:
                self.skipped[skip.reason] += 1
                continue
            conv_key, p_key = conversation_key(turns), prompt_key(first_user)
            if conv_key in self.seen_conversations:
                self.skipped["duplicate_within_split"] += 1
                continue
            if conv_key in self.blocked_conversations or p_key in self.blocked_prompts:
                self.skipped["overlaps_held_out_split"] += 1
                continue
            if self.contamination is not None and any(
                    self.contamination.matches(t["content"]) for t in turns if t["role"] == "user"):
                self.skipped["overlaps_excluded_prompts"] += 1
                continue
            self.seen_conversations.add(conv_key)
            pending.append((turns, p_key, str(row.get("source", "unknown"))))

        # Tokenize every message of the batch in one call (much faster).
        texts = [turn["content"] for turns, _, _ in pending for turn in turns]
        encoded = iter(self.encode(texts)) if texts else iter(())
        for turns, p_key, source in pending:
            chunk = [next(encoded) for _ in turns]
            try:
                ids, mask = serialize(turns, lambda _texts, c=chunk: c, self.chat)
            except SkipConversation as skip:
                self.skipped[skip.reason] += 1
                continue
            if len(ids) - 1 > self.max_tokens:
                self.skipped["too_long"] += 1
                continue
            self.prompt_keys.add(p_key)
            self.examples.append(Example(np.asarray(ids, dtype=np.uint16),
                                         np.asarray(mask, dtype=np.uint8), source, turns, p_key))


def save_split(out_dir: Path, name: str, examples: Sequence[Example], *, keep_text: bool) -> dict:
    lengths = np.array([len(e.ids) for e in examples], dtype=np.int64)
    offsets = np.zeros(len(examples) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    tokens = np.concatenate([e.ids for e in examples]) if examples else np.zeros(0, np.uint16)
    masks = np.concatenate([e.mask for e in examples]) if examples else np.zeros(0, np.uint8)
    np.save(out_dir / f"{name}_tokens.npy", tokens)
    np.save(out_dir / f"{name}_mask.npy", masks)
    np.save(out_dir / f"{name}_offsets.npy", offsets)
    (out_dir / f"{name}_sources.json").write_text(json.dumps([e.source for e in examples]))
    if keep_text:
        with (out_dir / f"{name}_conversations.jsonl").open("w", encoding="utf-8") as stream:
            for example in examples:
                stream.write(json.dumps({"source": example.source, "messages": example.turns},
                                        ensure_ascii=False) + "\n")
    return {
        "conversations": len(examples),
        "tokens": int(lengths.sum()),
        "target_tokens_assistant": int(masks.sum()),
        "max_tokens": int(lengths.max()) if len(lengths) else 0,
        "mean_tokens": float(lengths.mean()) if len(lengths) else 0.0,
        "by_source": dict(Counter(e.source for e in examples).most_common()),
    }


def load_split(out_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tokens, mask, offsets): conversation i is tokens[offsets[i]:offsets[i+1]]."""
    tokens = np.load(Path(out_dir) / f"{name}_tokens.npy", mmap_mode="r")
    mask = np.load(Path(out_dir) / f"{name}_mask.npy", mmap_mode="r")
    offsets = np.load(Path(out_dir) / f"{name}_offsets.npy")
    if len(tokens) != len(mask) or offsets[-1] != len(tokens):
        raise ValueError(f"Inconsistent arrays for split {name!r} in {out_dir}")
    return tokens, mask, offsets


def render(ids: Sequence[int], mask: Sequence[int], decode: Callable[[list[int]], str]) -> str:
    """Readable view: groups of consecutive tokens with the same mask value."""
    lines, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or mask[i] != mask[start]:
            label = "LOSS   " if mask[start] else "no loss"
            lines.append(f"  [{label}] {decode(list(ids[start:i]))!r}")
            start = i
    return "\n".join(lines)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- real tokenizer / dataset

def load_tokenizer(tokenizer_dir: Path):
    from tokenizers import Tokenizer  # imported here so the tests need no third-party package
    from validation_reference import verify_tokenizer_reference

    path = Path(tokenizer_dir) / "tokenizer.json"
    sha = verify_tokenizer_reference(path)  # refuses any tokenizer but the frozen one
    return Tokenizer.from_file(str(path)), sha


def make_encoder(tokenizer) -> Encoder:
    def encode(texts: Sequence[str]) -> list[list[int]]:
        return [item.ids for item in tokenizer.encode_batch(list(texts), add_special_tokens=False)]
    return encode


def resolve_revision(revision: Optional[str]) -> str:
    from huggingface_hub import HfApi

    return HfApi().dataset_info(DATASET_REPO, revision=revision or "main").sha


def iter_batches(rows: Iterable[dict], size: int, limit: Optional[int]) -> Iterable[list[dict]]:
    batch = []
    for index, row in enumerate(rows):
        if limit is not None and index >= limit:
            break
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


# --------------------------------------------------------------------------- command line

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft_smoltalk"))
    parser.add_argument("--revision", default=None,
                        help="Dataset commit SHA. Omitted: resolve 'main' and record its SHA (pin it next time).")
    parser.add_argument("--system", choices=("merge", "drop", "skip"), default="merge",
                        help="What to do with system prompts (default: merge into the first user message)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="Longest model input; longer conversations are dropped, not truncated")
    parser.add_argument("--dev-fraction", type=float, default=0.5,
                        help="Share of the dataset's test split used as dev; the rest is our test")
    parser.add_argument("--max-train-conversations", type=int, default=None,
                        help="Random subset of the cleaned train split (seeded)")
    parser.add_argument("--max-source-rows", type=int, default=None,
                        help="Debug: read only the first N rows of each source split")
    parser.add_argument("--exclude-prompts", type=Path, action="append", default=[],
                        help="Evaluation prompts to keep out of every split (JSONL 'prompt' field or text lines)")
    parser.add_argument("--ngram", type=int, default=13, help="Overlap length for --exclude-prompts")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--inspect", type=int, default=0, help="Print N train conversations with their mask")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect an existing --out-dir")
    parser.add_argument("--split", choices=SPLITS, default="train", help="Split used by --inspect-only")
    args = parser.parse_args(argv)
    if not 0.0 < args.dev_fraction < 1.0:
        parser.error("--dev-fraction must be between 0 and 1")
    if args.max_tokens < 2:
        parser.error("--max-tokens must be at least 2")
    return args


def inspect_saved(args: argparse.Namespace) -> None:
    tokenizer, _ = load_tokenizer(args.tokenizer_dir)
    tokens, mask, offsets = load_split(args.out_dir, args.split)
    count = min(args.inspect or 3, len(offsets) - 1)
    for i in range(count):
        ids, m = tokens[offsets[i]:offsets[i + 1]], mask[offsets[i]:offsets[i + 1]]
        print(f"\n=== {args.split} conversation {i}: {len(ids)} tokens, {int(m.sum())} with loss")
        print("first 12 (token id, mask):", list(zip(ids[:12].tolist(), m[:12].tolist())))
        print(render(ids.tolist(), m.tolist(), lambda part: tokenizer.decode(part, skip_special_tokens=False)))


def prepare(args: argparse.Namespace) -> None:
    out_dir = args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"Refusing to overwrite non-empty {out_dir}; choose a new --out-dir")
    from datasets import load_dataset  # third-party; imported only when preparing

    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    tokenizer, tokenizer_sha = load_tokenizer(args.tokenizer_dir)
    chat = ChatTokens.from_tokenizer(tokenizer)
    encode = make_encoder(tokenizer)
    revision = resolve_revision(args.revision)
    print(f"Dataset {DATASET_REPO} at revision {revision}", flush=True)
    if args.revision is None:
        print(f"  (not pinned: next time pass --revision {revision})", flush=True)

    excluded = load_excluded_prompts(args.exclude_prompts)
    contamination = ContaminationFilter(excluded, args.ngram) if excluded else None
    if contamination is None:
        print("WARNING: no --exclude-prompts given; evaluation-prompt overlap was NOT checked", flush=True)

    common = dict(encode=encode, chat=chat, system_policy=args.system,
                  max_tokens=args.max_tokens, contamination=contamination)

    # 1) Held-out pool from the dataset's test split, divided by a stable hash.
    held_out_rows = load_dataset(DATASET_REPO, split="test", revision=revision)
    test = SplitBuilder("test", blocked_conversations=set(), blocked_prompts=set(), **common)
    dev = SplitBuilder("dev", blocked_conversations=set(), blocked_prompts=set(), **common)
    threshold = int(args.dev_fraction * 2 ** 32)
    for batch in iter_batches(held_out_rows, args.batch_size, args.max_source_rows):
        dev_rows, test_rows = [], []
        for row in batch:
            key = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False)
            bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
            (dev_rows if bucket < threshold else test_rows).append(row)
        test.add_batch(test_rows)
        # dev must not repeat a test conversation or first prompt
        dev.blocked_conversations, dev.blocked_prompts = test.seen_conversations, test.prompt_keys
        dev.add_batch(dev_rows)
    # A dev row processed before a matching test row could slip through: recheck.
    before = len(dev.examples)
    dev.examples = [e for e in dev.examples
                    if conversation_key(e.turns) not in test.seen_conversations
                    and e.prompt_key not in test.prompt_keys]
    dev.prompt_keys = {e.prompt_key for e in dev.examples}
    dev.skipped["overlaps_held_out_split"] += before - len(dev.examples)

    # 2) Train, excluding anything that matches dev or test.
    train = SplitBuilder("train",
                         blocked_conversations=test.seen_conversations | dev.seen_conversations,
                         blocked_prompts=test.prompt_keys | dev.prompt_keys, **common)
    train_rows = load_dataset(DATASET_REPO, split="train", revision=revision)
    for number, batch in enumerate(iter_batches(train_rows, args.batch_size, args.max_source_rows), 1):
        train.add_batch(batch)
        if number % 100 == 0:
            print(f"  train rows read: {train.rows:,}, kept: {len(train.examples):,}", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(train.examples)  # stored in a seeded random order
    available_train = len(train.examples)
    if args.max_train_conversations is not None:
        train.examples = train.examples[:args.max_train_conversations]

    if args.inspect:
        print("\nExamples (no loss = not trained on, LOSS = trained on):")
        for example in train.examples[:args.inspect]:
            print(render(example.ids.tolist(), example.mask.tolist(),
                         lambda part: tokenizer.decode(part, skip_special_tokens=False)))
            print()

    stats = {}
    for builder in (train, dev, test):
        stats[builder.name] = save_split(out_dir, builder.name, builder.examples,
                                         keep_text=builder.name != "train")
        stats[builder.name].update(rows_read=builder.rows, skipped=dict(builder.skipped.most_common()))
    stats["train"]["available_after_cleaning"] = available_train

    import datasets
    metadata = {
        "format_version": FORMAT_VERSION,
        "dataset": {"repo": DATASET_REPO, "revision": revision, "license": "Apache-2.0",
                    "source_splits": {"train": "train", "dev": "test (hash bucket)", "test": "test (hash bucket)"}},
        "tokenizer_sha256": tokenizer_sha,
        "chat_tokens": asdict(chat),
        "chat_format": f"{BOS} then per turn {USER_START}text{USER_END} / {ASSISTANT_START}text{ASSISTANT_END}",
        "mask_convention": "mask[i]=1: ids[i] is a target; x=ids[:-1], y=ids[1:], y_mask=mask[1:]",
        "mask_policy": "1 on assistant text and <|assistant_end|>; 0 on bos, user turns, user delimiters, <|assistant_start|>",
        "options": {"system": args.system, "max_tokens": args.max_tokens, "dev_fraction": args.dev_fraction,
                    "max_train_conversations": args.max_train_conversations,
                    "max_source_rows": args.max_source_rows, "seed": args.seed, "ngram": args.ngram,
                    "exclude_prompts": [{"path": str(p), "sha256": sha256_file(p)} for p in args.exclude_prompts],
                    "excluded_prompt_count": contamination.count if contamination else 0},
        "deduplication": "exact match after lowercasing and removing punctuation; whole conversation and first user prompt",
        "splits": stats,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "datasets": datasets.__version__},
        "script_sha256": sha256_file(Path(__file__)),
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    manifest = {path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in sorted(out_dir.iterdir()) if path.name != "manifest.json"}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("\nSummary")
    for name in SPLITS:
        s = stats[name]
        print(f"  {name:5s}: {s['conversations']:>8,} conversations, {s['tokens']:>12,} tokens, "
              f"{s['target_tokens_assistant']:>12,} trained tokens; skipped {s['skipped']}")
    print(f"Saved to {out_dir} in {metadata['seconds']} s")


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.inspect_only:
        inspect_saved(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
