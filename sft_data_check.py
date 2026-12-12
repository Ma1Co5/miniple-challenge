"""Descriptive check of a prepared SFT data directory (track E). CPU only, reads nothing from the network.

For every train conversation it measures, from the saved token ids and masks:
  * turns, total tokens, assistant (target) tokens, length of the first answer;
  * whether the first user message looks like a merged system prompt
    ("You are ...", "You're ...", "As an AI ...", "Act as ..."), decoded with the frozen tokenizer;
  * repetition inside the assistant text: the share of 10-token sequences that already
    appeared earlier in the same conversation's answers (0 = no repeats).
It writes a JSON summary (overall and per source) and per-conversation arrays (.npz)
that a later filtering script can reuse. It does not change the data.

    python sft_data_check.py --data-dir data/sft_smoltalk --out runs/eval/data_check
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

NGRAM = 10
SYSTEM_LIKE = re.compile(r"\s*(you are|you're|as an ai|act as)\b", re.I)


def byte_decoder(tokenizer_json: Path):
    """id -> bytes for the frozen byte-level BPE tokenizer (GPT-2 style byte alphabet)."""
    tok = json.loads(tokenizer_json.read_text())
    vocab = tok["model"]["vocab"]
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    char_to_byte = {chr(c): b for b, c in zip(bs, cs)}
    id_to_bytes = {}
    for piece, idx in vocab.items():
        try:
            id_to_bytes[idx] = bytes(char_to_byte[ch] for ch in piece)
        except KeyError:
            id_to_bytes[idx] = b""
    return lambda ids: b"".join(id_to_bytes.get(int(i), b"") for i in ids).decode("utf-8", "replace")


def repeat_share(ids: np.ndarray) -> float:
    """Share of 10-token windows that already occurred earlier in the same sequence."""
    if len(ids) <= NGRAM:
        return 0.0
    x = ids.astype(np.uint64)
    h = np.zeros(len(x) - NGRAM + 1, dtype=np.uint64)
    for k in range(NGRAM):  # polynomial hash of each window
        h = h * np.uint64(1000003) + x[k:len(x) - NGRAM + 1 + k]
    _, first = np.unique(h, return_index=True)
    return 1.0 - len(first) / len(h)


def summary(values: np.ndarray, flags: dict[str, np.ndarray]) -> dict:
    return {"n": int(len(values))} | {k: round(float(v.mean()), 4) for k, v in flags.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/sft_smoltalk"))
    p.add_argument("--split", default="train")
    p.add_argument("--tokenizer", type=Path, default=Path("baselines/validation/tokenizer.json"))
    p.add_argument("--out", type=Path, default=Path("runs/eval/data_check"))
    args = p.parse_args()
    t0 = time.time()
    meta = json.loads((args.data_dir / "metadata.json").read_text())
    ct = meta["chat_tokens"]
    tokens = np.load(args.data_dir / f"{args.split}_tokens.npy", mmap_mode="r")
    mask = np.load(args.data_dir / f"{args.split}_mask.npy", mmap_mode="r")
    offsets = np.load(args.data_dir / f"{args.split}_offsets.npy")
    sources = json.loads((args.data_dir / f"{args.split}_sources.json").read_text())
    decode = byte_decoder(args.tokenizer)
    n = len(sources)
    cols = {k: np.zeros(n, dtype=np.float32) for k in
            ("tokens", "target", "turns", "first_answer", "repeat", "system_like")}
    for i in range(n):
        ids = np.asarray(tokens[offsets[i]:offsets[i + 1]])
        m = np.asarray(mask[offsets[i]:offsets[i + 1]]).astype(bool)
        cols["tokens"][i] = len(ids)
        cols["target"][i] = m.sum()
        us = np.flatnonzero(ids == ct["user_start"])
        ue = np.flatnonzero(ids == ct["user_end"])
        cols["turns"][i] = len(us)
        a_start = np.flatnonzero(ids == ct["assistant_start"])
        a_end = np.flatnonzero(ids == ct["assistant_end"])
        if len(a_start) and len(a_end):
            cols["first_answer"][i] = a_end[0] - a_start[0] - 1
        if len(us) and len(ue):
            head = decode(ids[us[0] + 1:min(ue[0], us[0] + 9)])
            cols["system_like"][i] = bool(SYSTEM_LIKE.match(head))
        answer = ids[m & (ids < ct["bos"])]  # assistant text only, special tokens removed
        cols["repeat"][i] = repeat_share(answer)
        if i % 50000 == 0:
            print(f"{i}/{n}  {time.time() - t0:.0f}s", flush=True)

    def flags(sel):
        c = {k: v[sel] for k, v in cols.items()}
        return {
            "mean_tokens": c["tokens"], "mean_first_answer": c["first_answer"],
            "multi_turn": c["turns"] > 1, "system_like": c["system_like"] > 0,
            "first_answer_over_400": c["first_answer"] > 400, "first_answer_over_512": c["first_answer"] > 512,
            "repeat_over_10pct": c["repeat"] > 0.10, "repeat_over_25pct": c["repeat"] > 0.25,
        }

    out = {"data_dir": str(args.data_dir), "split": args.split, "ngram": NGRAM, "conversations": n}
    out["overall"] = summary(cols["tokens"], flags(slice(None)))
    out["first_answer_percentiles"] = {str(q): float(np.percentile(cols["first_answer"], q)) for q in (10, 25, 50, 75, 90, 99)}
    out["repeat_percentiles"] = {str(q): round(float(np.percentile(cols["repeat"], q)), 4) for q in (50, 90, 99)}
    by = defaultdict(list)
    for i, s in enumerate(sources):
        by[s].append(i)
    out["by_source"] = {s: summary(cols["tokens"][idx], flags(np.array(idx))) for s, idx in sorted(by.items(), key=lambda kv: -len(kv[1]))}
    out["target_token_share_by_source"] = {s: round(float(cols["target"][idx].sum() / cols["target"].sum()), 4) for s, idx in by.items()}
    out["seconds"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.split}_summary.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(args.out / f"{args.split}_per_conversation.npz", **cols)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
