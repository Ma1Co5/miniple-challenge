"""Near-duplicate check between the internal test split and the train split (track E).

sft_data.py removes from train only EXACT duplicates of dev/test (after case and
punctuation normalization). This script measures NEAR duplicates.

Texts are the first user message plus the first assistant answer of each
conversation, cut into N-word sequences (default 13, the usual contamination
length, as in the IFEval filter). Two measures:

1. any_overlap: the test conversation shares at least one N-word sequence with
   any train conversation. Reported for transparency, but it is dominated by
   boilerplate (task templates such as "Provide a concise, objective summary of
   the input text...", merged system prompts, constraint phrasings).
2. coverage (main measure): boilerplate sequences, i.e. those found in at least
   --boilerplate-df train conversations, are ignored; for every test conversation
   we take the train conversation that contains the largest share of its
   remaining sequences. coverage >= --threshold (default 0.5) = near duplicate.

Train text is not stored by sft_data.py, so it is decoded back from the token
ids with the frozen tokenizer (first user and assistant turns only). The train
split is read twice: once to count how common each sequence is, once to measure
coverage.

    python near_duplicates.py --data-dir data/sft_smoltalk
    # -> data/sft_smoltalk/near_duplicates.json and test_clean_indices.json
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import sft_data


def ngrams(text: str, n: int) -> set[str]:
    words = sft_data.normalize_text(text).split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def first_turns(ids: Sequence[int], chat: dict) -> tuple[list[int], list[int]]:
    """Token ids of the first user message and of the first assistant answer."""
    ids = list(ids)

    def between(start, end):
        if start not in ids:
            return []
        i = ids.index(start) + 1
        j = ids.index(end, i) if end in ids[i:] else len(ids)
        return ids[i:j]
    return between(chat["user_start"], chat["user_end"]), between(chat["assistant_start"], chat["assistant_end"])


def analyse(test_items: Sequence[tuple[str, str]], train_items: Callable[[], Iterable[tuple[str, str]]],
            n: int, boilerplate_df: int) -> dict:
    """test_items: (user, answer) pairs; train_items: callable returning a fresh iterator of pairs."""
    test_grams = [ngrams(u, n) | ngrams(a, n) for u, a in test_items]
    owners: dict[str, list[int]] = {}
    for t, grams in enumerate(test_grams):
        for g in grams:
            owners.setdefault(g, []).append(t)

    # pass 1: in how many train conversations does each test sequence appear?
    df: Counter = Counter()
    any_overlap: set[int] = set()
    for user, answer in train_items():
        for g in (ngrams(user, n) | ngrams(answer, n)) & owners.keys():
            df[g] += 1
            any_overlap.update(owners[g])
    boiler = {g for g, c in df.items() if c >= boilerplate_df}
    content = [grams - boiler for grams in test_grams]

    # pass 2: best single train conversation for every test conversation
    best = [0.0] * len(test_items)
    best_shared = [""] * len(test_items)
    for user, answer in train_items():
        matched: dict[int, list[str]] = {}
        for g in (ngrams(user, n) | ngrams(answer, n)) & owners.keys():
            if g in boiler:
                continue
            for t in owners[g]:
                matched.setdefault(t, []).append(g)
        for t, grams in matched.items():
            share = len(grams) / len(content[t])
            if share > best[t]:
                best[t], best_shared[t] = share, grams[0]
    return {"any_overlap": any_overlap, "boilerplate": len(boiler), "coverage": best, "shared": best_shared,
            "content_ngrams": [len(c) for c in content]}


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/sft_smoltalk"))
    p.add_argument("--ngram", type=int, default=13)
    p.add_argument("--boilerplate-df", type=int, default=20,
                   help="Sequences found in at least this many train conversations are templates, not content")
    p.add_argument("--threshold", type=float, default=0.5, help="Coverage that makes a near duplicate")
    p.add_argument("--tokenizer-dir", type=Path, default=sft_data.DEFAULT_TOKENIZER_DIR)
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args(argv)
    started = time.time()
    meta = json.loads((args.data_dir / "metadata.json").read_text())
    chat = meta["chat_tokens"]

    test_rows = [json.loads(line) for line in (args.data_dir / "test_conversations.jsonl").read_text().splitlines()]
    test_items = [(r["messages"][0]["content"], r["messages"][1]["content"] if len(r["messages"]) > 1 else "")
                  for r in test_rows]
    tokenizer, _ = sft_data.load_tokenizer(args.tokenizer_dir)
    tokens, _, offsets = sft_data.load_split(args.data_dir, "train")

    def train_items():
        count = len(offsets) - 1
        for start in range(0, count, args.batch):
            stop = min(count, start + args.batch)
            pairs = [first_turns(tokens[offsets[i]:offsets[i + 1]], chat) for i in range(start, stop)]
            users = tokenizer.decode_batch([u for u, _ in pairs], skip_special_tokens=False)
            answers = tokenizer.decode_batch([a for _, a in pairs], skip_special_tokens=False)
            yield from zip(users, answers)
            if (stop // args.batch) % 25 == 0:
                print(f"  train conversations scanned: {stop:,}/{count:,}", flush=True)

    r = analyse(test_items, train_items, args.ngram, args.boilerplate_df)
    sources = json.loads((args.data_dir / "test_sources.json").read_text())
    cov = r["coverage"]
    near = [t for t, c in enumerate(cov) if c >= args.threshold]
    clean = [t for t, c in enumerate(cov) if c < args.threshold]
    by_source = Counter(sources)
    levels = (0.2, 0.5, 0.8)
    result = {
        "data_dir": str(args.data_dir), "ngram": args.ngram, "boilerplate_df": args.boilerplate_df,
        "threshold": args.threshold, "test_conversations": len(test_items),
        "any_overlap": len(r["any_overlap"]), "any_overlap_share": len(r["any_overlap"]) / len(test_items),
        "boilerplate_sequences_ignored": r["boilerplate"],
        "coverage_at_least": {str(x): sum(c >= x for c in cov) for x in levels},
        "near_duplicates": len(near), "near_duplicate_share": len(near) / len(test_items),
        "by_source": {s: {"test": by_source[s],
                          "any_overlap": sum(1 for t in r["any_overlap"] if sources[t] == s),
                          "near_duplicates": sum(1 for t in near if sources[t] == s)} for s in sorted(by_source)},
        "examples": [{"test_index": t, "source": sources[t], "coverage": round(cov[t], 3),
                      "shared_words": r["shared"][t], "test_user": test_items[t][0][:300]}
                     for t in sorted(near, key=lambda t: -cov[t])[:30]],
        "seconds": round(time.time() - started, 1),
    }
    (args.data_dir / "near_duplicates.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (args.data_dir / "test_clean_indices.json").write_text(json.dumps(clean) + "\n")
    print(f"\nany {args.ngram}-word overlap: {len(r['any_overlap']):,}/{len(test_items):,} "
          f"({result['any_overlap_share']:.1%}), mostly templates; {r['boilerplate']:,} boilerplate sequences ignored")
    print(f"coverage by one train conversation: " +
          ", ".join(f">= {x:.0%}: {result['coverage_at_least'][str(x)]:,}" for x in levels))
    print(f"near duplicates (coverage >= {args.threshold:.0%}): {len(near):,} ({result['near_duplicate_share']:.1%})")
    for s, v in result["by_source"].items():
        print(f"  {s:28s} near {v['near_duplicates']:4d} | any overlap {v['any_overlap']:5d} | test {v['test']:5d}")
    print(f"saved near_duplicates.json and test_clean_indices.json ({len(clean):,} clean) in {args.data_dir}")


if __name__ == "__main__":
    main()
