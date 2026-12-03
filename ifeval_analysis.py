"""Error analysis of IFEval responses saved by sft_eval.py.

Checks whether a model passes IFEval by copying the prompt (a base-model
artifact), the per-category instruction accuracy, and how many replies that
hit the token limit are repetition loops.

  python ifeval_analysis.py runs/eval/base50b runs/eval/sft_assistant runs/eval/sft_all
"""
import argparse
import collections
import json
import re
from pathlib import Path

IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"


def instruction_ids(input_data):
    if input_data:
        rows = [json.loads(line) for line in open(input_data)]
    else:
        from datasets import load_dataset
        rows = load_dataset("google/IFEval", split="train", revision=IFEVAL_REVISION)
    return {r["key"]: list(r["instruction_id_list"]) for r in rows}


def ngrams(text, n=8):
    words = re.sub(r"\s+", " ", text).strip().lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def copies_prompt(row, n=8):
    return bool(ngrams(row["prompt"], n) & ngrams(row["response"], n))


def is_loop(text, min_words=40, max_unique=0.5):
    words = text.split()
    if len(words) < min_words:
        return False
    trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return len(set(trigrams)) / len(trigrams) < max_unique


def analyze(run_dir, ids):
    rows = [json.loads(line) for line in open(Path(run_dir) / "ifeval_responses.jsonl")]
    repeat = {r["key"] for r in rows if any(i == "combination:repeat_prompt" for i in ids[r["key"]])}
    copied = {r["key"] for r in rows if r["key"] not in repeat and copies_prompt(r)}
    strict = sum(r["prompt_level_strict_acc"] for r in rows) / len(rows)
    no_copy = sum(r["prompt_level_strict_acc"] and r["key"] not in copied for r in rows) / len(rows)
    capped = [r for r in rows if r["stop_reason"] == "max_tokens"]
    categories = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        for iid, ok in zip(ids[r["key"]], r["inst_level_strict_acc"]):
            for name in (iid.split(":")[0], iid):
                categories[name][0] += ok
                categories[name][1] += 1
    return {
        "prompts": len(rows),
        "prompt_level_strict_acc": strict,
        "copies_prompt": len(copied),
        "copies_prompt_and_passes": sum(r["prompt_level_strict_acc"] for r in rows if r["key"] in copied),
        "prompt_level_strict_acc_copy_counts_as_fail": no_copy,
        "hit_max_tokens": len(capped),
        "hit_max_tokens_looping": sum(is_loop(r["response"]) for r in capped),
        "inst_level_strict_by_category": {k: {"acc": v[0] / v[1], "n": v[1]} for k, v in sorted(categories.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--input-data", help="IFEval input_data.jsonl (default: google/IFEval from the Hub)")
    parser.add_argument("--out", default="runs/eval/ifeval_analysis.json")
    args = parser.parse_args()
    ids = instruction_ids(args.input_data)
    result = {Path(run).name: analyze(run, ids) for run in args.runs}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result.items():
        print(f"== {name}: strict {r['prompt_level_strict_acc']:.3f} | copying the prompt counts as fail "
              f"{r['prompt_level_strict_acc_copy_counts_as_fail']:.3f} | copies prompt {r['copies_prompt']}/{r['prompts']} "
              f"| hit 512 tokens {r['hit_max_tokens']} (looping {r['hit_max_tokens_looping']})")
    names = list(result)
    print("\n" + f"{'category':45s}" + "".join(f"{n[:13]:>14s}" for n in names))
    for cat in sorted(result[names[0]]["inst_level_strict_by_category"], key=lambda c: (":" in c, c)):
        row = [result[n]["inst_level_strict_by_category"][cat]["acc"] for n in names]
        print(f"{cat:45s}" + "".join(f"{v:14.2f}" for v in row))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
