"""Error analysis of IFEval responses saved by sft_eval.py.

Checks whether a model passes IFEval by copying the prompt (a base-model
artifact), the per-category instruction accuracy, and how many replies that
hit the token limit are repetition loops.

  python ifeval_analysis.py runs/eval/base50b runs/eval/sft_assistant runs/eval/sft_all
  python ifeval_analysis.py --compare runs/eval/sft_constraints4 runs/eval/sft_assistant
  python ifeval_analysis.py --seeds runs/eval/sft_synth,runs/eval/sft_synth_s1338 \\
      runs/eval/sft_constraints4,runs/eval/sft_constraints4_s1338
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
# Preregistered groups for the synthetic-constraint experiment (PROPOSAL.md, 04/12/2026):
# instruction types the synthetic data teaches, and types it does not touch (within-benchmark control).
PREREG_TREATED = ("change_case:english_lowercase", "punctuation:no_comma", "startend:quotation",
                  "combination:repeat_prompt", "detectable_format:json_format", "startend:end_checker")
PREREG_CONTROL = ("change_case:english_capital", "combination:two_responses", "language:response_language",
                  "length_constraints:number_paragraphs", "length_constraints:nth_paragraph_first_word")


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


def category_bootstrap(run_a, run_b, ids, samples=10000, seed=0):
    """Paired bootstrap over prompts of instruction-level strict accuracy, overall and per category (A - B)."""
    rows = {}
    for name, run in (("a", run_a), ("b", run_b)):
        rows[name] = {r["key"]: r for r in map(json.loads, open(Path(run) / "ifeval_responses.jsonl"))}
    keys = sorted(rows["a"])
    if keys != sorted(rows["b"]):
        raise ValueError("the two runs answered different prompts")
    groups = {"all": lambda iid: True}
    for iid in {i.split(":")[0] for k in keys for i in ids[k]}:
        groups[iid] = lambda i, c=iid: i.split(":")[0] == c
    groups["prereg_treated"] = lambda i: i in PREREG_TREATED
    groups["prereg_control"] = lambda i: i in PREREG_CONTROL
    result = {}
    for name, select in sorted(groups.items()):
        per_prompt = []
        for k in keys:
            pairs = [(a, b) for iid, a, b in zip(ids[k], rows["a"][k]["inst_level_strict_acc"],
                                                  rows["b"][k]["inst_level_strict_acc"]) if select(iid)]
            if pairs:
                per_prompt.append((sum(a for a, _ in pairs), sum(b for _, b in pairs), len(pairs)))
        rng = random.Random(seed)
        diffs = []
        for _ in range(samples):
            draw = [per_prompt[rng.randrange(len(per_prompt))] for _ in per_prompt]
            diffs.append((sum(d[0] for d in draw) - sum(d[1] for d in draw)) / sum(d[2] for d in draw))
        diffs.sort()
        n = sum(d[2] for d in per_prompt)
        result[name] = {"instructions": n, "acc_a": sum(d[0] for d in per_prompt) / n,
                        "acc_b": sum(d[1] for d in per_prompt) / n,
                        "difference": (sum(d[0] for d in per_prompt) - sum(d[1] for d in per_prompt)) / n,
                        "ci95": [diffs[int(0.025 * samples)], diffs[int(0.975 * samples)]]}
    return result


def seeds_bootstrap(runs_a, runs_b, ids, samples=10000, seed=0):
    """Two recipes, several training seeds each: paired bootstrap over prompts of the seed-averaged scores.

    For every prompt the score of a recipe is the mean over its seeds (prompt-level strict
    accuracy), so each prompt is counted once; instruction groups are averaged the same way.
    """
    def load(run):
        return {r["key"]: r for r in map(json.loads, open(Path(run) / "ifeval_responses.jsonl"))}
    a, b = [load(r) for r in runs_a], [load(r) for r in runs_b]
    keys = sorted(a[0])
    if any(sorted(x) != keys for x in a + b):
        raise ValueError("the runs answered different prompts")
    groups = {"prompt_level_strict": None, "prereg_treated": PREREG_TREATED, "prereg_control": PREREG_CONTROL,
              "all_instructions": "all"}
    result = {"runs_a": [str(r) for r in runs_a], "runs_b": [str(r) for r in runs_b]}
    for name, members in groups.items():
        rows = []  # per prompt: (score A, score B, weight)
        for k in keys:
            if members is None:
                sa = sum(x[k]["prompt_level_strict_acc"] for x in a) / len(a)
                sb = sum(x[k]["prompt_level_strict_acc"] for x in b) / len(b)
                rows.append((sa, sb, 1))
                continue
            sel = [j for j, iid in enumerate(ids[k]) if members == "all" or iid in members]
            if sel:
                sa = sum(x[k]["inst_level_strict_acc"][j] for x in a for j in sel) / len(a)
                sb = sum(x[k]["inst_level_strict_acc"][j] for x in b for j in sel) / len(b)
                rows.append((sa, sb, len(sel)))
        rng = random.Random(seed)
        diffs = []
        for _ in range(samples):
            draw = [rows[rng.randrange(len(rows))] for _ in rows]
            diffs.append((sum(d[0] for d in draw) - sum(d[1] for d in draw)) / sum(d[2] for d in draw))
        diffs.sort()
        n = sum(d[2] for d in rows)
        result[name] = {"units": n, "acc_a": sum(d[0] for d in rows) / n, "acc_b": sum(d[1] for d in rows) / n,
                        "difference": (sum(d[0] for d in rows) - sum(d[1] for d in rows)) / n,
                        "ci95": [diffs[int(0.025 * samples)], diffs[int(0.975 * samples)]]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--input-data", help="IFEval input_data.jsonl (default: google/IFEval from the Hub)")
    parser.add_argument("--out", default="runs/eval/ifeval_analysis.json")
    parser.add_argument("--seeds", nargs=2, metavar=("RUNS_A", "RUNS_B"),
                        help="comma-separated runs of two recipes (one per seed): seed-averaged paired bootstrap")
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"),
                        help="only run a paired bootstrap of instruction-level strict accuracy per category")
    args = parser.parse_args()
    ids = instruction_ids(args.input_data)
    if args.seeds:
        runs_a, runs_b = [s.split(",") for s in args.seeds]
        result = seeds_bootstrap(runs_a, runs_b, ids)
        out = Path(args.out) if args.out != "runs/eval/ifeval_analysis.json" else Path(runs_a[0]).parent / "seeds_comparison.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        for name in ("prompt_level_strict", "prereg_treated", "prereg_control", "all_instructions"):
            r = result[name]
            print(f"{name:20s} B {r['acc_b']:.3f} -> A {r['acc_a']:.3f} | A-B {r['difference']:+.3f} "
                  f"(95% CI {r['ci95'][0]:+.3f} .. {r['ci95'][1]:+.3f})")
        print(f"saved {out}")
        return
    if args.compare:
        result = category_bootstrap(*args.compare, ids)
        out = Path(args.compare[0]).parent / f"categories_{Path(args.compare[0]).name}_vs_{Path(args.compare[1]).name}.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        for name, r in result.items():
            print(f"{name:20s} n={r['instructions']:4d} A {r['acc_a']:.3f} B {r['acc_b']:.3f} "
                  f"A-B {r['difference']:+.3f} (95% CI {r['ci95'][0]:+.3f} .. {r['ci95'][1]:+.3f})")
        print(f"saved {out}")
        return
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
