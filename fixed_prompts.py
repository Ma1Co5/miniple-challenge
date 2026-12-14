"""Preregistered prompt set (eval/fixed_prompts.jsonl): automatic checks and blind human grading.

The prompts and the rubric (eval/RUBRIC.md) are frozen in Git before any answer
is generated. Answers come from sft_eval.py with the same template and greedy
decoding as IFEval:

    python sft_eval.py --checkpoint runs/sft_assistant/final.pt --out-dir runs/eval/fixed_sft_assistant \\
        --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl

Then:

    # 1. automatic strict checks for the prompts that have "checks"
    python fixed_prompts.py check runs/eval/fixed_base50b runs/eval/fixed_sft_assistant ...

    # 2. blind grading sheet: answers shuffled per prompt, model names replaced by letters
    python fixed_prompts.py sheet runs/eval/fixed_* --out runs/eval/grading.csv --key runs/eval/grading_key.json

    # 3. after the graders filled the three score columns (0/1/2): unblind and compare
    python fixed_prompts.py score runs/eval/grading.csv --key runs/eval/grading_key.json \\
        --compare fixed_sft_constraints4 fixed_base50b
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import string
from pathlib import Path
from typing import Optional, Sequence

CRITERIA = ("istruzioni", "contenuto", "forma")
GROUPS = ("treated", "control", "trained", "mixed", "open")


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def _strip_fences(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```[a-zA-Z]*\s*\n?(.*?)\n?```", text, flags=re.S)
    return match.group(1).strip() if match else text


def detect_language(text: str) -> Optional[str]:
    try:
        from langdetect import DetectorFactory, detect
    except ImportError:  # optional dependency, installed with the IFEval requirements
        return None
    DetectorFactory.seed = 0
    try:
        return detect(text)
    except Exception:
        return None


def run_check(check: dict, response: str) -> Optional[bool]:
    """Strict check of one constraint; None when it cannot be decided (missing optional library)."""
    kind, text = check["check"], response.strip()
    letters = [c for c in text if c.isalpha()]
    if kind == "lowercase":
        return bool(letters) and not any(c.isupper() for c in letters)
    if kind == "uppercase":
        return bool(letters) and not any(c.islower() for c in letters)
    if kind == "no_comma":
        return bool(text) and "," not in text
    if kind == "quoted":
        return len(text) >= 2 and text[0] == '"' and text[-1] == '"'
    if kind == "starts_with":
        return " ".join(text.split()).startswith(" ".join(check["text"].split()))
    if kind == "ends_with":
        return text.endswith(check["text"])
    if kind == "json":
        try:
            json.loads(_strip_fences(text))
            return True
        except ValueError:
            return False
    if kind == "two_parts":
        parts = [p.strip() for p in text.split(check["separator"])]
        return len(parts) == 2 and all(parts) and parts[0] != parts[1]
    if kind == "language":
        found = detect_language(text) if text else "empty"
        return None if found is None else found == check["code"]
    if kind == "paragraphs":
        blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
        return len(blocks) == check["n"]
    if kind == "bullets":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        bullets = [line for line in lines if re.match(r"^[*\-•]\s+", line)]
        return len(bullets) == check["n"] and len(bullets) == len(lines)
    if kind == "title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if kind == "postscript":
        return bool(re.search(r"^\s*P\.\s?S\.", text, flags=re.M))
    if kind == "max_words":
        return 0 < len(_words(text)) <= check["n"]
    if kind == "contains":
        low = text.lower()
        return all(word.lower() in low for word in check["words"])
    raise ValueError(f"unknown check {kind!r}")


def load_prompts(path: Path) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate prompt ids")
    for item in items:
        if item["group"] not in GROUPS:
            raise ValueError(f"{item['id']}: unknown group {item['group']!r}")
        for check in item.get("checks", []):
            run_check(check, "x")  # rejects unknown check names early
    return items


def load_answers(run_dir: Path) -> dict[str, dict]:
    # split on "\n" only: splitlines() would also break on U+2028/U+0085 inside answers
    rows = [json.loads(line) for line in (Path(run_dir) / "fixed_prompts.jsonl").read_text(encoding="utf-8").split("\n")
            if line.strip()]
    return {row["id"]: row for row in rows}


def check_run(run_dir: Path) -> dict:
    answers = load_answers(run_dir)
    per_prompt, groups = {}, {}
    for pid, row in sorted(answers.items()):
        results = [run_check(c, row["response"]) for c in row.get("checks", [])]
        stopped = row.get("stop_reason") == "assistant_end"
        per_prompt[pid] = {"group": row["group"], "type": row["type"], "checks": results, "stopped": stopped}
        if results:
            g = groups.setdefault(row["group"], {"prompts": 0, "passed": 0, "undecided": 0})
            g["prompts"] += 1
            g["undecided"] += any(r is None for r in results)
            g["passed"] += all(r is True for r in results)
    checked = [p for p in per_prompt.values() if p["checks"]]
    return {
        "run": Path(run_dir).name,
        "checked_prompts": len(checked),
        "strict_pass": sum(all(r is True for r in p["checks"]) for p in checked) / max(1, len(checked)),
        "stopped_with_assistant_end": sum(p["stopped"] for p in per_prompt.values()) / max(1, len(per_prompt)),
        "by_group": {k: {**v, "pass_rate": v["passed"] / v["prompts"]} for k, v in sorted(groups.items())},
        "per_prompt": per_prompt,
    }


def write_sheet(run_dirs: Sequence[Path], out: Path, key_path: Path, seed: int = 0) -> int:
    """CSV with one row per (prompt, answer); model names hidden behind shuffled letters."""
    runs = {Path(d).name: load_answers(d) for d in run_dirs}
    ids = sorted(next(iter(runs.values())))
    if any(sorted(a) != ids for a in runs.values()):
        raise ValueError("runs answered different prompt sets")
    if len(runs) > len(string.ascii_uppercase):
        raise ValueError("too many runs")
    rng = random.Random(seed)
    key, rows = {}, []
    for pid in ids:
        names = sorted(runs)
        rng.shuffle(names)
        for letter, name in zip(string.ascii_uppercase, names):
            item = f"{pid}-{letter}"
            key[item] = name
            row = runs[name][pid]
            rows.append({"item": item, "prompt_id": pid, "prompt": row["prompt"],
                         "reference": row.get("reference", ""), "answer": row["response"],
                         **{c: "" for c in CRITERIA}, "note": ""})
    for path in (out, key_path):
        if Path(path).exists():
            raise FileExistsError(f"{path} exists: grading sheets are never overwritten")
    with open(out, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(key_path).write_text(json.dumps({"seed": seed, "items": key}, indent=2) + "\n")
    return len(rows)


def read_grades(sheet: Path, key_path: Path) -> dict[str, dict[str, dict[str, int]]]:
    """{run: {prompt_id: {criterion: score}}}; every row must have three scores in {0, 1, 2}."""
    key = json.loads(Path(key_path).read_text())["items"]
    grades: dict[str, dict[str, dict[str, int]]] = {}
    seen = set()
    with open(sheet, encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        for row in csv.DictReader(stream, dialect=dialect):
            item = row["item"]
            if item not in key:
                raise ValueError(f"{item}: not in the key")
            scores = {}
            for c in CRITERIA:
                value = row[c].strip()
                if value not in {"0", "1", "2"}:
                    raise ValueError(f"{item}: {c} must be 0, 1 or 2, got {value!r}")
                scores[c] = int(value)
            if item in seen:
                raise ValueError(f"{item}: graded twice")
            seen.add(item)
            grades.setdefault(key[item], {})[row["prompt_id"]] = scores
    if seen != set(key):
        raise ValueError(f"{len(set(key) - seen)} answers of the key have no grade in the sheet")
    return grades


def paired_bootstrap(a: Sequence[float], b: Sequence[float], samples: int = 10000, seed: int = 0) -> dict:
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must have the same non-zero length")
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return {"n": n, "mean_a": sum(a) / n, "mean_b": sum(b) / n, "difference": (sum(a) - sum(b)) / n,
            "ci95": [diffs[int(0.025 * samples)], diffs[int(0.975 * samples) - 1]],
            "samples": samples, "seed": seed}


def score(sheet: Path, key_path: Path, compare: Sequence[Sequence[str]] = ()) -> dict:
    grades = read_grades(sheet, key_path)
    summary = {}
    for run, per_prompt in sorted(grades.items()):
        totals = [sum(s.values()) for s in per_prompt.values()]
        summary[run] = {"prompts": len(per_prompt), "mean_total_0_6": sum(totals) / len(totals),
                        **{f"mean_{c}": sum(s[c] for s in per_prompt.values()) / len(per_prompt) for c in CRITERIA}}
    comparisons = {}
    for a, b in compare:
        ids = sorted(set(grades[a]) & set(grades[b]))
        comparisons[f"{a}_vs_{b}"] = paired_bootstrap([sum(grades[a][i].values()) for i in ids],
                                                      [sum(grades[b][i].values()) for i in ids])
    return {"sheet": str(sheet), "runs": summary, "comparisons": comparisons}


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="automatic strict checks")
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("sheet", help="blind grading sheet")
    s.add_argument("runs", nargs="+", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--key", type=Path, required=True)
    s.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("score", help="unblind and summarise human grades")
    g.add_argument("sheet", type=Path)
    g.add_argument("--key", type=Path, required=True)
    g.add_argument("--compare", nargs=2, action="append", default=[], metavar=("RUN_A", "RUN_B"))
    g.add_argument("--out", type=Path, default=None)
    v = sub.add_parser("validate", help="check the prompt file")
    v.add_argument("prompts", type=Path, nargs="?", default=Path("eval/fixed_prompts.jsonl"))
    args = p.parse_args(argv)

    if args.command == "validate":
        items = load_prompts(args.prompts)
        counts = {g: sum(i["group"] == g for i in items) for g in GROUPS}
        print(f"{len(items)} prompts OK: {counts}")
    elif args.command == "check":
        results = [check_run(r) for r in args.runs]
        for r in results:
            groups = " | ".join(f"{k} {v['passed']}/{v['prompts']}" + (f" ({v['undecided']} undecided)" if v["undecided"] else "")
                                for k, v in r["by_group"].items())
            print(f"{r['run']:28s} strict {r['strict_pass']:.3f} | stops {r['stopped_with_assistant_end']:.0%} | {groups}")
        out = args.out or Path(args.runs[0]).parent / "fixed_prompts_checks.json"
        out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"saved {out}")
    elif args.command == "sheet":
        n = write_sheet(args.runs, args.out, args.key, args.seed)
        print(f"saved {args.out} ({n} answers to grade) and the key {args.key}; do not open the key before grading")
    else:
        result = score(args.sheet, args.key, args.compare)
        for run, r in result["runs"].items():
            print(f"{run:28s} total {r['mean_total_0_6']:.2f}/6 | " +
                  " | ".join(f"{c} {r['mean_' + c]:.2f}" for c in CRITERIA))
        for name, r in result["comparisons"].items():
            print(f"{name}: {r['difference']:+.2f} (95% CI {r['ci95'][0]:+.2f} .. {r['ci95'][1]:+.2f})")
        out = args.out or Path(args.sheet).with_name("grading_results.json")
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
