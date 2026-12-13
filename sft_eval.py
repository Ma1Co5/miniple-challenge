"""Evaluate a MiniPLE checkpoint as a chat model (track E).

One run evaluates one checkpoint with a fixed chat template and greedy decoding,
so the base model and every SFT model are measured the same way:

  1. test answer loss: cross-entropy on the assistant tokens of the untouched
     test split prepared by sft_data.py (same masked loss as sft_train.py),
     overall and for each source subset of the dataset;
  2. IFEval: 541 prompts, answers generated in chat format, scored with the
     official instruction checkers shipped with lm-evaluation-harness
     (prompt-level and instruction-level, strict and loose);
  3. stopping behaviour: how often the answer ends with <|assistant_end|>
     and how long answers are (IFEval and a sample of test prompts);
  4. optional fixed prompts (--prompts-file) saved for qualitative grading.

Separate decoding analysis (never the main result): --no-repeat-ngram N keeps greedy
decoding but forbids any N-gram already written in the same reply (stop tokens are
always allowed). Its outputs go to their own folders and are compared with the
plain greedy run of the same checkpoint.

Outputs in --out-dir: report.json, ifeval_responses.jsonl,
test_generations.jsonl and fixed_prompts.jsonl (when used).

Compare two evaluated runs with a paired bootstrap on IFEval prompts:
    python sft_eval.py --compare runs/eval/sft_assistant runs/eval/sft_all

Examples:
    # quick check on a laptop CPU: 5 IFEval prompts, short answers, small test sample
    python sft_eval.py --checkpoint runs/sft_assistant/final.pt --out-dir runs/eval_try \\
        --device cpu --ifeval-limit 5 --test-generations 3 --test-loss-conversations 50 --max-new-tokens 64

    # full evaluation on the RTX 3090
    python sft_eval.py --checkpoint runs/sft_assistant/final.pt --out-dir runs/eval/sft_assistant
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from model import MiniPLE, MiniPLEConfig
from sft_train import PackedConversations, evaluate_masked, load_sources
from train import autocast_context, choose_dtype, sha256_file
from validation_reference import TOKENIZER_SHA256

ROOT = Path(__file__).resolve().parent
IFEVAL_REPO = "google/IFEval"
STOP_NAMES = ("assistant_end", "bos", "user_start")  # any of these ends an answer


# --------------------------------------------------------------------------- generation

def chat_prompt_ids(text_ids: Sequence[int], chat: dict) -> list[int]:
    """The training template up to the point where the assistant starts writing."""
    return [chat["bos"], chat["user_start"], *text_ids, chat["user_end"], chat["assistant_start"]]


def split_reply(tokens: Sequence[int], stop_ids: dict) -> tuple[list[int], str]:
    """Cut generated tokens at the first stop token; reason is its name or 'max_tokens'."""
    by_id = {token: name for name, token in stop_ids.items()}
    for index, token in enumerate(tokens):
        if token in by_id:
            return list(tokens[:index]), by_id[token]
    return list(tokens), "max_tokens"


class NGramBlocker:
    """No-repeat n-gram rule for greedy decoding (optional analysis, off by default).

    It forbids the token that would complete an n-gram already written earlier in the
    same reply. Only the reply is looked at, never the prompt, so copying the request
    stays possible; stop tokens are never forbidden, so the model can always end.
    """

    def __init__(self, n: int, never_ban: Sequence[int] = ()):
        if n < 2:
            raise ValueError("no-repeat n-gram size must be at least 2")
        self.n, self.never_ban = n, set(never_ban)
        self.history: list[int] = []
        self.next_after: dict[tuple, set] = {}

    def add(self, token: int) -> None:
        self.history.append(int(token))
        if len(self.history) >= self.n:
            prefix = tuple(self.history[-self.n:-1])
            self.next_after.setdefault(prefix, set()).add(self.history[-1])

    def banned(self) -> list[int]:
        if len(self.history) < self.n - 1:
            return []
        prefix = tuple(self.history[len(self.history) - self.n + 1:])
        return sorted(self.next_after.get(prefix, set()) - self.never_ban)

    def pick(self, logits: torch.Tensor) -> int:
        """Greedy choice over a 1-D logits vector after removing the banned tokens."""
        banned = self.banned()
        if banned:
            logits = logits.clone()
            logits[banned] = float("-inf")
        return int(logits.float().argmax())


class ChatGenerator:
    """Greedy chat replies. backend 'kv': CUDA KV cache (fast); 'simple': no cache (any device).

    no_repeat_ngram > 0 applies NGramBlocker at every step (default 0: plain greedy).
    """

    def __init__(self, model: MiniPLE, chat: dict, *, backend: str, device: torch.device,
                 dtype: torch.dtype, max_new_tokens: int, compile_decode: bool = True,
                 no_repeat_ngram: int = 0):
        if no_repeat_ngram < 0 or no_repeat_ngram == 1:
            raise ValueError("no_repeat_ngram must be 0 (off) or at least 2")
        self.model, self.device, self.dtype = model, device, dtype
        self.max_new_tokens = max_new_tokens
        self.stop_ids = {name: chat[name] for name in STOP_NAMES}
        self.backend = backend
        self.no_repeat_ngram = no_repeat_ngram
        if backend == "kv":
            from inference import KVGenerator
            # The blocked path chooses each token on the host, so it cannot replay a CUDA graph.
            self.kv = KVGenerator(model, 1, temperature=0.0, compile_decode=compile_decode,
                                  cuda_graph=compile_decode and not no_repeat_ngram)

    def _blocker(self) -> Optional[NGramBlocker]:
        return NGramBlocker(self.no_repeat_ngram, self.stop_ids.values()) if self.no_repeat_ngram else None

    @torch.inference_mode()
    def _simple(self, prompt: list[int], budget: int) -> list[int]:
        ids, out = list(prompt), []
        stops = set(self.stop_ids.values())
        blocker = self._blocker()
        for _ in range(budget):
            x = torch.tensor([ids[-self.model.cfg.max_seq_len:]], device=self.device)
            with autocast_context(self.device, self.dtype):
                hidden = self.model._decoder(x)
                logits = F.linear(hidden[:, -1], self.model.token_embedding.weight)
            if blocker is None:
                token = int(logits.float().argmax(-1))
            else:
                token = blocker.pick(logits[0])
                blocker.add(token)
            out.append(token)
            ids.append(token)
            if token in stops:
                break
        return out

    @torch.inference_mode()
    def _kv_blocked(self, prompt: list[int], budget: int) -> list[int]:
        """KV-cache decoding one token at a time, with the no-repeat rule applied on the host."""
        kv, blocker = self.kv, self._blocker()
        stops = set(self.stop_ids.values())
        kv.prepare()
        kv.lengths.zero_()
        x = torch.tensor([prompt], device=self.device, dtype=torch.long)
        for offset in range(0, x.shape[1], kv.prefill_chunk_size):  # same prefill as KVGenerator.generate
            chunk = x[:, offset:offset + kv.prefill_chunk_size].contiguous()
            forward = kv.decode if chunk.shape[1] == kv.prefill_chunk_size else self.model.forward_cached
            logits = forward(chunk, kv.cache, kv.lengths)
        out = []
        for step in range(budget):
            token = blocker.pick(logits[0])
            blocker.add(token)
            out.append(token)
            if token in stops or step == budget - 1:
                break
            kv.token.fill_(token)
            logits = kv.decode(kv.token, kv.cache, kv.lengths)
        return out

    def __call__(self, prompt: list[int]) -> tuple[list[int], str]:
        budget = min(self.max_new_tokens, self.model.cfg.max_seq_len - len(prompt))
        if budget < 1:
            return [], "prompt_too_long"
        if self.backend == "kv" and self.no_repeat_ngram:
            tokens = self._kv_blocked(prompt, budget)
        elif self.backend == "kv":
            x = torch.tensor([prompt], device=self.device, dtype=torch.long)
            tokens = self.kv.generate(x, budget)[0].tolist()
        else:
            tokens = self._simple(prompt, budget)
        return split_reply(tokens, self.stop_ids)


# --------------------------------------------------------------------------- IFEval

def load_ifeval(path: Optional[Path], revision: Optional[str]) -> tuple[list[dict], dict]:
    """IFEval documents (key, prompt, instruction_id_list, kwargs) and their provenance."""
    if path is not None:
        docs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        return docs, {"source": str(path), "sha256": sha256_file(Path(path))}
    from datasets import load_dataset
    from huggingface_hub import HfApi
    resolved = HfApi().dataset_info(IFEVAL_REPO, revision=revision or "main").sha
    docs = [dict(row) for row in load_dataset(IFEVAL_REPO, split="train", revision=resolved)]
    return docs, {"source": IFEVAL_REPO, "revision": resolved}


def score_ifeval_doc(doc: dict, response: str) -> dict:
    """Official IFEval checkers from lm-evaluation-harness (pinned in requirements-eval.txt)."""
    try:
        from lm_eval.tasks.ifeval import utils as ifeval_utils
    except ImportError as error:
        raise SystemExit("IFEval scoring needs: pip install -r requirements-eval.txt "
                         f"langdetect immutabledict nltk  ({error})")
    return ifeval_utils.process_results(doc, [response])


def aggregate_ifeval(rows: Sequence[dict]) -> dict:
    """Prompt-level and instruction-level accuracies, reported separately."""
    if not rows:
        return {}
    flat = lambda key: [bool(v) for row in rows for v in row[key]]
    strict_inst, loose_inst = flat("inst_level_strict_acc"), flat("inst_level_loose_acc")
    return {
        "prompts": len(rows), "instructions": len(strict_inst),
        "prompt_level_strict_acc": sum(bool(r["prompt_level_strict_acc"]) for r in rows) / len(rows),
        "prompt_level_loose_acc": sum(bool(r["prompt_level_loose_acc"]) for r in rows) / len(rows),
        "inst_level_strict_acc": sum(strict_inst) / max(1, len(strict_inst)),
        "inst_level_loose_acc": sum(loose_inst) / max(1, len(loose_inst)),
    }


def stop_stats(rows: Sequence[dict]) -> dict:
    if not rows:
        return {}
    lengths = [row["reply_tokens"] for row in rows]
    reasons = {}
    for row in rows:
        reasons[row["stop_reason"]] = reasons.get(row["stop_reason"], 0) + 1
    return {"n": len(rows), "stopped_with_assistant_end": reasons.get("assistant_end", 0) / len(rows),
            "stop_reasons": reasons, "mean_reply_tokens": statistics.fmean(lengths),
            "median_reply_tokens": statistics.median(lengths), "max_reply_tokens": max(lengths)}


# --------------------------------------------------------------------------- comparison

def paired_bootstrap(a: Sequence[float], b: Sequence[float], *, samples: int = 10000,
                     seed: int = 0) -> dict:
    """Mean difference a-b over paired items with a 95% percentile bootstrap interval."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must have the same nonzero length")
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return {"n": n, "mean_a": sum(a) / n, "mean_b": sum(b) / n, "difference": sum(diffs) / n,
            "ci95": [means[int(0.025 * samples)], means[int(0.975 * samples) - 1]],
            "a_only": sum(1 for d in diffs if d > 0), "b_only": sum(1 for d in diffs if d < 0),
            "bootstrap_samples": samples, "seed": seed}


def compare_runs(dir_a: Path, dir_b: Path) -> dict:
    def load(directory: Path) -> dict:
        # split on "\n" only: splitlines() would also break on U+2028/U+0085 inside answers
        rows = [json.loads(l) for l in (directory / "ifeval_responses.jsonl").read_text(encoding="utf-8").split("\n")
                if l.strip()]
        return {row["key"]: row for row in rows}
    a, b = load(dir_a), load(dir_b)
    keys = sorted(set(a) & set(b))
    if len(keys) != len(a) or len(keys) != len(b):
        raise ValueError("the two runs did not answer the same IFEval prompts")
    result = {"a": str(dir_a), "b": str(dir_b)}
    for metric in ("prompt_level_strict_acc", "prompt_level_loose_acc"):
        result[metric] = paired_bootstrap([float(a[k][metric]) for k in keys],
                                          [float(b[k][metric]) for k in keys])
    return result


# --------------------------------------------------------------------------- main

def load_model(checkpoint: Path, device: torch.device) -> tuple[MiniPLE, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    info = {"step": int(state.get("step", -1)) + 1, "sft": state.get("sft")}
    del state
    return model.to(device).eval(), info


def generate_rows(generator: ChatGenerator, tokenizer, chat: dict, items: Sequence[dict],
                  label: str, extra: Callable[[dict, str], dict]) -> list[dict]:
    rows, started = [], time.time()
    for index, item in enumerate(items, 1):
        prompt = chat_prompt_ids(tokenizer.encode(item["prompt"], add_special_tokens=False).ids, chat)
        reply_ids, reason = generator(prompt)
        response = tokenizer.decode(reply_ids, skip_special_tokens=True)
        row = {**{k: v for k, v in item.items() if k not in ("kwargs", "instruction_id_list")},
               "response": response, "stop_reason": reason, "reply_tokens": len(reply_ids)}
        row.update(extra(item, response))
        rows.append(row)
        if index % 50 == 0 or index == len(items):
            print(f"  {label}: {index}/{len(items)} ({time.time() - started:.0f} s)", flush=True)
    return rows


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compare", nargs=2, type=Path, metavar=("RUN_A", "RUN_B"),
                   help="Only compare two evaluated --out-dir folders")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--data-dir", type=Path, default=Path("data/sft_smoltalk"))
    p.add_argument("--tokenizer-dir", type=Path, default=ROOT / "baselines/validation")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--ifeval-limit", type=int, default=None, help="Quick checks only; omit for reported scores")
    p.add_argument("--ifeval-file", type=Path, default=None, help="Local JSONL of IFEval documents")
    p.add_argument("--ifeval-revision", default=None)
    p.add_argument("--no-ifeval", action="store_true")
    p.add_argument("--test-loss-conversations", type=int, default=None, help="Default: the whole test split")
    p.add_argument("--no-test-loss", action="store_true")
    p.add_argument("--test-generations", type=int, default=200)
    p.add_argument("--prompts-file", type=Path, default=None,
                   help="Fixed qualitative prompts: JSONL with a 'prompt' field (and optional 'id')")
    p.add_argument("--backend", choices=("auto", "kv", "simple"), default="auto")
    p.add_argument("--no-repeat-ngram", type=int, default=0,
                   help="Optional decoding analysis: forbid repeating any N-gram already in the reply "
                        "(0 = off, plain greedy; stop tokens are never forbidden)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default="auto", help="auto = cuda if available, else cpu")
    p.add_argument("--batch-rows", type=int, default=8, help="Packed rows per test-loss batch")
    args = p.parse_args(argv)
    if args.compare is None and (args.checkpoint is None or args.out_dir is None):
        p.error("--checkpoint and --out-dir are required (or use --compare)")
    if args.no_repeat_ngram < 0 or args.no_repeat_ngram == 1:
        p.error("--no-repeat-ngram must be 0 (off) or at least 2")
    for name in ("max_new_tokens", "test_generations", "batch_rows"):
        if getattr(args, name) < 0 or (name != "test_generations" and getattr(args, name) == 0):
            p.error(f"--{name.replace('_', '-')} must be positive")
    return args


def main(argv: Optional[Sequence[str]] = None) -> dict:
    args = parse_args(argv)
    if args.compare:
        result = compare_runs(*args.compare)
        out = args.compare[0].parent / f"compare_{args.compare[0].name}_vs_{args.compare[1].name}.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        for metric in ("prompt_level_strict_acc", "prompt_level_loose_acc"):
            r = result[metric]
            print(f"{metric}: A {r['mean_a']:.4f} | B {r['mean_b']:.4f} | A-B {r['difference']:+.4f} "
                  f"(95% CI {r['ci95'][0]:+.4f} .. {r['ci95'][1]:+.4f}) | only A {r['a_only']}, only B {r['b_only']}")
        print(f"saved {out}")
        return result

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        sys.exit(f"Refusing to overwrite non-empty {args.out_dir}; choose a new --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    dtype = choose_dtype("auto", device)

    data_meta = json.loads((args.data_dir / "metadata.json").read_text())
    if data_meta.get("tokenizer_sha256") != TOKENIZER_SHA256:
        raise ValueError(f"{args.data_dir} was not prepared with the frozen tokenizer")
    chat = data_meta["chat_tokens"]
    from sft_data import load_tokenizer
    tokenizer, _ = load_tokenizer(args.tokenizer_dir)

    model, model_info = load_model(args.checkpoint, device)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
              "model": model_info, "device": str(device), "dtype": str(dtype),
              "decoding": {"method": "greedy", "max_new_tokens": args.max_new_tokens,
                           "template": "<|bos|><|user_start|>{prompt}<|user_end|><|assistant_start|>",
                           "stops": list(STOP_NAMES), "no_repeat_ngram": args.no_repeat_ngram},
              "data": {"dir": str(args.data_dir), "dataset": data_meta.get("dataset")},
              "torch_version": torch.__version__}

    # 1) Test answer loss, with FP32 weights + autocast exactly as during training.
    if not args.no_test_loss:
        test = PackedConversations(args.data_dir, "test", capacity=model.cfg.max_seq_len + 1,
                                   pad_id=chat["bos"], loss_on="assistant", limit=args.test_loss_conversations)
        report["test_loss"] = {**evaluate_masked(model, test, test.plan(), args.batch_rows, device, dtype),
                               "conversations": test.count}
        print(f"test answer loss {report['test_loss']['loss']:.4f} on {test.count:,} conversations", flush=True)
        if (args.data_dir / "test_sources.json").exists():  # where a data-mixture change helps or hurts
            sources = load_sources(args.data_dir, "test", test.count)
            by_source = {}
            for name in sorted(set(sources)):
                subset = [i for i, s in enumerate(sources) if s == name]
                by_source[name] = {**evaluate_masked(model, test, test.plan(subset), args.batch_rows, device, dtype),
                                   "conversations": len(subset)}
                print(f"  {name:28s} {by_source[name]['loss']:.4f} ({len(subset):,} conversations)", flush=True)
            report["test_loss"]["by_source"] = by_source

    # 2) Generation: BF16 weights on CUDA for the KV generator.
    backend = args.backend if args.backend != "auto" else ("kv" if device.type == "cuda" else "simple")
    if backend == "kv":
        model.to(dtype=torch.bfloat16)
    generator = ChatGenerator(model, chat, backend=backend, device=device, dtype=dtype,
                              max_new_tokens=args.max_new_tokens, compile_decode=not args.no_compile,
                              no_repeat_ngram=args.no_repeat_ngram)
    report["decoding"]["backend"] = backend

    if not args.no_ifeval:
        docs, provenance = load_ifeval(args.ifeval_file, args.ifeval_revision)
        if args.ifeval_limit:
            docs = docs[:args.ifeval_limit]
        rows = generate_rows(generator, tokenizer, chat, docs, "IFEval",
                             lambda doc, response: score_ifeval_doc(doc, response))
        write_jsonl(args.out_dir / "ifeval_responses.jsonl", rows)
        report["ifeval"] = {**provenance, "limit": args.ifeval_limit, **aggregate_ifeval(rows),
                            "stopping": stop_stats(rows)}
        print("IFEval:", json.dumps({k: report["ifeval"][k] for k in report["ifeval"] if k.endswith("acc")}), flush=True)

    if args.test_generations:
        lines = (args.data_dir / "test_conversations.jsonl").read_text().splitlines()[:args.test_generations]
        items = []
        for number, line in enumerate(lines):
            messages = json.loads(line)["messages"]
            items.append({"id": number, "prompt": messages[0]["content"], "reference": messages[1]["content"]})
        rows = generate_rows(generator, tokenizer, chat, items, "test prompts", lambda item, response: {})
        write_jsonl(args.out_dir / "test_generations.jsonl", rows)
        report["test_generations"] = stop_stats(rows)

    if args.prompts_file:
        items = [json.loads(l) for l in args.prompts_file.read_text().splitlines() if l.strip()]
        rows = generate_rows(generator, tokenizer, chat, items, "fixed prompts", lambda item, response: {})
        write_jsonl(args.out_dir / "fixed_prompts.jsonl", rows)
        report["fixed_prompts"] = {"file": str(args.prompts_file), "sha256": sha256_file(args.prompts_file),
                                   **stop_stats(rows)}

    report["seconds"] = round(time.time() - started, 1)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    stopping = {"IFEval": report.get("ifeval", {}).get("stopping"),
                "test prompts": report.get("test_generations")}
    for label, stats in stopping.items():
        if stats:
            print(f"{label}: stops with <|assistant_end|> {stats['stopped_with_assistant_end']:.1%}, "
                  f"median {stats['median_reply_tokens']} tokens")
    print(f"saved {args.out_dir / 'report.json'} ({report['seconds'] / 60:.1f} min)")
    return report


if __name__ == "__main__":
    main()
