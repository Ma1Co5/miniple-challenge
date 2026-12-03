"""Supervised fine-tuning (track E) of a MiniPLE checkpoint on prepared chat data.

Input:  a base checkpoint (normally baselines/50b/final_l3_mix.pt) and a data
        directory written by sft_data.py.
Output: <out-dir>/final.pt        weights in the course checkpoint format, so
                                  scripts/evaluate_loss.py, evaluate.py and
                                  generate.py work on it unchanged;
        <out-dir>/metrics.jsonl   one JSON record per log / evaluation;
        <out-dir>/summary.json    start and end metrics, cost, data counts;
        <out-dir>/run_config.json every option, hashes and code revision.

Recipe (the choices that are fixed for every run unless an option changes them):
  * only the model weights are loaded; optimizer and schedule start fresh;
  * same optimizer as pretraining (Muon for hidden matrices + AdamW for
    embeddings/norms) with both peak learning rates multiplied by --lr-scale;
  * linear warmup over --warmup-frac of the updates, then linear decay;
  * conversations are packed whole (never split) into 2048-token rows; each
    starts with <|bos|>, exactly as documents were packed in pretraining;
  * loss = mean cross-entropy over the target tokens of the whole update
    (all micro-batches together), whatever the loss backend;
  * --loss-on assistant: answers and <|assistant_end|> only (default);
    --loss-on all: every token except each conversation's first <|bos|>;
  * dev loss is always measured on assistant tokens, so both arms compare;
  * --upsample SOURCE=K repeats every conversation of one source K times per
    epoch; with --total-updates N the run keeps exactly N updates (the same
    compute as a control run) by dropping a random subset of packed rows;
  * frozen L2 validation loss (same function as scripts/evaluate_loss.py)
    tracks forgetting, measured before training, during, and at the end.

Examples:
    # 30-update smoke test: speed and memory only
    python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_smoke --max-steps 30

    # learning-rate pilot on a fixed subset
    python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/pilot_lr0.1 \\
        --max-train-conversations 20000 --lr-scale 0.1

    # main run (treatment) and ablation
    python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_assistant --loss-on assistant
    python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_all --loss-on all

    # data-mixture follow-up: constraint data x4 at the control's compute (5589 updates)
    python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_constraints4 --lr-scale 0.3 \\
        --upsample smol-contraints=4 --total-updates 5589
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sft_data import load_split, target_mask
from train import (MemmapTokenLoader, autocast_context, choose_device, choose_dtype,
                   evaluate, log_metrics, sha256_file)
from validation_reference import TOKENIZER_SHA256, VALIDATION_TOKENS, verify_validation_reference

ROOT = Path(__file__).resolve().parent
DEFAULT_BASE = ROOT / "baselines/50b/final_l3_mix.pt"
DEFAULT_L2_DIR = ROOT / "baselines/validation"
PRETRAIN_ADAMW_LR = 6e-4  # train.py defaults used for the supplied checkpoints
PRETRAIN_MUON_LR = 8e-4


# --------------------------------------------------------------------------- packing

def pack_conversations(lengths: Sequence[int], capacity: int, lookahead: int = 64) -> list[list[int]]:
    """Group conversation indices into rows of at most `capacity` tokens.

    Deterministic first-fit with a small look-ahead window: each row starts with
    the oldest waiting conversation (so the order is roughly preserved), then
    takes the first waiting conversations that still fit. No conversation is
    split, dropped or repeated.
    """
    if capacity < 2 or lookahead < 1:
        raise ValueError("capacity must be >= 2 and lookahead >= 1")
    for index, length in enumerate(lengths):
        if not 2 <= length <= capacity:
            raise ValueError(f"conversation {index} has {length} tokens; allowed 2..{capacity}")
    queue = deque(range(len(lengths)))
    window: list[int] = []
    rows: list[list[int]] = []
    while queue or window:
        while queue and len(window) < lookahead:
            window.append(queue.popleft())
        row = [window.pop(0)]
        space = capacity - lengths[row[0]]
        i = 0
        while i < len(window) and space >= 2:
            if lengths[window[i]] <= space:
                space -= lengths[window[i]]
                row.append(window.pop(i))
                if queue:
                    window.append(queue.popleft())
            else:
                i += 1
        rows.append(row)
    return rows


class PackedConversations:
    """Rows of whole conversations built on demand from the memory-mapped split."""

    def __init__(self, data_dir: Path, split: str, *, capacity: int, pad_id: int,
                 loss_on: str, limit: Optional[int] = None):
        self.tokens, self.mask, self.offsets = load_split(data_dir, split)
        count = len(self.offsets) - 1
        if limit is not None:
            if limit < 1:
                raise ValueError("conversation limit must be positive")
            count = min(count, limit)
        if count == 0:
            raise ValueError(f"split {split!r} in {data_dir} has no conversations")
        self.count = count
        self.lengths = np.diff(self.offsets[:count + 1]).astype(np.int64)
        self.capacity = capacity
        self.pad_id = pad_id
        self.loss_on = loss_on

    def plan(self, order: Optional[Sequence[int]] = None) -> list[list[int]]:
        order = list(range(self.count)) if order is None else list(order)
        rows = pack_conversations([int(self.lengths[i]) for i in order], self.capacity)
        return [[order[j] for j in row] for row in rows]

    def build(self, rows: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
        """(tokens[R, capacity] int64, target mask[R, capacity] uint8); padding has mask 0."""
        tokens = np.full((len(rows), self.capacity), self.pad_id, dtype=np.int64)
        masks = np.zeros((len(rows), self.capacity), dtype=np.uint8)
        for r, row in enumerate(rows):
            pos = 0
            for c in row:
                a, b = int(self.offsets[c]), int(self.offsets[c + 1])
                tokens[r, pos:pos + b - a] = self.tokens[a:b]
                masks[r, pos:pos + b - a] = target_mask(np.asarray(self.mask[a:b]), self.loss_on)
                pos += b - a
        return tokens, masks


def load_sources(data_dir: Path, split: str, count: int) -> list[str]:
    """Source subset name of each of the first `count` conversations of a split."""
    sources = json.loads((Path(data_dir) / f"{split}_sources.json").read_text())
    if len(sources) < count:
        raise ValueError(f"{split}_sources.json has {len(sources)} entries, need {count}")
    return sources[:count]


def parse_upsample(values: Optional[Sequence[str]]) -> dict[str, int]:
    """['smol-contraints=4'] -> {'smol-contraints': 4}; every conversation of that source is seen 4 times."""
    factors: dict[str, int] = {}
    for value in values or []:
        source, sep, factor = value.rpartition("=")
        if not sep or not source or not factor.isdigit() or int(factor) < 1:
            raise ValueError(f"--upsample expects SOURCE=INTEGER>=1, got {value!r}")
        if source in factors:
            raise ValueError(f"--upsample given twice for {source!r}")
        factors[source] = int(factor)
    return factors


def epoch_order(count: int, sources: Optional[Sequence[str]], upsample: dict[str, int],
                seed: int, epoch: int) -> list[int]:
    """Conversation indices for one epoch.

    Without --upsample this is exactly the original order: the stored (already
    shuffled) order in epoch 0 and a seeded reshuffle afterwards. With
    --upsample, conversations of the named sources are repeated `factor` times
    and the whole list is reshuffled, so the copies are spread over the epoch.
    """
    order = list(range(count))
    if epoch:  # epoch 0 keeps the stored seeded order; later epochs reshuffle
        random.Random(seed + epoch).shuffle(order)
    if not upsample:
        return order
    if sources is None or len(sources) != count:
        raise ValueError("--upsample needs one source name per training conversation")
    unknown = sorted(set(upsample) - set(sources))
    if unknown:
        raise ValueError(f"--upsample sources not in the training split: {unknown}; "
                         f"available: {sorted(set(sources))}")
    order += [i for i in range(count) for _ in range(upsample.get(sources[i], 1) - 1)]
    random.Random(seed + 2000 + epoch).shuffle(order)
    return order


def mixture_stats(rows: Sequence[Sequence[int]], sources: Sequence[str], lengths: np.ndarray) -> dict:
    """Conversations (with repeats), unique conversations and token share per source."""
    seen: dict[str, list] = {}
    unique: dict[str, set] = {}
    for row in rows:
        for c in row:
            entry = seen.setdefault(sources[c], [0, 0])
            entry[0] += 1
            entry[1] += int(lengths[c])
            unique.setdefault(sources[c], set()).add(c)
    total = sum(tokens for _, tokens in seen.values()) or 1
    return {s: {"conversations": n, "unique_conversations": len(unique[s]), "tokens": t,
                "token_share": t / total}
            for s, (n, t) in sorted(seen.items(), key=lambda item: -item[1][1])}


def to_batch(tokens: np.ndarray, masks: np.ndarray, device: torch.device):
    """Inputs, next-token targets and target mask: x=row[:-1], y=row[1:], m=mask[1:]."""
    t = torch.from_numpy(tokens)
    m = torch.from_numpy(masks.astype(np.bool_))
    if device.type == "cuda":
        t, m = t.pin_memory(), m.pin_memory()
    t = t.to(device, non_blocking=True)
    m = m.to(device, non_blocking=True)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous(), m[:, 1:].contiguous()


# --------------------------------------------------------------------------- loss

def masked_loss_sum(model: MiniPLE, decoder, x: torch.Tensor, y: torch.Tensor,
                    m: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Sum of cross-entropy over masked target positions, and their count.

    Only the selected rows reach the loss, so every backend (Liger, PyTorch,
    chunked) averages over exactly these tokens; multiplying by the count turns
    that mean back into a sum. Padding and unmasked tokens cost no logits.
    """
    hidden = decoder(x)
    index = m.reshape(-1).nonzero(as_tuple=True)[0]
    count = int(index.numel())
    if count == 0:  # keeps the graph connected so backward() still works
        return hidden.float().sum() * 0.0, 0
    h = hidden.reshape(-1, hidden.size(-1)).index_select(0, index)
    t = y.reshape(-1).index_select(0, index)
    return model._linear_ce(h, t).float() * count, count


@torch.no_grad()
def evaluate_masked(model: MiniPLE, data: PackedConversations, rows: Sequence[Sequence[int]],
                    batch_rows: int, device, dtype) -> dict:
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for start in range(0, len(rows), batch_rows):
            tokens, masks = data.build(rows[start:start + batch_rows])
            x, y, m = to_batch(tokens, masks, device)
            with autocast_context(device, dtype):
                loss_sum, n = masked_loss_sum(model, model._decoder, x, y, m)
            total += float(loss_sum)
            count += n
    finally:
        model.train(was_training)
    loss = total / max(1, count)
    return {"loss": loss, "perplexity": math.exp(min(loss, 20.0)), "target_tokens": count}


def evaluate_l2(model: MiniPLE, val_path: Path, sequences: int, device, dtype) -> float:
    """Frozen L2 validation loss with the same function and batch as evaluate_loss.py."""
    loader = MemmapTokenLoader(val_path, 4, model.cfg.max_seq_len, device, seed=1387)
    return evaluate(model, loader, sequences, device, dtype)


@torch.no_grad()
def greedy_reply(model: MiniPLE, prompt_ids: Sequence[int], stop_id: int, max_new: int,
                 device, dtype) -> tuple[list[int], bool]:
    """Greedy continuation without a cache (only for a short readable sample)."""
    was_training = model.training
    model.eval()
    ids = list(prompt_ids)
    try:
        for _ in range(max_new):
            x = torch.tensor([ids[-model.cfg.max_seq_len:]], device=device)
            with autocast_context(device, dtype):
                hidden = model._decoder(x)
                logits = F.linear(hidden[:, -1], model.token_embedding.weight)
            token = int(logits.float().argmax(-1))
            if token == stop_id:
                return ids[len(prompt_ids):], True
            ids.append(token)
        return ids[len(prompt_ids):], False
    finally:
        model.train(was_training)


# --------------------------------------------------------------------------- optimizer and schedule

def make_optimizer(model: MiniPLE, args) -> torch.optim.Optimizer:
    adamw_lr = args.lr * args.lr_scale
    if args.optimizer == "muon":
        return MuonAdamW(model, lr=adamw_lr, muon_lr=args.muon_lr * args.lr_scale,
                         weight_decay=args.weight_decay, betas=(args.beta1, args.beta2),
                         compile_ns=args.compile and next(model.parameters()).is_cuda)
    # Plain AdamW: decay hidden matrices only, never embeddings, norms or sinks.
    no_decay = {id(p) for module in model.modules() if isinstance(module, (nn.Embedding, nn.RMSNorm))
                for p in module.parameters(recurse=False)}
    decay = [p for p in model.parameters() if p.ndim >= 2 and id(p) not in no_decay]
    other = [p for p in model.parameters() if p.ndim < 2 or id(p) in no_decay]
    groups = [dict(params=decay, weight_decay=args.weight_decay, initial_lr=adamw_lr, kind="adamw_decay"),
              dict(params=other, weight_decay=0.0, initial_lr=adamw_lr, kind="adamw_no_decay")]
    fused = next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=adamw_lr, betas=(args.beta1, args.beta2), fused=fused)


def lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup to 1, then linear decay; the last update still has a small positive LR."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    return max(0.0, 1.0 - (step - warmup_steps) / decay_steps)


# --------------------------------------------------------------------------- checkpoints

def load_base(path: Path) -> tuple[dict, dict, dict]:
    """(model_config, state_dict, info) from a trusted course checkpoint (pickle!)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    info = {"path": str(path), "step": int(state.get("step", -1)) + 1}
    schedule = state.get("schedule") or {}
    if "tokens_per_step" in schedule:
        info["pretraining_tokens"] = info["step"] * int(schedule["tokens_per_step"])
    return state["model_config"], state["model"], info


def save_checkpoint(path: Path, model: MiniPLE, step: int, tokens_per_step: int, sft_info: dict) -> None:
    """Course format: the fields read by evaluate_loss.py, evaluate.py and generate.py.

    "step" and "schedule" describe the SFT updates; pretraining is in sft_info.
    """
    cfg = asdict(model.cfg)
    cfg.update(attn_backend="auto", loss_backend="auto", gradient_checkpointing=False)
    payload = {"model": model.state_dict(), "model_config": cfg, "step": step,
               "schedule": {"tokens_per_step": tokens_per_step, "kind": "sft"}, "sft": sft_info}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def git_revision() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "uncommitted_changes": dirty}
    except Exception:
        return {"commit": None, "uncommitted_changes": None}


# --------------------------------------------------------------------------- command line

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="Output of sft_data.py")
    p.add_argument("--out-dir", type=Path, required=True, help="New, empty run directory")
    p.add_argument("--base-checkpoint", type=Path, default=DEFAULT_BASE)
    p.add_argument("--loss-on", choices=("assistant", "all"), default="assistant")
    p.add_argument("--max-train-conversations", type=int, default=None,
                   help="Use the first N conversations of the (already shuffled) train split")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--upsample", action="append", metavar="SOURCE=FACTOR",
                   help="See every conversation of SOURCE FACTOR times per epoch (repeatable), "
                        "e.g. --upsample smol-contraints=4")
    p.add_argument("--total-updates", type=int, default=None,
                   help="Fix the number of updates (equal compute): extra packed rows are dropped at random; "
                        "error if there are fewer rows than needed")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Stop after N updates (smoke tests); the schedule is still computed for the full run")
    p.add_argument("--micro-batch", type=int, default=16, help="Packed 2048-token rows per forward pass")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--lr-scale", type=float, default=0.1,
                   help="Multiplier of the pretraining peak LRs (AdamW 6e-4, Muon 8e-4)")
    p.add_argument("--lr", type=float, default=PRETRAIN_ADAMW_LR, help=argparse.SUPPRESS)
    p.add_argument("--muon-lr", type=float, default=PRETRAIN_MUON_LR, help=argparse.SUPPRESS)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=0,
                   help="Updates between evaluations (0: ten evaluations per run)")
    p.add_argument("--dev-eval-conversations", type=int, default=1000)
    p.add_argument("--l2-eval-sequences", type=int, default=128)
    p.add_argument("--l2-data-dir", type=Path, default=DEFAULT_L2_DIR)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--sample-prompt", default="Write a short poem about the sea.",
                   help="Greedy chat sample printed before and after training ('' to skip)")
    p.add_argument("--sample-tokens", type=int, default=96)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="torch.compile the decoder (default: on for CUDA)")
    p.add_argument("--attn", choices=("auto", "flash", "sdpa"), default="auto")
    p.add_argument("--loss-backend", choices=("auto", "torch", "liger", "chunked"), default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args(argv)
    for name in ("epochs", "micro_batch", "grad_accum", "dev_eval_conversations", "log_every"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        p.error("--max-steps must be positive")
    if args.total_updates is not None and args.total_updates < 1:
        p.error("--total-updates must be positive")
    try:
        args.upsample = parse_upsample(args.upsample)
    except ValueError as error:
        p.error(str(error))
    if args.l2_eval_sequences < 0 or args.eval_every < 0 or args.sample_tokens < 0:
        p.error("evaluation sizes must be non-negative")
    if args.lr_scale <= 0 or not 0 <= args.warmup_frac < 1:
        p.error("--lr-scale must be positive and --warmup-frac in [0, 1)")
    return args


def main(argv: Optional[Sequence[str]] = None) -> dict:
    args = parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        sys.exit(f"Refusing to overwrite non-empty {args.out_dir}; choose a new --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if args.compile is None:
        args.compile = device.type == "cuda"

    # ---- data
    meta_path = args.data_dir / "metadata.json"
    data_meta = json.loads(meta_path.read_text())
    if data_meta.get("format_version") != 1 or data_meta.get("tokenizer_sha256") != TOKENIZER_SHA256:
        raise ValueError(f"{args.data_dir} was not prepared by sft_data.py with the frozen tokenizer")
    chat = data_meta["chat_tokens"]

    # ---- model
    base_config, base_weights, base_info = load_base(args.base_checkpoint)
    cfg = MiniPLEConfig.from_checkpoint(base_config)
    cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = args.attn, args.loss_backend, False
    model = MiniPLE(cfg)
    model.load_state_dict(base_weights, strict=True)
    del base_weights
    model.to(device).train()
    n_params = model.num_parameters()
    base_info["sha256"] = sha256_file(args.base_checkpoint)
    capacity = cfg.max_seq_len + 1

    train_data = PackedConversations(args.data_dir, "train", capacity=capacity, pad_id=chat["bos"],
                                     loss_on=args.loss_on, limit=args.max_train_conversations)
    dev_data = PackedConversations(args.data_dir, "dev", capacity=capacity, pad_id=chat["bos"],
                                   loss_on="assistant", limit=args.dev_eval_conversations)
    dev_rows = dev_data.plan()
    rows_per_update = args.micro_batch * args.grad_accum
    sources_path = args.data_dir / "train_sources.json"
    sources = load_sources(args.data_dir, "train", train_data.count) if (
        args.upsample or sources_path.exists()) else None
    plans = []
    for epoch in range(args.epochs):
        order = epoch_order(train_data.count, sources, args.upsample, args.seed, epoch)
        plan = train_data.plan(order)
        random.Random(args.seed + 1000 + epoch).shuffle(plan)
        plans.extend(plan)
    real_tokens = sum(int(train_data.lengths[c]) for row in plans for c in row)
    packing_efficiency = real_tokens / max(1, len(plans) * capacity)
    total_steps = len(plans) // rows_per_update
    if total_steps < 1:
        raise ValueError(f"Only {len(plans)} packed rows; need at least {rows_per_update} "
                         "(lower --micro-batch/--grad-accum or use more conversations)")
    if args.total_updates is not None:
        if args.total_updates > total_steps:
            raise ValueError(f"--total-updates {args.total_updates} needs {args.total_updates * rows_per_update} "
                             f"packed rows but only {len(plans)} exist ({total_steps} updates)")
        total_steps = args.total_updates  # rows are already shuffled: the dropped tail is a random subset
    dropped_rows = len(plans) - total_steps * rows_per_update
    plans = plans[:total_steps * rows_per_update]
    run_steps = min(total_steps, args.max_steps or total_steps)
    warmup_steps = max(1, round(args.warmup_frac * total_steps))
    eval_every = args.eval_every or max(1, total_steps // 10)
    tokens_per_step = rows_per_update * cfg.max_seq_len
    mixture = mixture_stats(plans, sources, train_data.lengths) if sources is not None else None

    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type in {"cuda", "mps"} and dtype == torch.float16))
    decoder = torch.compile(model._decoder, dynamic=False) if args.compile else model._decoder

    tokenizer = None
    if args.sample_prompt:
        from sft_data import load_tokenizer  # needs the `tokenizers` package
        tokenizer, _ = load_tokenizer(args.l2_data_dir)
    val_path = args.l2_data_dir / "val_l2.bin"
    if args.l2_eval_sequences:
        verify_validation_reference(val_path, VALIDATION_TOKENS)

    run_config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "base_checkpoint": base_info, "model_config": asdict(cfg), "parameters": n_params,
        "data": {"dir": str(args.data_dir), "metadata_sha256": sha256_file(meta_path),
                 "dataset": data_meta.get("dataset"), "train_conversations": train_data.count,
                 "train_tokens_per_epoch": int(sum(train_data.lengths)),
                 "dev_eval_conversations": dev_data.count},
        "packing": {"rows": len(plans) + dropped_rows, "rows_per_update": rows_per_update,
                    "dropped_rows": dropped_rows, "efficiency": packing_efficiency},
        "mixture": {"upsample": args.upsample, "total_updates": args.total_updates, "seen_by_source": mixture},
        "schedule": {"total_steps": total_steps, "run_steps": run_steps, "warmup_steps": warmup_steps,
                     "eval_every": eval_every, "tokens_per_step": tokens_per_step,
                     "adamw_peak_lr": args.lr * args.lr_scale,
                     "muon_peak_lr": args.muon_lr * args.lr_scale if args.optimizer == "muon" else None},
        "device": str(device), "dtype": str(dtype), "torch_version": torch.__version__,
        "code": git_revision(), "script_sha256": sha256_file(Path(__file__)),
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"device {device}, dtype {dtype}, parameters {n_params:,}, compile {args.compile}")
    print(f"train: {train_data.count:,} conversations x {args.epochs} epoch(s) -> {len(plans) + dropped_rows:,} rows, "
          f"packing efficiency {run_config['packing']['efficiency']:.1%}")
    print(f"updates: {total_steps:,} ({rows_per_update} rows = {tokens_per_step:,} token slots each), "
          f"warmup {warmup_steps}, running {run_steps}; loss on {args.loss_on}")
    if args.upsample or args.total_updates:
        print(f"mixture: upsample {args.upsample or 'none'}, dropped rows {dropped_rows:,}")
        for name, stats in (mixture or {}).items():
            print(f"  {name:28s} {stats['conversations']:8,} seen ({stats['unique_conversations']:,} unique) "
                  f"| {stats['token_share']:6.1%} of tokens")

    def run_evaluation(step: int) -> dict:
        record = {"dev": evaluate_masked(model, dev_data, dev_rows, args.micro_batch, device, dtype)}
        if args.l2_eval_sequences:
            record["l2_loss"] = evaluate_l2(model, val_path, args.l2_eval_sequences, device, dtype)
        print(f"  [eval step {step}] dev answer loss {record['dev']['loss']:.4f}"
              + (f" | L2 loss {record['l2_loss']:.4f}" if "l2_loss" in record else ""))
        log_metrics(args.out_dir, "evaluation", step=step, **record)
        return record

    def run_sample(label: str) -> Optional[dict]:
        if tokenizer is None:
            return None
        prompt = [chat["bos"], chat["user_start"],
                  *tokenizer.encode(args.sample_prompt, add_special_tokens=False).ids,
                  chat["user_end"], chat["assistant_start"]]
        reply, stopped = greedy_reply(model, prompt, chat["assistant_end"], args.sample_tokens, device, dtype)
        text = tokenizer.decode(reply, skip_special_tokens=False)
        print(f"  [sample {label}] {text!r}{'' if stopped else ' (no <|assistant_end|>)'}")
        log_metrics(args.out_dir, "sample", label=label, prompt=args.sample_prompt, reply=text, stopped=stopped)
        return {"reply": text, "stopped": stopped}

    log_metrics(args.out_dir, "start", total_steps=total_steps, run_steps=run_steps)
    first_eval = run_evaluation(0)
    first_sample = run_sample("before")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    window = {"loss": 0.0, "targets": 0, "tokens": 0, "steps": 0, "start": time.perf_counter()}
    last_eval = first_eval
    peak_memory = 0.0
    for step in range(run_steps):
        factor = lr_factor(step, total_steps, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        update_rows = plans[step * rows_per_update:(step + 1) * rows_per_update]
        micro = []
        for i in range(args.grad_accum):
            micro.append(train_data.build(update_rows[i * args.micro_batch:(i + 1) * args.micro_batch]))
        update_targets = int(sum(int(masks[:, 1:].sum()) for _, masks in micro))
        loss_total = 0.0
        for tokens, masks in micro:
            x, y, m = to_batch(tokens, masks, device)
            with autocast_context(device, dtype):
                loss_sum, _ = masked_loss_sum(model, decoder, x, y, m)
            scaler.scale(loss_sum / update_targets).backward()
            loss_total += float(loss_sum.detach())
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip,
                                                   error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        window["loss"] += loss_total
        window["targets"] += update_targets
        window["tokens"] += sum(int(train_data.lengths[c]) for row in update_rows for c in row)
        window["steps"] += 1
        done = step + 1
        if done % args.log_every == 0 or done == 1 or done == run_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak_memory = max(peak_memory, torch.cuda.max_memory_allocated() / 2**30)
            elapsed = time.perf_counter() - window["start"]
            loss = window["loss"] / max(1, window["targets"])
            tok_s = window["tokens"] / max(elapsed, 1e-9)
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"step {done:6d}/{run_steps} | loss {loss:.4f} | lr {lr_now:.2e} | "
                  f"grad {float(grad_norm):.2f} | {tok_s:,.0f} tok/s"
                  + (f" | peak {peak_memory:.2f} GiB" if device.type == "cuda" else ""))
            log_metrics(args.out_dir, "train", step=done, loss=loss, lr=lr_now, grad_norm=float(grad_norm),
                        target_tokens=window["targets"], tokens_per_second=tok_s, peak_memory_gib=peak_memory)
            window.update(loss=0.0, targets=0, tokens=0, steps=0, start=time.perf_counter())
        if done % eval_every == 0 or done == run_steps:
            last_eval = run_evaluation(done)

    last_sample = run_sample("after")
    final_path = args.out_dir / "final.pt"
    sft_info = {"base_checkpoint": base_info, "data_metadata_sha256": run_config["data"]["metadata_sha256"],
                "loss_on": args.loss_on, "updates": run_steps, "total_planned_updates": total_steps,
                "train_conversations": train_data.count, "epochs": args.epochs,
                "upsample": args.upsample, "total_updates": args.total_updates}
    save_checkpoint(final_path, model, run_steps - 1, tokens_per_step, sft_info)
    seconds = time.time() - started
    summary = {
        "out_dir": str(args.out_dir), "checkpoint": str(final_path), "checkpoint_sha256": sha256_file(final_path),
        "loss_on": args.loss_on, "lr_scale": args.lr_scale, "optimizer": args.optimizer,
        "updates": run_steps, "completed_full_schedule": run_steps == total_steps,
        "train_conversations": train_data.count, "epochs": args.epochs,
        "upsample": args.upsample, "dropped_rows": dropped_rows,
        "train_token_slots": run_steps * tokens_per_step,
        "before": {"evaluation": first_eval, "sample": first_sample},
        "after": {"evaluation": last_eval, "sample": last_sample},
        "peak_memory_gib": peak_memory, "seconds": round(seconds, 1), "gpu_hours": round(seconds / 3600, 3),
        "pretraining_tokens_inherited": base_info.get("pretraining_tokens"), "parameters": n_params,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log_metrics(args.out_dir, "complete", step=run_steps, checkpoint=str(final_path), seconds=seconds)
    print(f"saved {final_path} ({seconds / 60:.1f} min)")
    return summary


if __name__ == "__main__":
    main()
