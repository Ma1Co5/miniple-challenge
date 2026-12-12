"""Test answer loss without the near-duplicate test conversations (track E, near-duplicate check).

near_duplicates.py flagged 44 of the 11,492 test conversations as near duplicates of training
conversations (data/sft_smoltalk/test_clean_indices.json lists the 11,448 others). This script
evaluates every checkpoint on those 44 conversations only and derives the loss on the clean
11,448 from the official full-test result in runs/eval/<model>/report.json:

    clean = (L_all * N_all - L_near * N_near) / (N_all - N_near)      (N = answer target tokens)

The 44 conversations hold about 0.4% of the test answer tokens, so a small numerical difference
between this machine and the RTX 3090 (BF16) that produced L_all moves the clean loss by
well under 0.0001. Uses the same packing, mask and masked loss as sft_eval.py.

    python test_loss_clean.py                 # all models, device auto (mps > cpu)
    python test_loss_clean.py --device cpu --models sft_assistant base50b
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from sft_eval import load_model
from sft_train import PackedConversations, evaluate_masked

MODELS = {  # eval folder -> checkpoint
    "base50b": "baselines/50b/final_l3_mix.pt",
    "sft_assistant": "runs/sft_assistant/final.pt",
    "sft_all": "runs/sft_all/final.pt",
    "sft_constraints4": "runs/sft_constraints4/final.pt",
    "sft_constraints4_s1338": "runs/sft_constraints4_s1338/final.pt",
    "sft_synth": "runs/sft_synth/final.pt",
    "sft_synth_s1338": "runs/sft_synth_s1338/final.pt",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data/sft_smoltalk"))
    p.add_argument("--eval-dir", type=Path, default=Path("runs/eval"))
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("runs/eval/test_loss_clean.json"))
    args = p.parse_args()
    if args.device == "auto":
        args.device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(args.device)
    dtype = torch.float32  # full precision on cpu/mps; L_all came from BF16 autocast on CUDA

    meta = json.loads((args.data_dir / "metadata.json").read_text())
    clean = set(json.loads((args.data_dir / "test_clean_indices.json").read_text()))
    n_test = meta["splits"]["test"]["conversations"]
    near = [i for i in range(n_test) if i not in clean]
    test = PackedConversations(args.data_dir, "test", capacity=2049, pad_id=meta["chat_tokens"]["bos"],
                               loss_on="assistant")
    results = {"near_duplicate_conversations": len(near), "clean_conversations": len(clean),
               "device": str(device), "dtype": str(dtype), "models": {}}
    for name in args.models:
        t0 = time.time()
        report = json.loads((args.eval_dir / name / "report.json").read_text())["test_loss"]
        if report.get("conversations") != n_test:
            raise ValueError(f"{name}: official test loss is not on the full test split")
        checkpoint = Path(MODELS[name])
        if not checkpoint.exists():
            print(f"{name:24s} skipped: {checkpoint} not found", flush=True)
            continue
        model, _ = load_model(checkpoint, device)
        with torch.no_grad():
            nd = evaluate_masked(model, test, test.plan(near), 4, device, dtype)
        del model
        n_all, l_all = report["target_tokens"], report["loss"]
        n_nd, l_nd = nd["target_tokens"], nd["loss"]
        l_clean = (l_all * n_all - l_nd * n_nd) / (n_all - n_nd)
        results["models"][name] = {"all": round(l_all, 5), "near_duplicates": round(l_nd, 5),
                                   "clean": round(l_clean, 5), "clean_minus_all": round(l_clean - l_all, 5),
                                   "target_tokens_all": n_all, "target_tokens_near": n_nd}
        print(f"{name:24s} all {l_all:.4f} | near-dup {l_nd:.4f} | clean {l_clean:.4f} "
              f"({l_clean - l_all:+.5f})  {time.time() - t0:.0f}s", flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
