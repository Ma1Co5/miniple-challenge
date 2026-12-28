#!/bin/bash
# Follow-up experiment (track E): constraint data (smol-contraints) seen 4 times,
# same compute as the control run sft_assistant (5,589 updates), then the full
# evaluation and the comparison with the control and the base model.
# Stops at the first error; run it again to resume (finished parts are skipped).
#   nohup bash run_improve.sh >> runs/run_improve.log 2>&1 &
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate
REVISION=f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc
RUN=sft_constraints4
CONTROL_UPDATES=5589

echo "=== 0. Control results copied from the Mac ==="
for f in runs/eval/sft_assistant/ifeval_responses.jsonl runs/eval/sft_assistant/report.json \
         runs/eval/base50b/ifeval_responses.jsonl; do
  [ -f "$f" ] || { echo "ERROR: missing $f (upload runs/eval from the Mac)"; exit 1; }
done
echo "OK"

echo "=== 1. GPU check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 3090" || { echo "ERROR: the GPU is not an RTX 3090"; exit 1; }

echo "=== 2. Evaluation libraries ==="
pip install -q -r requirements-eval.txt langdetect immutabledict nltk

echo "=== 3. 50B base model ==="
[ -f baselines/50b/final_l3_mix.pt ] || python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b

echo "=== 4. Data (same revision and exclusions as the control) ==="
if [ ! -f data/sft_smoltalk/metadata.json ]; then
  mkdir -p eval
  python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'prompts saved')"
  python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl
fi
python - <<'PY'
import json
m = json.load(open('data/sft_smoltalk/metadata.json'))['splits']
c = {k: m[k]['conversations'] for k in ('train', 'dev', 'test')}
print(c)
assert c == {'train': 423699, 'dev': 11246, 'test': 11492}, 'data differ from the control run'
print('train by source:', m['train']['by_source'])
PY

echo "=== 5. Training: smol-contraints x4, $CONTROL_UPDATES updates as in the control ==="
if [ -f runs/$RUN/summary.json ]; then
  echo "--- runs/$RUN already finished, skipping"
else
  rm -rf runs/$RUN
  python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/$RUN --loss-on assistant --lr-scale 0.3 \
      --upsample smol-contraints=4 --total-updates $CONTROL_UPDATES
fi

echo "=== 6. Full evaluation of the new model ==="
out=runs/eval/$RUN
[ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint runs/$RUN/final.pt --out-dir $out; }
[ -f $out/l2_validation.json ] || python scripts/evaluate_loss.py --checkpoint runs/$RUN/final.pt --out $out/l2_validation.json
[ -f $out/benchmarks.json ] || python scripts/evaluate.py --checkpoint runs/$RUN/final.pt --data-dir baselines/validation --out $out/benchmarks.json

echo "=== 7. Test loss by source for the control (only if its final.pt was uploaded) ==="
if [ -f runs/sft_assistant/final.pt ] && python - <<'PY'
import json, sys
from pathlib import Path
from train import sha256_file
ok = sha256_file(Path("runs/sft_assistant/final.pt")) == json.load(open("runs/sft_assistant/summary.json"))["checkpoint_sha256"]
print("sft_assistant/final.pt:", "OK" if ok else "differs from the trained checkpoint, skipping")
sys.exit(0 if ok else 1)
PY
then
  [ -f runs/eval/sft_assistant_testloss/report.json ] || { rm -rf runs/eval/sft_assistant_testloss
    python sft_eval.py --checkpoint runs/sft_assistant/final.pt --out-dir runs/eval/sft_assistant_testloss \
        --no-ifeval --test-generations 0; }
else
  echo "--- skipping (optional)"
fi

echo "=== 8. Statistical comparisons (IFEval, paired bootstrap) ==="
python sft_eval.py --compare runs/eval/$RUN runs/eval/sft_assistant
python sft_eval.py --compare runs/eval/$RUN runs/eval/base50b

echo "=== 9. Error analysis (prompt copying, categories, loops) ==="
dirs=""
for d in base50b sft_assistant sft_all $RUN; do [ -f runs/eval/$d/ifeval_responses.jsonl ] && dirs="$dirs runs/eval/$d"; done
python ifeval_analysis.py $dirs --out runs/eval/ifeval_analysis.json

echo "=== 10. Table ==="
python - <<'PY' | tee runs/eval/tabella_miglioramento.txt
import json, os
run = "sft_constraints4"
for name in ("base50b", "sft_assistant", "sft_all", run):
    if not os.path.exists(f"runs/eval/{name}/report.json"):
        continue
    r = json.load(open(f"runs/eval/{name}/report.json"))
    l2 = json.load(open(f"runs/eval/{name}/l2_validation.json"))["loss"]
    b = json.load(open(f"runs/eval/{name}/benchmarks.json"))["results"]
    i = r["ifeval"]
    print(f"== {name}")
    print(f"  test answer loss {r['test_loss']['loss']:.4f} | L2 {l2:.4f}")
    print(f"  IFEval prompt strict {i['prompt_level_strict_acc']:.3f} loose {i['prompt_level_loose_acc']:.3f} | "
          f"inst strict {i['inst_level_strict_acc']:.3f} loose {i['inst_level_loose_acc']:.3f}")
    print(f"  stop <|assistant_end|>: IFEval {i['stopping']['stopped_with_assistant_end']:.1%}, "
          f"test prompts {r['test_generations']['stopped_with_assistant_end']:.1%}")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))
print("== test answer loss by source")
reports = {"sft_assistant": "runs/eval/sft_assistant_testloss/report.json", run: f"runs/eval/{run}/report.json"}
by = {k: json.load(open(p))["test_loss"].get("by_source", {}) for k, p in reports.items() if os.path.exists(p)}
for source in sorted(set().union(*[set(v) for v in by.values()])):
    print(f"  {source:28s} " + " | ".join(f"{k} {v[source]['loss']:.4f}" for k, v in by.items() if source in v))
mix = json.load(open(f"runs/{run}/run_config.json"))["mixture"]["seen_by_source"]
print("== mixture seen by the new model")
for source, s in mix.items():
    print(f"  {source:28s} {s['conversations']:8,} examples ({s['unique_conversations']:,} unique) | {s['token_share']:.1%} of tokens")
PY
echo "=== ALL DONE ==="
