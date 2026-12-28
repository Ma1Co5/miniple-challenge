#!/bin/bash
# Second training seed (1338) for the two recipes of the third experiment:
# SFT-constraints x4 (control) and SFT-synthetic (treatment). Same data, same synthetic
# examples, same updates; only --seed changes (order of the conversations and of the
# packed rows). Then the full evaluation, the seed-1338 comparison, the seed-to-seed
# noise of each recipe and the comparison averaged over both seeds.
# Stops at the first error; run it again to resume (finished parts are skipped).
#   nohup bash run_seed.sh >> runs/run_seed.log 2>&1 &
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=60  # avoid stuck downloads
REVISION=f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc
SEED=1338
UPDATES=5589
C=sft_constraints4_s$SEED
S=sft_synth_s$SEED

echo "=== 0. Seed-1337 results copied from the Mac ==="
for d in base50b sft_constraints4 sft_synth; do
  for f in ifeval_responses.jsonl report.json; do
    [ -f runs/eval/$d/$f ] || { echo "ERROR: missing runs/eval/$d/$f (upload runs/eval from the Mac)"; exit 1; }
  done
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

echo "=== 4. Original data (must be identical to seed 1337) ==="
[ -f eval/ifeval_prompts.jsonl ] || python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'prompts saved')"
[ -f data/sft_smoltalk/metadata.json ] || python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl

echo "=== 5. Synthetic data (same 10,000 examples as seed 1337) ==="
[ -f data/sft_synth/metadata.json ] || python sft_synth.py --src data/sft_smoltalk --out data/sft_synth --n 10000 \
    --exclude-prompts eval/ifeval_prompts.jsonl --exclude-prompts eval/fixed_prompts.jsonl
python - <<'PY'
import json
for d, conv, tokens in (("data/sft_smoltalk", 423699, 339188628), ("data/sft_synth", 433699, 342255088)):
    m = json.load(open(f"{d}/metadata.json"))["splits"]
    got = (m["train"]["conversations"], m["train"]["tokens"], m["dev"]["conversations"], m["test"]["conversations"])
    print(d, got)
    assert got == (conv, tokens, 11246, 11492), f"{d}: data differ from seed 1337"
print("data identical to seed 1337 (conversations and tokens)")
PY

train_eval() {  # train_eval <name> <data-dir> <upsample options...>
  local name=$1 data=$2; shift 2
  echo "=== Training $name (seed $SEED, $UPDATES updates) ==="
  if [ -f runs/$name/summary.json ]; then echo "--- runs/$name already finished, skipping"; else
    rm -rf runs/$name
    python sft_train.py --data-dir $data --out-dir runs/$name --loss-on assistant --lr-scale 0.3 \
        "$@" --total-updates $UPDATES --seed $SEED
  fi
  echo "=== Evaluation $name ==="
  local out=runs/eval/$name
  [ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint runs/$name/final.pt --out-dir $out --data-dir data/sft_smoltalk; }
  [ -f $out/l2_validation.json ] || python scripts/evaluate_loss.py --checkpoint runs/$name/final.pt --out $out/l2_validation.json
  [ -f $out/benchmarks.json ] || python scripts/evaluate.py --checkpoint runs/$name/final.pt --data-dir baselines/validation --out $out/benchmarks.json
  local fixed=runs/eval/fixed_$name
  [ -f $fixed/fixed_prompts.jsonl ] || { rm -rf $fixed; python sft_eval.py --checkpoint runs/$name/final.pt --out-dir $fixed \
      --data-dir data/sft_smoltalk --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl; }
}
echo "=== 6. Control: constraints x4, seed $SEED ==="
train_eval $C data/sft_smoltalk --upsample smol-contraints=4
echo "=== 7. Treatment: constraints x4 + synthetic x2, seed $SEED ==="
train_eval $S data/sft_synth --upsample smol-contraints=4 --upsample synth-constraints=2

echo "=== 8. Comparisons ==="
echo "--- seed $SEED: synthetic vs constraints x4"
python sft_eval.py --compare runs/eval/$S runs/eval/$C
python ifeval_analysis.py --compare runs/eval/$S runs/eval/$C
echo "--- training noise: same recipe, different seed"
python sft_eval.py --compare runs/eval/$C runs/eval/sft_constraints4
python sft_eval.py --compare runs/eval/$S runs/eval/sft_synth
echo "--- mean of the two seeds (main preregistered comparison)"
python ifeval_analysis.py --seeds runs/eval/sft_synth,runs/eval/$S runs/eval/sft_constraints4,runs/eval/$C \
    --out runs/eval/seeds_comparison.json
dirs="runs/eval/fixed_$C runs/eval/fixed_$S"
for d in fixed_sft_constraints4 fixed_sft_synth; do [ -f runs/eval/$d/fixed_prompts.jsonl ] && dirs="runs/eval/$d $dirs"; done
python fixed_prompts.py check $dirs --out runs/eval/fixed_prompts_checks_seeds.json

echo "=== 9. Table ==="
python - <<'PY' | tee runs/eval/tabella_seed.txt
import json
names = ("sft_constraints4", "sft_constraints4_s1338", "sft_synth", "sft_synth_s1338")
for name in names:
    r = json.load(open(f"runs/eval/{name}/report.json"))
    l2 = json.load(open(f"runs/eval/{name}/l2_validation.json"))["loss"]
    b = json.load(open(f"runs/eval/{name}/benchmarks.json"))["results"]
    i = r["ifeval"]
    print(f"== {name}")
    print(f"  test answer loss {r['test_loss']['loss']:.4f} | L2 {l2:.4f}")
    print(f"  IFEval prompt strict {i['prompt_level_strict_acc']:.3f} loose {i['prompt_level_loose_acc']:.3f} | "
          f"inst strict {i['inst_level_strict_acc']:.3f} loose {i['inst_level_loose_acc']:.3f} | "
          f"stopped {i['stopping']['stopped_with_assistant_end']:.1%}")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))
def cmp(a, b, label):
    c = json.load(open(f"runs/eval/compare_{a}_vs_{b}.json"))["prompt_level_strict_acc"]
    print(f"  {label:48s} {c['difference']:+.3f} (95% CI {c['ci95'][0]:+.3f} .. {c['ci95'][1]:+.3f})")
print("== IFEval prompt strict")
cmp("sft_synth_s1338", "sft_constraints4_s1338", "seed 1338: synthetic - constraints x4")
cmp("sft_constraints4_s1338", "sft_constraints4", "noise: constraints x4, seed 1338 - seed 1337")
cmp("sft_synth_s1338", "sft_synth", "noise: synthetic, seed 1338 - seed 1337")
g = json.load(open("runs/eval/categories_sft_synth_s1338_vs_sft_constraints4_s1338.json"))
for k in ("prereg_treated", "prereg_control"):
    print(f"  seed 1338, instructions {k:15s} {g[k]['acc_b']:.3f} -> {g[k]['acc_a']:.3f} | {g[k]['difference']:+.3f} (95% CI {g[k]['ci95'][0]:+.3f} .. {g[k]['ci95'][1]:+.3f})")
s = json.load(open("runs/eval/seeds_comparison.json"))
print("== Mean of the two seeds (main comparison)")
for k in ("prompt_level_strict", "prereg_treated", "prereg_control", "all_instructions"):
    r = s[k]
    print(f"  {k:20s} {r['acc_b']:.3f} -> {r['acc_a']:.3f} | {r['difference']:+.3f} (95% CI {r['ci95'][0]:+.3f} .. {r['ci95'][1]:+.3f})")
print("== 38 preregistered prompts (automatic checks)")
for r in json.load(open("runs/eval/fixed_prompts_checks_seeds.json")):
    groups = " | ".join(f"{k} {v['passed']}/{v['prompts']}" for k, v in r["by_group"].items())
    print(f"  {r['run']:30s} strict {r['strict_pass']:.3f} | stopped {r['stopped_with_assistant_end']:.0%} | {groups}")
PY
echo "=== ALL DONE ==="
