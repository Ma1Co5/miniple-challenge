#!/bin/bash
# Second training seed (1338) for the main experiment (preregistered in PROPOSAL.md on 14/12/2026):
# SFT-risposte (loss on assistant tokens) and SFT-tutto (loss on all tokens). Same data, same
# hyperparameters, one epoch (5,589 updates); only --seed changes. Then the full evaluation,
# the seed-1338 comparison, the seed-to-seed noise and the comparison averaged over both seeds.
# Stops at the first error; run it again to resume (finished parts are skipped).
#   nohup bash run_seed_exp1.sh >> runs/run_seed_exp1.log 2>&1 &
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=60  # avoid stuck downloads
REVISION=f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc
SEED=1338
A=sft_assistant_s$SEED
L=sft_all_s$SEED

echo "=== 0. Risultati del seed 1337 copiati dal Mac ==="
for d in sft_assistant sft_all; do
  for f in ifeval_responses.jsonl report.json l2_validation.json benchmarks.json; do
    [ -f runs/eval/$d/$f ] || { echo "ERRORE: manca runs/eval/$d/$f (carica la cartella runs/eval dal Mac)"; exit 1; }
  done
done
echo "OK"

echo "=== 1. Controllo GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 3090" || { echo "ERRORE: la GPU non e' una RTX 3090"; exit 1; }

echo "=== 2. Librerie di valutazione ==="
pip install -q -r requirements-eval.txt langdetect immutabledict nltk

echo "=== 3. Modello base 50B ==="
[ -f baselines/50b/final_l3_mix.pt ] || python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b

echo "=== 4. Dati (devono essere identici a quelli del seed 1337) ==="
[ -f eval/ifeval_prompts.jsonl ] || python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'domande salvate')"
[ -f data/sft_smoltalk/metadata.json ] || python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl
python - <<'PY'
import json
m = json.load(open("data/sft_smoltalk/metadata.json"))["splits"]
got = (m["train"]["conversations"], m["train"]["tokens"], m["dev"]["conversations"], m["test"]["conversations"])
print(got)
assert got == (423699, 339188628, 11246, 11492), "dati diversi da quelli del seed 1337"
print("dati identici al seed 1337")
PY

train_eval() {  # train_eval <nome> <loss-on>
  local name=$1 loss=$2 ckpt=runs/$1/final.pt out=runs/eval/$1
  echo "=== Training $name (loss su: $loss, seed $SEED) ==="
  if [ -f runs/$name/summary.json ]; then echo "--- runs/$name gia' finito, salto"; else
    rm -rf runs/$name
    python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/$name --loss-on $loss --lr-scale 0.3 --seed $SEED
  fi
  echo "=== Valutazione $name ==="
  [ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint $ckpt --out-dir $out --data-dir data/sft_smoltalk; }
  [ -f $out/l2_validation.json ] || python scripts/evaluate_loss.py --checkpoint $ckpt --out $out/l2_validation.json
  [ -f $out/benchmarks.json ] || python scripts/evaluate.py --checkpoint $ckpt --data-dir baselines/validation --out $out/benchmarks.json
  local fixed=runs/eval/fixed_$name
  [ -f $fixed/fixed_prompts.jsonl ] || { rm -rf $fixed; python sft_eval.py --checkpoint $ckpt --out-dir $fixed \
      --data-dir data/sft_smoltalk --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl; }
}
echo "=== 5. Training e valutazione dei due bracci ==="
train_eval $A assistant
train_eval $L all

echo "=== 6. Confronti ==="
python sft_eval.py --compare runs/eval/$A runs/eval/$L
python ifeval_analysis.py --compare runs/eval/$A runs/eval/$L
python sft_eval.py --compare runs/eval/$A runs/eval/sft_assistant
python sft_eval.py --compare runs/eval/$L runs/eval/sft_all
python ifeval_analysis.py --seeds runs/eval/sft_assistant,runs/eval/$A runs/eval/sft_all,runs/eval/$L \
    --out runs/eval/seeds_exp1_comparison.json
python ifeval_analysis.py runs/eval/$A runs/eval/$L --out runs/eval/ifeval_analysis_exp1_s1338.json > /dev/null

echo "=== 7. Tabella ==="
python - <<'PY' | tee runs/eval/tabella_seed_exp1.txt
import json
E = "runs/eval"
def load(p): return json.load(open(f"{E}/{p}"))
for name in ("sft_assistant", "sft_assistant_s1338", "sft_all", "sft_all_s1338"):
    r = load(f"{name}/report.json"); i = r["ifeval"]
    l2 = load(f"{name}/l2_validation.json")["loss"]; b = load(f"{name}/benchmarks.json")["results"]
    print(f"== {name}")
    print(f"  test answer loss {r['test_loss']['loss']:.4f} | L2 {l2:.4f}")
    print(f"  IFEval prompt strict {i['prompt_level_strict_acc']:.3f} loose {i['prompt_level_loose_acc']:.3f} | "
          f"inst strict {i['inst_level_strict_acc']:.3f} loose {i['inst_level_loose_acc']:.3f} | si ferma {i['stopping']['stopped_with_assistant_end']:.1%}")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))
def cmp(a, b, label):
    c = load(f"compare_{a}_vs_{b}.json")["prompt_level_strict_acc"]
    print(f"  {label:48s} {c['difference']:+.3f} (IC 95% {c['ci95'][0]:+.3f} .. {c['ci95'][1]:+.3f})")
print("== IFEval prompt strict")
cmp("sft_assistant", "sft_all", "seed 1337: risposte - tutto")
cmp("sft_assistant_s1338", "sft_all_s1338", "seed 1338: risposte - tutto")
cmp("sft_assistant_s1338", "sft_assistant", "rumore: risposte, seed 1338 - seed 1337")
cmp("sft_all_s1338", "sft_all", "rumore: tutto, seed 1338 - seed 1337")
s = load("seeds_exp1_comparison.json")
print("== Media dei due seed (confronto principale pre-registrato)")
for k in ("prompt_level_strict", "all_instructions"):
    r = s[k]
    print(f"  {k:20s} {r['acc_b']:.3f} -> {r['acc_a']:.3f} | {r['difference']:+.3f} (IC 95% {r['ci95'][0]:+.3f} .. {r['ci95'][1]:+.3f})")
PY
echo "=== TUTTO FINITO ==="
