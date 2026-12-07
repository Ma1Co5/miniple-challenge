#!/bin/bash
# Second training seed (1338) for the two recipes of the third experiment:
# SFT-vincoli x4 (control) and SFT-sintetici (treatment). Same data, same synthetic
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

echo "=== 0. Risultati seed 1337 copiati dal Mac ==="
for d in base50b sft_constraints4 sft_synth; do
  for f in ifeval_responses.jsonl report.json; do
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

echo "=== 4. Dati originali (devono essere identici a quelli del seed 1337) ==="
[ -f eval/ifeval_prompts.jsonl ] || python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'domande salvate')"
[ -f data/sft_smoltalk/metadata.json ] || python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl

echo "=== 5. Dati sintetici (stessi 10.000 esempi del seed 1337) ==="
[ -f data/sft_synth/metadata.json ] || python sft_synth.py --src data/sft_smoltalk --out data/sft_synth --n 10000 \
    --exclude-prompts eval/ifeval_prompts.jsonl --exclude-prompts eval/fixed_prompts.jsonl
python - <<'PY'
import json
for d, conv, tokens in (("data/sft_smoltalk", 423699, 339188628), ("data/sft_synth", 433699, 342255088)):
    m = json.load(open(f"{d}/metadata.json"))["splits"]
    got = (m["train"]["conversations"], m["train"]["tokens"], m["dev"]["conversations"], m["test"]["conversations"])
    print(d, got)
    assert got == (conv, tokens, 11246, 11492), f"{d}: dati diversi da quelli del seed 1337"
print("dati identici al seed 1337 (conversazioni e token)")
PY

train_eval() {  # train_eval <nome> <data-dir> <opzioni upsample...>
  local name=$1 data=$2; shift 2
  echo "=== Training $name (seed $SEED, $UPDATES aggiornamenti) ==="
  if [ -f runs/$name/summary.json ]; then echo "--- runs/$name gia' finito, salto"; else
    rm -rf runs/$name
    python sft_train.py --data-dir $data --out-dir runs/$name --loss-on assistant --lr-scale 0.3 \
        "$@" --total-updates $UPDATES --seed $SEED
  fi
  echo "=== Valutazione $name ==="
  local out=runs/eval/$name
  [ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint runs/$name/final.pt --out-dir $out --data-dir data/sft_smoltalk; }
  [ -f $out/l2_validation.json ] || python scripts/evaluate_loss.py --checkpoint runs/$name/final.pt --out $out/l2_validation.json
  [ -f $out/benchmarks.json ] || python scripts/evaluate.py --checkpoint runs/$name/final.pt --data-dir baselines/validation --out $out/benchmarks.json
  local fixed=runs/eval/fixed_$name
  [ -f $fixed/fixed_prompts.jsonl ] || { rm -rf $fixed; python sft_eval.py --checkpoint runs/$name/final.pt --out-dir $fixed \
      --data-dir data/sft_smoltalk --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl; }
}
echo "=== 6. Controllo: vincoli x4, seed $SEED ==="
train_eval $C data/sft_smoltalk --upsample smol-contraints=4
echo "=== 7. Trattamento: vincoli x4 + sintetici x2, seed $SEED ==="
train_eval $S data/sft_synth --upsample smol-contraints=4 --upsample synth-constraints=2

echo "=== 8. Confronti ==="
echo "--- seed $SEED: sintetici contro vincoli x4"
python sft_eval.py --compare runs/eval/$S runs/eval/$C
python ifeval_analysis.py --compare runs/eval/$S runs/eval/$C
echo "--- rumore del training: stessa ricetta, seed diverso"
python sft_eval.py --compare runs/eval/$C runs/eval/sft_constraints4
python sft_eval.py --compare runs/eval/$S runs/eval/sft_synth
echo "--- media dei due seed (confronto principale pre-registrato)"
python ifeval_analysis.py --seeds runs/eval/sft_synth,runs/eval/$S runs/eval/sft_constraints4,runs/eval/$C \
    --out runs/eval/seeds_comparison.json
dirs="runs/eval/fixed_$C runs/eval/fixed_$S"
for d in fixed_sft_constraints4 fixed_sft_synth; do [ -f runs/eval/$d/fixed_prompts.jsonl ] && dirs="runs/eval/$d $dirs"; done
python fixed_prompts.py check $dirs --out runs/eval/fixed_prompts_checks_seeds.json

echo "=== 9. Tabella ==="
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
          f"si ferma {i['stopping']['stopped_with_assistant_end']:.1%}")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))
def cmp(a, b, label):
    c = json.load(open(f"runs/eval/compare_{a}_vs_{b}.json"))["prompt_level_strict_acc"]
    print(f"  {label:48s} {c['difference']:+.3f} (IC 95% {c['ci95'][0]:+.3f} .. {c['ci95'][1]:+.3f})")
print("== IFEval prompt strict")
cmp("sft_synth_s1338", "sft_constraints4_s1338", "seed 1338: sintetici - vincoli x4")
cmp("sft_constraints4_s1338", "sft_constraints4", "rumore: vincoli x4, seed 1338 - seed 1337")
cmp("sft_synth_s1338", "sft_synth", "rumore: sintetici, seed 1338 - seed 1337")
g = json.load(open("runs/eval/categories_sft_synth_s1338_vs_sft_constraints4_s1338.json"))
for k in ("prereg_treated", "prereg_control"):
    print(f"  seed 1338, istruzioni {k:15s} {g[k]['acc_b']:.3f} -> {g[k]['acc_a']:.3f} | {g[k]['difference']:+.3f} (IC 95% {g[k]['ci95'][0]:+.3f} .. {g[k]['ci95'][1]:+.3f})")
s = json.load(open("runs/eval/seeds_comparison.json"))
print("== Media dei due seed (confronto principale)")
for k in ("prompt_level_strict", "prereg_treated", "prereg_control", "all_instructions"):
    r = s[k]
    print(f"  {k:20s} {r['acc_b']:.3f} -> {r['acc_a']:.3f} | {r['difference']:+.3f} (IC 95% {r['ci95'][0]:+.3f} .. {r['ci95'][1]:+.3f})")
print("== 38 prompt pre-registrati (controlli automatici)")
for r in json.load(open("runs/eval/fixed_prompts_checks_seeds.json")):
    groups = " | ".join(f"{k} {v['passed']}/{v['prompts']}" for k, v in r["by_group"].items())
    print(f"  {r['run']:30s} strict {r['strict_pass']:.3f} | si ferma {r['stopped_with_assistant_end']:.0%} | {groups}")
PY
echo "=== TUTTO FINITO ==="
