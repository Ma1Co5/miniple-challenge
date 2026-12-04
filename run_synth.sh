#!/bin/bash
# Third experiment (track E): synthetic rule-verified constraint examples added to the
# best SFT recipe (SFT-vincoli x4), same compute (5,589 updates); full evaluation;
# answers of every model to the preregistered prompt set (eval/fixed_prompts.jsonl).
# Stops at the first error; run it again to resume (finished parts are skipped).
#   nohup bash run_synth.sh >> runs/run_synth.log 2>&1 &
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate
REVISION=f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc
RUN=sft_synth
CONTROL=sft_constraints4
CONTROL_UPDATES=5589

echo "=== 0. Risultati precedenti copiati dal Mac ==="
for d in base50b sft_assistant sft_all $CONTROL; do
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

echo "=== 4. Dati originali (stessa revisione e stesse esclusioni) ==="
[ -f eval/ifeval_prompts.jsonl ] || python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'domande salvate')"
[ -f data/sft_smoltalk/metadata.json ] || python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl
python - <<'PY'
import json
m = json.load(open('data/sft_smoltalk/metadata.json'))['splits']
c = {k: m[k]['conversations'] for k in ('train', 'dev', 'test')}
print(c)
assert c == {'train': 423699, 'dev': 11246, 'test': 11492}, 'dati diversi da quelli dei run precedenti'
PY

echo "=== 5. Dati sintetici con vincoli (10.000 conversazioni, viste 2 volte nel training) ==="
[ -f data/sft_synth/metadata.json ] || python sft_synth.py --src data/sft_smoltalk --out data/sft_synth --n 10000 \
    --exclude-prompts eval/ifeval_prompts.jsonl --exclude-prompts eval/fixed_prompts.jsonl
python -c "import json; m=json.load(open('data/sft_synth/metadata.json'))['synthetic']; print(m['conversations'], 'conversazioni,', m['tokens'], 'token;', m['by_kind'])"

echo "=== 6. Training: vincoli x4 + sintetici x2, $CONTROL_UPDATES aggiornamenti come il controllo ==="
if [ -f runs/$RUN/summary.json ]; then
  echo "--- runs/$RUN gia' finito, salto"
else
  rm -rf runs/$RUN
  python sft_train.py --data-dir data/sft_synth --out-dir runs/$RUN --loss-on assistant --lr-scale 0.3 \
      --upsample smol-contraints=4 --upsample synth-constraints=2 --total-updates $CONTROL_UPDATES
fi

echo "=== 7. Valutazione completa del nuovo modello ==="
out=runs/eval/$RUN
[ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint runs/$RUN/final.pt --out-dir $out --data-dir data/sft_smoltalk; }
[ -f $out/l2_validation.json ] || python scripts/evaluate_loss.py --checkpoint runs/$RUN/final.pt --out $out/l2_validation.json
[ -f $out/benchmarks.json ] || python scripts/evaluate.py --checkpoint runs/$RUN/final.pt --data-dir baselines/validation --out $out/benchmarks.json

echo "=== 8. Confronti IFEval (bootstrap appaiato) e gruppi pre-registrati ==="
python sft_eval.py --compare runs/eval/$RUN runs/eval/$CONTROL
python sft_eval.py --compare runs/eval/$RUN runs/eval/base50b
python ifeval_analysis.py --compare runs/eval/$RUN runs/eval/$CONTROL
python ifeval_analysis.py runs/eval/base50b runs/eval/sft_assistant runs/eval/sft_all runs/eval/$CONTROL runs/eval/$RUN \
    --out runs/eval/ifeval_analysis.json

echo "=== 9. Risposte ai 38 prompt pre-registrati (tutti i modelli) ==="
fixed() {  # fixed <nome> <checkpoint>
  local dir=runs/eval/fixed_$1
  if [ -f $dir/fixed_prompts.jsonl ]; then echo "--- $dir gia' fatto"; return; fi
  rm -rf $dir
  python sft_eval.py --checkpoint "$2" --out-dir $dir --data-dir data/sft_smoltalk \
      --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl
}
fixed base50b baselines/50b/final_l3_mix.pt
fixed $RUN runs/$RUN/final.pt
for name in sft_assistant sft_all $CONTROL; do
  python - "$name" <<'PY'
import json, sys
from pathlib import Path
from train import sha256_file
name = sys.argv[1]
ckpt, summary = Path(f"runs/{name}/final.pt"), Path(f"runs/{name}/summary.json")
if not (ckpt.exists() and summary.exists()):
    sys.exit(f"ERRORE: manca runs/{name}/final.pt o summary.json (caricali dal Mac e rilancia lo script)")
if sha256_file(ckpt) != json.load(open(summary))["checkpoint_sha256"]:
    sys.exit(f"ERRORE: runs/{name}/final.pt non coincide con quello allenato (upload incompleto? ricaricalo)")
print(f"{name}: OK")
PY
  fixed $name runs/$name/final.pt
done
python fixed_prompts.py check runs/eval/fixed_base50b runs/eval/fixed_sft_assistant runs/eval/fixed_sft_all \
    runs/eval/fixed_$CONTROL runs/eval/fixed_$RUN --out runs/eval/fixed_prompts_checks.json

echo "=== 10. Tabella ==="
python - <<'PY' | tee runs/eval/tabella_synth.txt
import json, os
names = ("base50b", "sft_assistant", "sft_all", "sft_constraints4", "sft_synth")
for name in names:
    r = json.load(open(f"runs/eval/{name}/report.json"))
    l2 = json.load(open(f"runs/eval/{name}/l2_validation.json"))["loss"]
    b = json.load(open(f"runs/eval/{name}/benchmarks.json"))["results"]
    i = r["ifeval"]
    print(f"== {name}")
    print(f"  test answer loss {r['test_loss']['loss']:.4f} | L2 {l2:.4f}")
    print(f"  IFEval prompt strict {i['prompt_level_strict_acc']:.3f} loose {i['prompt_level_loose_acc']:.3f} | "
          f"inst strict {i['inst_level_strict_acc']:.3f} loose {i['inst_level_loose_acc']:.3f}")
    print(f"  stop <|assistant_end|>: IFEval {i['stopping']['stopped_with_assistant_end']:.1%}")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))
c = json.load(open("runs/eval/compare_sft_synth_vs_sft_constraints4.json"))["prompt_level_strict_acc"]
print(f"== IFEval prompt strict, sft_synth - sft_constraints4: {c['difference']:+.3f} (IC 95% {c['ci95'][0]:+.3f} .. {c['ci95'][1]:+.3f})")
g = json.load(open("runs/eval/categories_sft_synth_vs_sft_constraints4.json"))
for k in ("prereg_treated", "prereg_control", "all"):
    print(f"   istruzioni {k:15s} {g[k]['acc_b']:.3f} -> {g[k]['acc_a']:.3f} | {g[k]['difference']:+.3f} (IC 95% {g[k]['ci95'][0]:+.3f} .. {g[k]['ci95'][1]:+.3f})")
print("== Loss di test per fonte")
for name in ("sft_constraints4", "sft_synth"):
    by = json.load(open(f"runs/eval/{name}/report.json"))["test_loss"].get("by_source", {})
    print(f"  {name:18s} " + " | ".join(f"{s} {v['loss']:.4f}" for s, v in sorted(by.items())))
print("== 38 prompt pre-registrati (controlli automatici; la griglia umana si fa dopo, alla cieca)")
for r in json.load(open("runs/eval/fixed_prompts_checks.json")):
    groups = " | ".join(f"{k} {v['passed']}/{v['prompts']}" for k, v in r["by_group"].items())
    print(f"  {r['run']:24s} strict {r['strict_pass']:.3f} | si ferma {r['stopped_with_assistant_end']:.0%} | {groups}")
PY
echo "=== TUTTO FINITO ==="
