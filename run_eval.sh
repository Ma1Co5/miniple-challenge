#!/bin/bash
# Full track-E evaluation on one RTX 3090: base 50B model and the two SFT arms.
# Stops at the first error; run it again to resume (finished parts are skipped).
#   mkdir -p runs && bash run_eval.sh 2>&1 | tee -a runs/run_eval.log
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate
REVISION=f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc

echo "=== 1. Controllo GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 3090" || { echo "ERRORE: la GPU non e' una RTX 3090"; exit 1; }

echo "=== 2. Librerie di valutazione ==="
pip install -q -r requirements-eval.txt langdetect immutabledict nltk

echo "=== 3. Modello base 50B ==="
[ -f baselines/50b/final_l3_mix.pt ] || python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b

echo "=== 4. Modelli SFT (copiati dal Mac) ==="
for a in assistant all; do
  python - "$a" <<'PY'
import json, sys
from train import sha256_file
a = sys.argv[1]
expected = json.load(open(f"runs/sft_{a}/summary.json"))["checkpoint_sha256"]
actual = sha256_file(__import__("pathlib").Path(f"runs/sft_{a}/final.pt"))
assert actual == expected, f"sft_{a}/final.pt non coincide con quello allenato"
print(f"sft_{a}: OK (sha256 identico a quello del training)")
PY
done

echo "=== 5. Dati di test (stessa revisione del training) ==="
if [ ! -f data/sft_smoltalk/metadata.json ]; then
  mkdir -p eval
  python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'domande salvate')"
  python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl
fi
python - <<'PY'
import json
m = json.load(open('data/sft_smoltalk/metadata.json'))['splits']
c = {k: m[k]['conversations'] for k in ('train', 'dev', 'test')}
print(c)
assert c == {'train': 423699, 'dev': 11246, 'test': 11492}, 'dati diversi da quelli del training'
PY

mkdir -p runs/eval
run_eval() {  # chat evaluation: test loss, IFEval, stopping
  local name=$1 ckpt=$2 out=runs/eval/$1
  if [ -f "$out/report.json" ]; then echo "--- $out gia' fatto"; return; fi
  rm -rf "$out"; echo "=== Valutazione chat: $name ==="
  python sft_eval.py --checkpoint "$ckpt" --out-dir "$out"
}
run_bench() {  # forgetting: frozen L2 loss and the 4 multiple-choice benchmarks
  local name=$1 ckpt=$2 out=runs/eval/$1
  [ -f "$out/l2_validation.json" ] || python scripts/evaluate_loss.py --checkpoint "$ckpt" --out "$out/l2_validation.json"
  [ -f "$out/benchmarks.json" ] || python scripts/evaluate.py --checkpoint "$ckpt" --data-dir baselines/validation --out "$out/benchmarks.json"
}
for spec in "base50b baselines/50b/final_l3_mix.pt" "sft_assistant runs/sft_assistant/final.pt" "sft_all runs/sft_all/final.pt"; do
  set -- $spec
  run_eval "$1" "$2"
  run_bench "$1" "$2"
done

echo "=== 7. Confronti statistici (IFEval, bootstrap appaiato) ==="
python sft_eval.py --compare runs/eval/sft_assistant runs/eval/sft_all
python sft_eval.py --compare runs/eval/sft_assistant runs/eval/base50b
python sft_eval.py --compare runs/eval/sft_all runs/eval/base50b

echo "=== 8. Tabella finale ==="
python - <<'PY' | tee runs/eval/tabella_finale.txt
import json
rows = []
for name in ("base50b", "sft_assistant", "sft_all"):
    r = json.load(open(f"runs/eval/{name}/report.json"))
    l2 = json.load(open(f"runs/eval/{name}/l2_validation.json"))["loss"]
    b = json.load(open(f"runs/eval/{name}/benchmarks.json"))["results"]
    i = r["ifeval"]
    print(f"== {name}")
    print(f"  test answer loss {r['test_loss']['loss']:.4f} | L2 {l2:.4f}")
    print(f"  IFEval prompt strict {i['prompt_level_strict_acc']:.3f} loose {i['prompt_level_loose_acc']:.3f} | "
          f"inst strict {i['inst_level_strict_acc']:.3f} loose {i['inst_level_loose_acc']:.3f}")
    print(f"  stop <|assistant_end|>: IFEval {i['stopping']['stopped_with_assistant_end']:.1%}, "
          f"test prompts {r['test_generations']['stopped_with_assistant_end']:.1%} "
          f"(median {r['test_generations']['median_reply_tokens']} tokens)")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))
PY
echo "=== TUTTO FINITO ==="
