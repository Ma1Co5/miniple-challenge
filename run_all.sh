#!/bin/bash
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate

echo "=== 1. Controllo GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 3090" || { echo "ERRORE: la GPU non e' una RTX 3090"; exit 1; }

echo "=== 2. Modello 50B ==="
[ -f baselines/50b/final_l3_mix.pt ] || python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b

echo "=== 3. Controllo dati ==="
python - <<'PY'
import json
m = json.load(open('data/sft_smoltalk/metadata.json'))['splits']
c = {k: m[k]['conversations'] for k in ('train', 'dev', 'test')}
print(c)
assert c == {'train': 423699, 'dev': 11246, 'test': 11492}, 'dati diversi da quelli attesi'
PY

run() {  # run <cartella> <opzioni...>: salta se gia' finito, rifa' se interrotto
  local out=runs/$1; shift
  if [ -f "$out/summary.json" ]; then echo "--- $out gia' finito, salto"; return; fi
  rm -rf "$out"
  echo "=== Avvio $out ==="
  python sft_train.py --data-dir data/sft_smoltalk --out-dir "$out" "$@"
}

echo "=== 4. Pilota ==="
for s in 0.1 0.3 1.0; do for a in assistant all; do
  run pilot_${a}_lr${s} --max-train-conversations 20000 --lr-scale $s --loss-on $a
done; done
python - <<'PY' | tee runs/pilot_tabella.txt
import json, glob
for f in sorted(glob.glob('runs/pilot_*/summary.json')):
    s = json.load(open(f)); e = s['after']['evaluation']
    print(f"{f.split('/')[1]:30s} dev={e['dev']['loss']:.4f} L2={e['l2_loss']:.4f}")
PY

echo "=== 5. Run completi ==="
for a in assistant all; do run sft_${a} --lr-scale 0.3 --loss-on $a; done
python - <<'PY' | tee runs/risultati_sft.txt
import json
for a in ['assistant', 'all']:
    s = json.load(open(f'runs/sft_{a}/summary.json'))
    b, e = s['before']['evaluation'], s['after']['evaluation']
    print(f"{a}: dev {b['dev']['loss']:.4f} -> {e['dev']['loss']:.4f} | L2 {b['l2_loss']:.4f} -> {e['l2_loss']:.4f} | ore GPU {s['gpu_hours']}")
    print('   risposta:', repr(s['after']['sample']['reply'][:300]), '| si ferma:', s['after']['sample']['stopped'])
PY
echo "=== TUTTO FINITO ==="
