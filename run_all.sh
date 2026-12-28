#!/bin/bash
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate

echo "=== 1. GPU check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 3090" || { echo "ERROR: the GPU is not an RTX 3090"; exit 1; }

echo "=== 2. 50B model ==="
[ -f baselines/50b/final_l3_mix.pt ] || python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b

echo "=== 3. Data check ==="
python - <<'PY'
import json
m = json.load(open('data/sft_smoltalk/metadata.json'))['splits']
c = {k: m[k]['conversations'] for k in ('train', 'dev', 'test')}
print(c)
assert c == {'train': 423699, 'dev': 11246, 'test': 11492}, 'data differ from the expected data'
PY

run() {  # run <dir> <options...>: skip if finished, restart if interrupted
  local out=runs/$1; shift
  if [ -f "$out/summary.json" ]; then echo "--- $out already finished, skipping"; return; fi
  rm -rf "$out"
  echo "=== Starting $out ==="
  python sft_train.py --data-dir data/sft_smoltalk --out-dir "$out" "$@"
}

echo "=== 4. Pilot ==="
for s in 0.1 0.3 1.0; do for a in assistant all; do
  run pilot_${a}_lr${s} --max-train-conversations 20000 --lr-scale $s --loss-on $a
done; done
python - <<'PY' | tee runs/pilot_tabella.txt
import json, glob
for f in sorted(glob.glob('runs/pilot_*/summary.json')):
    s = json.load(open(f)); e = s['after']['evaluation']
    print(f"{f.split('/')[1]:30s} dev={e['dev']['loss']:.4f} L2={e['l2_loss']:.4f}")
PY

echo "=== 5. Full runs ==="
for a in assistant all; do run sft_${a} --lr-scale 0.3 --loss-on $a; done
python - <<'PY' | tee runs/risultati_sft.txt
import json
for a in ['assistant', 'all']:
    s = json.load(open(f'runs/sft_{a}/summary.json'))
    b, e = s['before']['evaluation'], s['after']['evaluation']
    print(f"{a}: dev {b['dev']['loss']:.4f} -> {e['dev']['loss']:.4f} | L2 {b['l2_loss']:.4f} -> {e['l2_loss']:.4f} | GPU hours {s['gpu_hours']}")
    print('   reply:', repr(s['after']['sample']['reply'][:300]), '| stopped:', s['after']['sample']['stopped'])
PY
echo "=== ALL DONE ==="
