#!/bin/bash
# Final studies preregistered in PROPOSAL.md on 12/12/2026, in order of importance:
#   A. third training seed (1339) for the two recipes of the third experiment;
#   B. data-quantity curve: SFT-answers on random nested 25% and 50% of train (one epoch each);
#   C. separate decoding analysis: greedy with a no-repeat 6-gram rule (--no-repeat-ngram 6),
#      for every checkpoint present on this machine, compared with greedy for the same model.
# Stops at the first error; run it again to resume (finished parts are skipped).
#   nohup bash run_final.sh >> runs/run_final.log 2>&1 &
set -euo pipefail
cd /workspace/miniple-challenge
source .venv/bin/activate
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=60  # avoid stuck downloads
REVISION=f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc
UPDATES=5589
NGRAM=6
C=sft_constraints4_s1339
S=sft_synth_s1339
Q25=sft_frac25
Q50=sft_frac50

echo "=== 0. Previous results copied from the Mac ==="
for d in base50b sft_assistant sft_constraints4 sft_constraints4_s1338 sft_synth sft_synth_s1338; do
  for f in ifeval_responses.jsonl report.json; do
    [ -f runs/eval/$d/$f ] || { echo "ERROR: missing runs/eval/$d/$f (upload runs/eval from the Mac)"; exit 1; }
  done
done
for f in l2_validation.json benchmarks.json; do
  [ -f runs/eval/sft_assistant/$f ] || { echo "ERROR: missing runs/eval/sft_assistant/$f"; exit 1; }
done
echo "OK"

echo "=== 1. GPU check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 3090" || { echo "ERROR: the GPU is not an RTX 3090"; exit 1; }

echo "=== 2. Evaluation libraries ==="
pip install -q -r requirements-eval.txt langdetect immutabledict nltk

echo "=== 3. CPU tests of the new code (no-repeat rule) ==="
python -m unittest tests.test_sft_eval -v

echo "=== 4. 50B base model ==="
[ -f baselines/50b/final_l3_mix.pt ] || python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b

echo "=== 5. Data (must be identical to the data used so far) ==="
[ -f eval/ifeval_prompts.jsonl ] || python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'prompts saved')"
[ -f data/sft_smoltalk/metadata.json ] || python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl
[ -f data/sft_synth/metadata.json ] || python sft_synth.py --src data/sft_smoltalk --out data/sft_synth --n 10000 \
    --exclude-prompts eval/ifeval_prompts.jsonl --exclude-prompts eval/fixed_prompts.jsonl
python - <<'PY'
import json
for d, conv, tokens in (("data/sft_smoltalk", 423699, 339188628), ("data/sft_synth", 433699, 342255088)):
    m = json.load(open(f"{d}/metadata.json"))["splits"]
    got = (m["train"]["conversations"], m["train"]["tokens"], m["dev"]["conversations"], m["test"]["conversations"])
    print(d, got)
    assert got == (conv, tokens, 11246, 11492), f"{d}: data differ from the data used so far"
print("data identical (conversations and tokens)")
PY

evaluate() {  # evaluate <name>: full greedy evaluation, as for every other model
  local name=$1 ckpt=runs/$1/final.pt out=runs/eval/$1
  echo "=== Evaluation $name ==="
  [ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint $ckpt --out-dir $out --data-dir data/sft_smoltalk; }
  [ -f $out/l2_validation.json ] || python scripts/evaluate_loss.py --checkpoint $ckpt --out $out/l2_validation.json
  [ -f $out/benchmarks.json ] || python scripts/evaluate.py --checkpoint $ckpt --data-dir baselines/validation --out $out/benchmarks.json
  local fixed=runs/eval/fixed_$name
  [ -f $fixed/fixed_prompts.jsonl ] || { rm -rf $fixed; python sft_eval.py --checkpoint $ckpt --out-dir $fixed \
      --data-dir data/sft_smoltalk --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl; }
}
train() {  # train <name> <sft_train options...>
  local name=$1; shift
  echo "=== Training $name ==="
  if [ -f runs/$name/summary.json ]; then echo "--- runs/$name already finished, skipping"; return; fi
  rm -rf runs/$name
  python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/$name --loss-on assistant --lr-scale 0.3 "$@"
}
norepeat() {  # norepeat <name> <checkpoint>: IFEval and the 38 prompts with the no-repeat rule
  local name=$1 ckpt=$2 out=runs/eval/norep${NGRAM}_$1
  [ -f $ckpt ] || { echo "--- $ckpt not present, skipping $name"; return; }
  echo "=== No-repeat ($NGRAM-grams): $name ==="
  [ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint $ckpt --out-dir $out --data-dir data/sft_smoltalk \
      --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl --no-repeat-ngram $NGRAM; }
  python sft_eval.py --compare $out runs/eval/$name
  python ifeval_analysis.py --compare $out runs/eval/$name
}

echo "=== 6. [C] No-repeat on the base model (already available) ==="
norepeat base50b baselines/50b/final_l3_mix.pt

echo "=== 7. [A] Third seed: constraints x4 (control) and synthetic (treatment), seed 1339 ==="
train $C --upsample smol-contraints=4 --total-updates $UPDATES --seed 1339
evaluate $C
echo "=== Training $S ==="
if [ -f runs/$S/summary.json ]; then echo "--- runs/$S already finished, skipping"; else
  rm -rf runs/$S
  python sft_train.py --data-dir data/sft_synth --out-dir runs/$S --loss-on assistant --lr-scale 0.3 \
      --upsample smol-contraints=4 --upsample synth-constraints=2 --total-updates $UPDATES --seed 1339
fi
evaluate $S

echo "=== 8. [A] Comparisons with three seeds ==="
python sft_eval.py --compare runs/eval/$S runs/eval/$C
python ifeval_analysis.py --compare runs/eval/$S runs/eval/$C
python sft_eval.py --compare runs/eval/$C runs/eval/sft_constraints4
python sft_eval.py --compare runs/eval/$S runs/eval/sft_synth
python ifeval_analysis.py --seeds runs/eval/sft_synth,runs/eval/sft_synth_s1338,runs/eval/$S \
    runs/eval/sft_constraints4,runs/eval/sft_constraints4_s1338,runs/eval/$C --out runs/eval/seeds3_comparison.json

echo "=== 9. [C] No-repeat on the seed-1339 models ==="
norepeat $C runs/$C/final.pt
norepeat $S runs/$S/final.pt

echo "=== 10. [B] Quantity curve: 25% and 50% of train, one epoch each ==="
train $Q25 --max-train-conversations 105925 --seed 1337
evaluate $Q25
train $Q50 --max-train-conversations 211850 --seed 1337
evaluate $Q50
python sft_eval.py --compare runs/eval/$Q25 runs/eval/sft_assistant
python sft_eval.py --compare runs/eval/$Q50 runs/eval/sft_assistant
norepeat $Q25 runs/$Q25/final.pt
norepeat $Q50 runs/$Q50/final.pt

echo "=== 11. [C] No-repeat on the other checkpoints, if uploaded from the Mac ==="
for m in sft_assistant sft_all sft_constraints4 sft_constraints4_s1338 sft_synth sft_synth_s1338; do
  norepeat $m runs/$m/final.pt
done

echo "=== 12. Loop analysis and automatic checks of the 38 prompts ==="
greedy=""; rep=""
for m in base50b $C $S $Q25 $Q50 sft_assistant sft_all sft_constraints4 sft_constraints4_s1338 sft_synth sft_synth_s1338; do
  if [ -f runs/eval/norep${NGRAM}_$m/report.json ]; then greedy="$greedy runs/eval/$m"; rep="$rep runs/eval/norep${NGRAM}_$m"; fi
done
python ifeval_analysis.py $greedy $rep --out runs/eval/ifeval_analysis_final.json > runs/eval/ifeval_analysis_final.txt
dirs=""
for m in base50b $C $S $Q25 $Q50 sft_assistant sft_constraints4 sft_synth; do
  [ -f runs/eval/fixed_$m/fixed_prompts.jsonl ] && dirs="$dirs runs/eval/fixed_$m"
  [ -f runs/eval/norep${NGRAM}_$m/fixed_prompts.jsonl ] && dirs="$dirs runs/eval/norep${NGRAM}_$m"
done
python fixed_prompts.py check $dirs --out runs/eval/fixed_prompts_checks_final.json

echo "=== 13. Table ==="
python - <<'PY' | tee runs/eval/tabella_finale_studi.txt
import json, os
E = "runs/eval"
def load(path):
    return json.load(open(f"{E}/{path}"))
def cmp(a, b):
    return load(f"compare_{a}_vs_{b}.json")["prompt_level_strict_acc"]
def line(label, c):
    return f"  {label:52s} {c['difference']:+.3f} (95% CI {c['ci95'][0]:+.3f} .. {c['ci95'][1]:+.3f})"
def summary(name):
    r = load(f"{name}/report.json")
    l2 = load(f"{name}/l2_validation.json")["loss"]
    b = load(f"{name}/benchmarks.json")["results"]
    i = r["ifeval"]
    print(f"== {name}")
    print(f"  test answer loss {r['test_loss']['loss']:.4f} | L2 {l2:.4f}")
    print(f"  IFEval prompt strict {i['prompt_level_strict_acc']:.3f} loose {i['prompt_level_loose_acc']:.3f} | "
          f"inst strict {i['inst_level_strict_acc']:.3f} | stopped {i['stopping']['stopped_with_assistant_end']:.1%}")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))

print("######## A. Third seed (1339)")
for n in ("sft_constraints4_s1339", "sft_synth_s1339"):
    summary(n)
print(line("seed 1339: synthetic - constraints x4", cmp("sft_synth_s1339", "sft_constraints4_s1339")))
print(line("noise: constraints x4, seed 1339 - seed 1337", cmp("sft_constraints4_s1339", "sft_constraints4")))
print(line("noise: synthetic, seed 1339 - seed 1337", cmp("sft_synth_s1339", "sft_synth")))
g = load("categories_sft_synth_s1339_vs_sft_constraints4_s1339.json")
for k in ("prereg_treated", "prereg_control"):
    print(f"  seed 1339, instructions {k:15s} {g[k]['acc_b']:.3f} -> {g[k]['acc_a']:.3f} | {g[k]['difference']:+.3f} "
          f"(95% CI {g[k]['ci95'][0]:+.3f} .. {g[k]['ci95'][1]:+.3f})")
s = load("seeds3_comparison.json")
print("== Mean of the three seeds (main preregistered comparison)")
for k in ("prompt_level_strict", "prereg_treated", "prereg_control", "all_instructions"):
    r = s[k]
    print(f"  {k:20s} {r['acc_b']:.3f} -> {r['acc_a']:.3f} | {r['difference']:+.3f} (95% CI {r['ci95'][0]:+.3f} .. {r['ci95'][1]:+.3f})")

print("\n######## B. Quantity curve (SFT-answers, one epoch)")
for n, frac in (("sft_frac25", "25%"), ("sft_frac50", "50%"), ("sft_assistant", "100%")):
    print(f"-- {frac}")
    summary(n)
    if n != "sft_assistant":
        cfg = json.load(open(f"runs/{n}/run_config.json"))
        print(f"  conversations {cfg['data']['train_conversations']:,} | updates {cfg['schedule']['total_steps']:,}")
        print(line(f"{frac} - 100% (IFEval prompt strict)", cmp(n, "sft_assistant")))

print(f"\n######## C. No-repeat rule (6-grams) vs greedy, same model")
a = load("ifeval_analysis_final.json")
for name in a:
    if not name.startswith("norep"):
        continue
    base = name.split("_", 1)[1]
    g, r = a[base], a[name]
    sg = load(f"{base}/report.json")["ifeval"]["stopping"]["stopped_with_assistant_end"]
    sr = load(f"{name}/report.json")["ifeval"]["stopping"]["stopped_with_assistant_end"]
    print(f"== {base}")
    print(f"  stopped {sg:.1%} -> {sr:.1%} | reaches 512 tokens {g['hit_max_tokens']} -> {r['hit_max_tokens']} "
          f"(cicli {g['hit_max_tokens_looping']} -> {r['hit_max_tokens_looping']}) | copia la domanda {g['copies_prompt']} -> {r['copies_prompt']}")
    print(line("IFEval prompt strict, no-repeat - greedy", cmp(name, base)))
print("\n== 38 preregistered prompts (automatic checks)")
for r in load("fixed_prompts_checks_final.json"):
    groups = " | ".join(f"{k} {v['passed']}/{v['prompts']}" for k, v in r["by_group"].items())
    print(f"  {r['run']:34s} strict {r['strict_pass']:.3f} | stopped {r['stopped_with_assistant_end']:.0%} | {groups}")
PY
echo "=== ALL DONE ==="
