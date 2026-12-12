#!/bin/bash
# Final studies preregistered in PROPOSAL.md on 12/12/2026, in order of importance:
#   A. third training seed (1339) for the two recipes of the third experiment;
#   B. data-quantity curve: SFT-risposte on random nested 25% and 50% of train (one epoch each);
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

echo "=== 0. Risultati precedenti copiati dal Mac ==="
for d in base50b sft_assistant sft_constraints4 sft_constraints4_s1338 sft_synth sft_synth_s1338; do
  for f in ifeval_responses.jsonl report.json; do
    [ -f runs/eval/$d/$f ] || { echo "ERRORE: manca runs/eval/$d/$f (carica la cartella runs/eval dal Mac)"; exit 1; }
  done
done
for f in l2_validation.json benchmarks.json; do
  [ -f runs/eval/sft_assistant/$f ] || { echo "ERRORE: manca runs/eval/sft_assistant/$f"; exit 1; }
done
echo "OK"

echo "=== 1. Controllo GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 3090" || { echo "ERRORE: la GPU non e' una RTX 3090"; exit 1; }

echo "=== 2. Librerie di valutazione ==="
pip install -q -r requirements-eval.txt langdetect immutabledict nltk

echo "=== 3. Test su CPU del codice nuovo (regola anti-ripetizione) ==="
python -m unittest tests.test_sft_eval -v

echo "=== 4. Modello base 50B ==="
[ -f baselines/50b/final_l3_mix.pt ] || python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b

echo "=== 5. Dati (devono essere identici a quelli usati finora) ==="
[ -f eval/ifeval_prompts.jsonl ] || python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds); print(len(ds), 'domande salvate')"
[ -f data/sft_smoltalk/metadata.json ] || python sft_data.py --out-dir data/sft_smoltalk --revision $REVISION --exclude-prompts eval/ifeval_prompts.jsonl
[ -f data/sft_synth/metadata.json ] || python sft_synth.py --src data/sft_smoltalk --out data/sft_synth --n 10000 \
    --exclude-prompts eval/ifeval_prompts.jsonl --exclude-prompts eval/fixed_prompts.jsonl
python - <<'PY'
import json
for d, conv, tokens in (("data/sft_smoltalk", 423699, 339188628), ("data/sft_synth", 433699, 342255088)):
    m = json.load(open(f"{d}/metadata.json"))["splits"]
    got = (m["train"]["conversations"], m["train"]["tokens"], m["dev"]["conversations"], m["test"]["conversations"])
    print(d, got)
    assert got == (conv, tokens, 11246, 11492), f"{d}: dati diversi da quelli usati finora"
print("dati identici (conversazioni e token)")
PY

evaluate() {  # evaluate <nome>: valutazione greedy completa, come per tutti gli altri modelli
  local name=$1 ckpt=runs/$1/final.pt out=runs/eval/$1
  echo "=== Valutazione $name ==="
  [ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint $ckpt --out-dir $out --data-dir data/sft_smoltalk; }
  [ -f $out/l2_validation.json ] || python scripts/evaluate_loss.py --checkpoint $ckpt --out $out/l2_validation.json
  [ -f $out/benchmarks.json ] || python scripts/evaluate.py --checkpoint $ckpt --data-dir baselines/validation --out $out/benchmarks.json
  local fixed=runs/eval/fixed_$name
  [ -f $fixed/fixed_prompts.jsonl ] || { rm -rf $fixed; python sft_eval.py --checkpoint $ckpt --out-dir $fixed \
      --data-dir data/sft_smoltalk --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl; }
}
train() {  # train <nome> <opzioni di sft_train...>
  local name=$1; shift
  echo "=== Training $name ==="
  if [ -f runs/$name/summary.json ]; then echo "--- runs/$name gia' finito, salto"; return; fi
  rm -rf runs/$name
  python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/$name --loss-on assistant --lr-scale 0.3 "$@"
}
norepeat() {  # norepeat <nome> <checkpoint>: IFEval e 38 prompt con la regola anti-ripetizione
  local name=$1 ckpt=$2 out=runs/eval/norep${NGRAM}_$1
  [ -f $ckpt ] || { echo "--- $ckpt non presente, salto $name"; return; }
  echo "=== Anti-ripetizione ($NGRAM-grammi): $name ==="
  [ -f $out/report.json ] || { rm -rf $out; python sft_eval.py --checkpoint $ckpt --out-dir $out --data-dir data/sft_smoltalk \
      --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl --no-repeat-ngram $NGRAM; }
  python sft_eval.py --compare $out runs/eval/$name
  python ifeval_analysis.py --compare $out runs/eval/$name
}

echo "=== 6. [C] Anti-ripetizione sul modello base (gia' disponibile) ==="
norepeat base50b baselines/50b/final_l3_mix.pt

echo "=== 7. [A] Terzo seed: vincoli x4 (controllo) e sintetici (trattamento), seed 1339 ==="
train $C --upsample smol-contraints=4 --total-updates $UPDATES --seed 1339
evaluate $C
echo "=== Training $S ==="
if [ -f runs/$S/summary.json ]; then echo "--- runs/$S gia' finito, salto"; else
  rm -rf runs/$S
  python sft_train.py --data-dir data/sft_synth --out-dir runs/$S --loss-on assistant --lr-scale 0.3 \
      --upsample smol-contraints=4 --upsample synth-constraints=2 --total-updates $UPDATES --seed 1339
fi
evaluate $S

echo "=== 8. [A] Confronti con tre seed ==="
python sft_eval.py --compare runs/eval/$S runs/eval/$C
python ifeval_analysis.py --compare runs/eval/$S runs/eval/$C
python sft_eval.py --compare runs/eval/$C runs/eval/sft_constraints4
python sft_eval.py --compare runs/eval/$S runs/eval/sft_synth
python ifeval_analysis.py --seeds runs/eval/sft_synth,runs/eval/sft_synth_s1338,runs/eval/$S \
    runs/eval/sft_constraints4,runs/eval/sft_constraints4_s1338,runs/eval/$C --out runs/eval/seeds3_comparison.json

echo "=== 9. [C] Anti-ripetizione sui modelli del seed 1339 ==="
norepeat $C runs/$C/final.pt
norepeat $S runs/$S/final.pt

echo "=== 10. [B] Curva della quantita': 25% e 50% del train, una epoca ciascuno ==="
train $Q25 --max-train-conversations 105925 --seed 1337
evaluate $Q25
train $Q50 --max-train-conversations 211850 --seed 1337
evaluate $Q50
python sft_eval.py --compare runs/eval/$Q25 runs/eval/sft_assistant
python sft_eval.py --compare runs/eval/$Q50 runs/eval/sft_assistant
norepeat $Q25 runs/$Q25/final.pt
norepeat $Q50 runs/$Q50/final.pt

echo "=== 11. [C] Anti-ripetizione sugli altri checkpoint, se caricati dal Mac ==="
for m in sft_assistant sft_all sft_constraints4 sft_constraints4_s1338 sft_synth sft_synth_s1338; do
  norepeat $m runs/$m/final.pt
done

echo "=== 12. Analisi dei cicli e controlli automatici dei 38 prompt ==="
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

echo "=== 13. Tabella ==="
python - <<'PY' | tee runs/eval/tabella_finale_studi.txt
import json, os
E = "runs/eval"
def load(path):
    return json.load(open(f"{E}/{path}"))
def cmp(a, b):
    return load(f"compare_{a}_vs_{b}.json")["prompt_level_strict_acc"]
def line(label, c):
    return f"  {label:52s} {c['difference']:+.3f} (IC 95% {c['ci95'][0]:+.3f} .. {c['ci95'][1]:+.3f})"
def summary(name):
    r = load(f"{name}/report.json")
    l2 = load(f"{name}/l2_validation.json")["loss"]
    b = load(f"{name}/benchmarks.json")["results"]
    i = r["ifeval"]
    print(f"== {name}")
    print(f"  test answer loss {r['test_loss']['loss']:.4f} | L2 {l2:.4f}")
    print(f"  IFEval prompt strict {i['prompt_level_strict_acc']:.3f} loose {i['prompt_level_loose_acc']:.3f} | "
          f"inst strict {i['inst_level_strict_acc']:.3f} | si ferma {i['stopping']['stopped_with_assistant_end']:.1%}")
    print("  " + " | ".join(f"{t} acc {v.get('acc,none', 0):.4f} norm {v.get('acc_norm,none', 0):.4f}" for t, v in sorted(b.items())))

print("######## A. Terzo seed (1339)")
for n in ("sft_constraints4_s1339", "sft_synth_s1339"):
    summary(n)
print(line("seed 1339: sintetici - vincoli x4", cmp("sft_synth_s1339", "sft_constraints4_s1339")))
print(line("rumore: vincoli x4, seed 1339 - seed 1337", cmp("sft_constraints4_s1339", "sft_constraints4")))
print(line("rumore: sintetici, seed 1339 - seed 1337", cmp("sft_synth_s1339", "sft_synth")))
g = load("categories_sft_synth_s1339_vs_sft_constraints4_s1339.json")
for k in ("prereg_treated", "prereg_control"):
    print(f"  seed 1339, istruzioni {k:15s} {g[k]['acc_b']:.3f} -> {g[k]['acc_a']:.3f} | {g[k]['difference']:+.3f} "
          f"(IC 95% {g[k]['ci95'][0]:+.3f} .. {g[k]['ci95'][1]:+.3f})")
s = load("seeds3_comparison.json")
print("== Media dei tre seed (confronto principale pre-registrato)")
for k in ("prompt_level_strict", "prereg_treated", "prereg_control", "all_instructions"):
    r = s[k]
    print(f"  {k:20s} {r['acc_b']:.3f} -> {r['acc_a']:.3f} | {r['difference']:+.3f} (IC 95% {r['ci95'][0]:+.3f} .. {r['ci95'][1]:+.3f})")

print("\n######## B. Curva della quantita' (SFT-risposte, una epoca)")
for n, frac in (("sft_frac25", "25%"), ("sft_frac50", "50%"), ("sft_assistant", "100%")):
    print(f"-- {frac}")
    summary(n)
    if n != "sft_assistant":
        cfg = json.load(open(f"runs/{n}/run_config.json"))
        print(f"  conversazioni {cfg['data']['train_conversations']:,} | aggiornamenti {cfg['schedule']['total_steps']:,}")
        print(line(f"{frac} - 100% (IFEval prompt strict)", cmp(n, "sft_assistant")))

print(f"\n######## C. Regola anti-ripetizione (6-grammi) contro greedy, stesso modello")
a = load("ifeval_analysis_final.json")
for name in a:
    if not name.startswith("norep"):
        continue
    base = name.split("_", 1)[1]
    g, r = a[base], a[name]
    sg = load(f"{base}/report.json")["ifeval"]["stopping"]["stopped_with_assistant_end"]
    sr = load(f"{name}/report.json")["ifeval"]["stopping"]["stopped_with_assistant_end"]
    print(f"== {base}")
    print(f"  si ferma {sg:.1%} -> {sr:.1%} | arriva a 512 token {g['hit_max_tokens']} -> {r['hit_max_tokens']} "
          f"(cicli {g['hit_max_tokens_looping']} -> {r['hit_max_tokens_looping']}) | copia la domanda {g['copies_prompt']} -> {r['copies_prompt']}")
    print(line("IFEval prompt strict, anti-ripetizione - greedy", cmp(name, base)))
print("\n== 38 prompt pre-registrati (controlli automatici)")
for r in load("fixed_prompts_checks_final.json"):
    groups = " | ".join(f"{k} {v['passed']}/{v['prompts']}" for k, v in r["by_group"].items())
    print(f"  {r['run']:34s} strict {r['strict_pass']:.3f} | si ferma {r['stopped_with_assistant_end']:.0%} | {groups}")
PY
echo "=== TUTTO FINITO ==="
