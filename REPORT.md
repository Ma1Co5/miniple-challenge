# Can SFT make a 146M-parameter model follow instructions? Track E on the MiniPLE 50B checkpoint

**Team:** Triple M (Massimiliano Conti, Mattia Gomboli, Martina Pinfildi) · **Track:** E (instruction tuning / SFT) · **Code:** branch `mio-esperimento` of the course repository (fork `Ma1Co5/miniple-challenge`, based on `spindro/miniple-challenge` v1.1.0, commit `9d61d15`) · **Date:** December 2026

All numbers in this report were measured by us, except where a value is explicitly labelled as supplied by the course (the base checkpoint and its reference L2 loss). The full lab notebook, with every preregistration written before the corresponding run, is `PROPOSAL.md` (in Italian); its Git history dates each step.

## Question and claim

**Track question.** Can supervised fine-tuning (SFT) alone turn the supplied 50B-token MiniPLE checkpoint (146,496,016 parameters, a pure next-token model) into a model that reliably follows instructions?

**Starting condition.** `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…7898`, step 305,175, 49,999,872,000 inherited pretraining tokens), frozen course tokenizer (SHA256 `78025606…4272`), full fine-tuning of all parameters, one RTX 3090.

**Hypotheses and outcomes** (each preregistered in `PROPOSAL.md` before its run):

| # | Hypothesis | Outcome |
|---|---|---|
| Main | Computing the loss on assistant tokens only beats the loss on all tokens on IFEval | **Not confirmed (null), replicated over two seeds:** mean −0.1 points, 95% CI −2.0 to +1.8 (seed 1337 +1.1, seed 1338 −1.3). The all-token loss forgets less in both seeds (L2 3.23 vs 3.33). |
| Exp. 2 | Seeing SmolTalk's constraint subset 4× at equal compute improves IFEval | **Not confirmed overall** (+0.4, CI −2.4 to +3.3); **format instructions improve** (+12.7, CI +5.1 to +20.5). |
| Exp. 3 | Adding 10,000 rule-built, program-verified constraint examples improves IFEval, specifically on the instruction types they cover | **Confirmed and replicated over three seeds:** +2.9 points (CI +1.2 to +4.6); targeted instructions +5.9 (CI +2.8 to +9.2); control instructions −1.1 (CI −3.8 to +1.7). |
| Quantity | More conversations (25% → 50% → 100%, one epoch each) lower the loss but barely change IFEval | **Confirmed:** test loss 1.2545 → 1.1925 → 1.1341; IFEval differences −2.0 and −2.0 points (CIs include 0); forgetting grows with data. |
| Decoding analysis | A no-repeat 6-gram rule removes the repetition loops without changing IFEval | **Confirmed:** loops in SFT models fall from about 170 to 0–2 of 541 answers; answers that stop on their own rise from about 60% to over 80%; IFEval unchanged (except −2.8 for the 25% model). |

**Strongest supported conclusion.** SFT clearly changes the model's behaviour: blind human graders score the base model 0.22/6 and every SFT model about 3.1–3.2/6 (+2.9, CI +2.4 to +3.5), and the SFT models learn to end their answers (0% → about 60% on IFEval, about 90% on ordinary prompts). Following *specific* instructions, however, depends on the training data containing those instruction types: neither the loss mask, nor 4× more of the existing constraint data, nor 4× more conversations of the same kind measurably improves IFEval, while a small targeted synthetic set does, and only on the types it covers. **"Reliable" instruction following is not reached:** the best model passes 17–18% of IFEval prompts (strict), about 40% of its IFEval answers end in a repetition loop under greedy decoding, and it invents facts when it does not know them.

There is no numeric target for track E (the course CE target of 3.008 applies to tracks A/B), so "target reached" is not applicable; each preregistered prediction is scored above.

## Method

### Pipeline and the idea behind each choice

1. **Data: Smol-SmolTalk** (`HuggingFaceTB/smol-smoltalk`, revision `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`, Apache-2.0), the SFT mixture built for small models (SmolLM2, Allal et al., 2025). Idea: a 146M model needs short, simple conversations.
   - `sft_data.py` reads 460,341 train rows and keeps **423,699** conversations (339,188,628 tokens; 276,560,899 unmasked assistant tokens). Dropped: 16,355 rows sharing a 13-gram with an IFEval prompt (contamination filter), 14,427 overlapping dev/test, 5,540 longer than 2,048 tokens, 320 malformed or duplicated.
   - SmolTalk's test split is divided by hash into our **dev** (11,246 conversations, used for every decision) and **test** (11,492, used once per model at the end).
   - System messages are merged into the first user turn (`--system merge`).
2. **Chat format.** `<|bos|>`, then per turn `<|user_start|>text<|user_end|>` / `<|assistant_start|>text<|assistant_end|>` (ids 32759–32763 of the frozen tokenizer). Idea: the model must know who is speaking and learn to emit `<|assistant_end|>` to stop.
3. **Loss mask.** Mask = 1 on assistant text and on `<|assistant_end|>`; 0 on `<|bos|>`, user turns, user delimiters and `<|assistant_start|>`. Targets are shifted by one (`x = ids[:-1]`, `y = ids[1:]`, `y_mask = mask[1:]`). The loss is the masked mean over target tokens across the whole update (gradient accumulation weights every target token equally). Example:

   ```
   [no loss] <|bos|><|user_start|>Name a color.<|user_end|><|assistant_start|>
   [LOSS   ] Blue.<|assistant_end|>
   ```

   The ablation arm (`--loss-on all`) trains on every token except the first `<|bos|>`.
4. **Training** (`sft_train.py`): fresh MuonAdamW optimizer from the pretrained weights (Muon for hidden matrices, AdamW for embeddings and norms, as in the course pretraining code). Peak learning rates are the pretraining ones scaled by **0.3** (AdamW 1.8e-4, Muon 2.4e-4). Warmup over 3% of updates (168), then linear decay; weight decay 0.1; betas 0.9/0.95; gradient clipping 1.0. Conversations are packed into 2,049-token rows (packing efficiency 92.5%). Batch: 16 rows × 2 accumulation steps = 32 rows = 65,536 token positions per update. One epoch = **5,589 updates = 366,280,704 token positions**. BF16 autocast, `torch.compile`, seed 1337 unless stated.
   - **Learning-rate pilot** (first 20,000 conversations, both arms, selection on dev loss only): lr-scale 0.03 / 0.1 / **0.3** / 1.0 gave dev answer loss 1.571 / 1.480 / **1.418** / 1.426 for the answer-only arm. 0.3 was chosen for both arms by a rule fixed before seeing the 1.0 result.
5. **Evaluation** (`sft_eval.py` and the course scripts). The same template, greedy decoding, at most 512 new tokens and stop tokens (`<|assistant_end|>`, `<|bos|>`, `<|user_start|>`) for every model:
   - **IFEval** (Zhou et al., 2023; `google/IFEval` revision `966cd895…`, 541 prompts), scored with the official checkers of lm-evaluation-harness (commit `d6de8164…`, pinned by the course). Prompt-level and instruction-level accuracy, strict and loose, are reported separately.
   - **Paired bootstrap** over the 541 prompts (10,000 resamples, seed 0) for every comparison; for several seeds, the per-prompt score is first averaged over seeds.
   - **Test answer loss** on the untouched test split, with the training mask.
   - **Forgetting:** the course's frozen L2 validation loss (full vocabulary) and its four benchmarks (ARC-Easy, ARC-Challenge, HellaSwag, PIQA), via `scripts/evaluate_loss.py` and `scripts/evaluate.py`.
   - **Stopping behaviour:** share of answers ending with `<|assistant_end|>`.
   - **Preregistered prompt set:** 38 prompts and a rubric (`eval/fixed_prompts.jsonl` SHA256 `d6db3025…`, `eval/RUBRIC.md` SHA256 `e2bb8774…`, committed before any answer was generated). It has five groups: 12 instruction types the synthetic data would teach, 5 it would not (control), 5 already in SmolTalk, 4 with two constraints, 12 open requests. There are automatic checks where possible, plus **blind human grading** of 190 answers (5 models × 38 prompts, shuffled and anonymised; 3 criteria scored 0–2: instructions, content, form). No model judge was used.

### Experiments (one change at a time, equal compute)

| Run | Change from its control | Data seen |
|---|---|---|
| SFT-answers (`sft_assistant`, seeds 1337/1338) | main arm: loss on assistant tokens only | 1 epoch of SmolTalk |
| SFT-all-tokens (`sft_all`, seeds 1337/1338) | loss on every token | same |
| SFT-constraints×4 (`sft_constraints4`, seeds 1337/1338/1339) | `smol-contraints` subset (name as in the dataset) upsampled ×4, still 5,589 updates; excess packed rows dropped at random | constraint subset 0.8% → 3.9% of tokens |
| SFT-synthetic (`sft_synth`, seeds 1337/1338/1339) | as constraints×4, plus 10,000 synthetic conversations seen twice, still 5,589 updates | synthetic data 1.7% of tokens |
| SFT-answers 25% / 50% (`sft_frac25`, `sft_frac50`) | first 105,925 / 211,850 conversations of the stored train order (already shuffled with seed 1337, so the subsets are random and nested), one epoch each: 1,398 / 2,794 updates | 25% / 50% of SmolTalk |

**Synthetic data** (`sft_synth.py`, no external model, no external data):
- Each example starts from a real single-turn SmolTalk conversation (`smol-magpie-ultra-short`, `openhermes-50k`; answers of 30–600 tokens without code; prompts without "You are…" headers).
- One of 32 hand-written constraint sentences (5–6 per type) is added to the prompt. The answer is transformed by a deterministic rule: all lowercase, commas removed, whole reply in double quotes, prompt copied first, reply wrapped in a JSON object, or an exact closing sentence (one of 8).
- 75% of the examples carry one constraint and 25% carry two compatible ones.
- Every example is verified with the same strict checks as the preregistered prompt set. Constraint sentences and examples sharing a 6-gram with an IFEval prompt or with the 38 preregistered prompts are rejected (one sentence was rewritten for this reason).
- The answer *content* is always SmolTalk's; only its form changes. The constraint sentences were written with the help of an AI assistant (Claude). The six types (preregistered as *targeted*: `english_lowercase`, `no_comma`, `quotation`, `repeat_prompt`, `json_format`, `end_checker`; 230 IFEval instructions) were chosen because they are almost absent from SmolTalk. Five absent types were left untouched as a within-benchmark *control* (`english_capital`, `two_responses`, `response_language`, `number_paragraphs`, `nth_paragraph_first_word`; 119 instructions).

**No-repeat decoding rule** (`sft_eval.py --no-repeat-ngram 6`; a separate analysis, never the main result): greedy decoding in which the token that would complete a 6-gram already present in the same reply is forbidden. Only the reply is inspected (copying the prompt remains possible), and stop tokens are never forbidden. This is n-gram blocking as used in summarisation (Paulus et al., 2017). The value 6 was fixed before the run, not tuned on IFEval.

### Parameter inventory and token accounting

- **Parameters:** 146,496,016 total = trainable = active per token = deployed; no adapters and no auxiliary parameters (18 layers, d_model 640, vocabulary 32,768, context 2,048).
- **Inherited pretraining:** 49,999,872,000 tokens (course budget, reported separately).
- **New SFT exposure per full-epoch run:** 366,280,704 token positions, i.e. 5,589 × 65,536 including padding. The answer-only arm contains 339,188,628 non-padding tokens, of which 276,560,899 are unmasked assistant tokens. Upsampled runs keep the same positions; their repeats are counted as exposures: the constraint subset is seen 69,915–70,137 times instead of 17,593, and the synthetic conversations 19,869 times. The 25% and 50% runs use 91.6M and 183.1M positions.

## Reproduction

**Environment.** Vast.ai RTX 3090 (24 GB), Ubuntu, Python 3.12, PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post1, Liger 0.8.4 (installed by the course's `scripts/install.sh`). Peak allocated memory in training is 15.9 GiB. Data preparation and analyses also run on a CPU laptop.

**Setup**
```bash
git clone -b mio-esperimento https://github.com/Ma1Co5/miniple-challenge.git
cd miniple-challenge && bash scripts/install.sh && source .venv/bin/activate
python3 scripts/download_checkpoints.py --checkpoint 50b && python3 scripts/verify_artifacts.py --checkpoints 50b
pip install -r requirements-eval.txt langdetect immutabledict nltk
python -c "import json; from datasets import load_dataset; ds=load_dataset('google/IFEval', split='train'); open('eval/ifeval_prompts.jsonl','w').writelines(json.dumps({'key': r['key'], 'prompt': r['prompt']})+'\n' for r in ds)"
```

**Data**
```bash
python sft_data.py --out-dir data/sft_smoltalk --revision f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc \
    --exclude-prompts eval/ifeval_prompts.jsonl
python sft_synth.py --src data/sft_smoltalk --out data/sft_synth --n 10000 \
    --exclude-prompts eval/ifeval_prompts.jsonl --exclude-prompts eval/fixed_prompts.jsonl
```
Expected train sizes are 423,699 conversations / 339,188,628 tokens and 433,699 / 342,255,088. The run scripts assert both.

**Training** (common options: `--loss-on assistant --lr-scale 0.3`)
```bash
python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_assistant --loss-on assistant --lr-scale 0.3   # also --seed 1338
python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_all --loss-on all --lr-scale 0.3               # also --seed 1338
python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_constraints4 --loss-on assistant --lr-scale 0.3 \
    --upsample smol-contraints=4 --total-updates 5589 --seed 1337          # also --seed 1338 / 1339
python sft_train.py --data-dir data/sft_synth --out-dir runs/sft_synth --loss-on assistant --lr-scale 0.3 \
    --upsample smol-contraints=4 --upsample synth-constraints=2 --total-updates 5589 --seed 1337   # also 1338 / 1339
python sft_train.py --data-dir data/sft_smoltalk --out-dir runs/sft_frac25 --loss-on assistant --lr-scale 0.3 \
    --max-train-conversations 105925 --seed 1337                          # 211850 for sft_frac50
```

**Evaluation and comparisons**
```bash
python sft_eval.py --checkpoint runs/NAME/final.pt --out-dir runs/eval/NAME --data-dir data/sft_smoltalk
python scripts/evaluate_loss.py --checkpoint runs/NAME/final.pt --out runs/eval/NAME/l2_validation.json
python scripts/evaluate.py --checkpoint runs/NAME/final.pt --data-dir baselines/validation --out runs/eval/NAME/benchmarks.json
python sft_eval.py --checkpoint runs/NAME/final.pt --out-dir runs/eval/fixed_NAME --data-dir data/sft_smoltalk \
    --no-ifeval --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl
python sft_eval.py --compare runs/eval/A runs/eval/B              # paired bootstrap, prompt level
python ifeval_analysis.py --compare runs/eval/A runs/eval/B       # per category and preregistered groups
python ifeval_analysis.py --seeds runs/eval/sft_synth,runs/eval/sft_synth_s1338,runs/eval/sft_synth_s1339 \
    runs/eval/sft_constraints4,runs/eval/sft_constraints4_s1338,runs/eval/sft_constraints4_s1339 \
    --out runs/eval/seeds3_comparison.json
python sft_eval.py --checkpoint runs/NAME/final.pt --out-dir runs/eval/norep6_NAME --data-dir data/sft_smoltalk \
    --no-test-loss --test-generations 0 --prompts-file eval/fixed_prompts.jsonl --no-repeat-ngram 6
python make_figures.py                  # figures/*.png
```
The scripts `run_all.sh`, `run_eval.sh`, `run_improve.sh`, `run_synth.sh`, `run_seed.sh`, `run_final.sh` and `run_seed_exp1.sh` run each stage end to end. They can be resumed (finished parts are skipped) and they verify data sizes before training.

**Inference**
```bash
python chat.py --checkpoint runs/sft_synth/final.pt                 # interactive; greedy, at most 400 new tokens
python chat.py --checkpoint runs/sft_synth/final.pt --prompt "Write about the city of Rome in few sentences."
```

**Correctness checks** (all passing):
- **48 unit tests of our code:**
  - `tests/test_sft_data.py` (11): mask only on answers and `<|assistant_end|>`; shifted targets are exactly the answer tokens; system-prompt policies; malformed conversations; contamination and duplicate filters; disjoint splits.
  - `tests/test_sft_train.py` (13): packing, padding mask and shift; masked loss equals manual cross-entropy for each backend; equal weighting under gradient accumulation; LR schedule; upsampling at equal compute; a tiny model learns.
  - `tests/test_sft_eval.py` (9): template, stop handling, IFEval aggregation, paired bootstrap, no-repeat rule.
  - `tests/test_sft_synth.py` (6), `tests/test_fixed_prompts.py` (7) and `tests/test_near_duplicates.py` (2).
- **Manual inspection** of token ids and masks with the real tokenizer.
- **Base checkpoint** verified by SHA256. Our base L2 loss is 2.799485, against the supplied course reference 2.799718.
- **Every checkpoint** is hashed in its `summary.json`, and downloads were re-hashed before the GPU machines were destroyed.
- **Comment clean-up after the runs:** comments and docstrings were shortened after all experiments. The code is otherwise unchanged (the Python syntax trees without docstrings are identical, and the figures are re-rendered pixel-identical); the `script_sha256` values stored in the data and run metadata refer to the code as it was when the runs were made (commit `d378f74`).
- **One bug found and fixed after a run:** model answers can contain U+2028, which Python's `splitlines()` treats as a line break. Two readers of our JSONL files now split on `\n` only, and a regression test was added. No result changed; the failing step was re-run.

## Results

### Main table (all runs, all seeds; greedy decoding; IFEval on 541 prompts)

| Configuration | Params (total = trainable) | SFT token positions | Test answer CE | L2 CE (full vocab) | IFEval prompt strict / loose | IFEval instr. strict / loose | Stops on IFEval | ARC-E acc | ARC-C acc_norm | HellaSwag acc_norm | PIQA acc | GPU-h (train) | Peak VRAM |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base 50B (supplied) | 146,496,016 | 0 | 1.8879 | 2.7995 | 0.207 / 0.220 | 0.319 / 0.337 | 0.0% | 0.584 | 0.279 | 0.391 | 0.675 | — | — |
| SFT-answers, seed 1337 (control) | 146,496,016 | 366.3M | **1.1341** | 3.3302 | 0.131 / 0.153 | 0.246 / 0.275 | 61.9% | 0.518 | 0.249 | 0.365 | 0.636 | 1.30 | 15.9 GiB |
| SFT-answers, seed 1338 | 146,496,016 | 366.3M | 1.1341 | 3.3312 | 0.118 / 0.148 | 0.236 / 0.271 | 58.0% | 0.519 | 0.259 | 0.365 | 0.636 | 1.49 | 15.9 GiB |
| SFT-all-tokens, seed 1337 (ablation) | 146,496,016 | 366.3M | 1.1389 | **3.2315** | 0.120 / 0.144 | 0.228 / 0.266 | 58.8% | 0.520 | 0.252 | 0.375 | 0.633 | 1.31 | 15.9 GiB |
| SFT-all-tokens, seed 1338 | 146,496,016 | 366.3M | 1.1385 | 3.2329 | 0.131 / 0.161 | 0.235 / 0.276 | 55.6% | 0.509 | 0.264 | 0.377 | 0.637 | 1.49 | 15.9 GiB |
| SFT-constraints×4, seed 1337 | 146,496,016 | 366.3M | 1.1351 | 3.3296 | 0.135 / 0.165 | 0.259 / 0.305 | 60.6% | 0.521 | 0.257 | 0.366 | 0.650 | 1.52 | 15.9 GiB |
| SFT-constraints×4, seed 1338 | 146,496,016 | 366.3M | 1.1350 | 3.3290 | 0.153 / 0.187 | 0.265 / 0.308 | 64.5% | 0.526 | 0.253 | 0.366 | 0.646 | 1.80 | 15.9 GiB |
| SFT-constraints×4, seed 1339 | 146,496,016 | 366.3M | 1.1350 | 3.3319 | 0.146 / 0.177 | 0.264 / 0.302 | 61.4% | 0.532 | 0.253 | 0.362 | 0.645 | 1.48 | 15.9 GiB |
| SFT-synthetic, seed 1337 | 146,496,016 | 366.3M | 1.1357 | 3.3279 | 0.170 / 0.201 | 0.294 / 0.324 | 59.1% | 0.524 | 0.261 | 0.369 | 0.647 | 1.47 | 15.9 GiB |
| SFT-synthetic, seed 1338 | 146,496,016 | 366.3M | 1.1355 | 3.3278 | 0.168 / 0.200 | 0.291 / 0.324 | 54.3% | 0.530 | 0.268 | 0.368 | 0.655 | 1.78 | 15.9 GiB |
| SFT-synthetic, seed 1339 | 146,496,016 | 366.3M | 1.1356 | 3.3318 | **0.183 / 0.209** | 0.294 / 0.331 | 59.3% | 0.532 | 0.253 | 0.363 | 0.652 | 1.46 | 15.9 GiB |
| SFT-answers, 25% of data | 146,496,016 | 91.6M | 1.2545 | 3.1476 | 0.111 / 0.133 | 0.213 / 0.249 | 66.5% | 0.544 | 0.269 | 0.379 | 0.659 | 0.40 | 15.9 GiB |
| SFT-answers, 50% of data | 146,496,016 | 183.1M | 1.1925 | 3.2284 | 0.111 / 0.146 | 0.206 / 0.249 | 63.2% | 0.539 | 0.253 | 0.374 | 0.653 | 0.75 | 15.9 GiB |

Notes:
- **Base IFEval score.** The base model's IFEval score is an artefact: it continues the prompt instead of answering, copies at least 8 consecutive prompt words in 418 of 541 answers, and passes some checks that look for text already in the prompt. Counting a copied prompt as a failure, it scores **0.037**, against 0.107 (SFT-answers) and 0.139 (SFT-synthetic, seed 1337). The base model never stops on its own within 512 tokens.
- **Test loss without near-duplicates.** On the 11,448 test conversations that are not near-duplicates of training conversations (see Interpretation), every SFT model's test loss changes by about −0.0003 (for example SFT-answers 1.1341 → 1.1338); the ranking is unchanged.
- **Wall-clock time.** The GPU-hours column is training wall-clock only. The seed-1338 runs took longer with the same number of updates and token positions, which points to the throughput of that rented machine rather than to the workload.

### Preregistered comparisons (IFEval prompt-level strict, paired bootstrap, 95% CI)

| Comparison | Difference (points) | 95% CI |
|---|---:|---|
| Exp. 1: answer-only − all-token loss, seed 1337 | +1.1 | −1.5 .. +3.7 |
| Exp. 1, seed 1338 | −1.3 | −3.7 .. +1.1 |
| **Exp. 1, mean of two seeds** | **−0.1** | **−2.0 .. +1.8** |
| Exp. 2: constraints×4 − answer-only | +0.4 | −2.4 .. +3.3 |
| Exp. 2, format instructions (`detectable_format`, 157 instr.) | +12.7 | +5.1 .. +20.5 |
| Exp. 3: synthetic − constraints×4, seed 1337 | +3.5 | +0.6 .. +6.5 |
| Exp. 3, seed 1338 | +1.5 | −1.5 .. +4.4 |
| Exp. 3, seed 1339 | +3.7 | +0.7 .. +6.7 |
| **Exp. 3, mean of three seeds** | **+2.9** | **+1.2 .. +4.6** |
| Exp. 3, targeted instructions (230, seed mean, instruction level) | +5.9 | +2.8 .. +9.2 |
| Exp. 3, control instructions (119, seed mean, instruction level) | −1.1 | −3.8 .. +1.7 |
| Seed noise, answer-only / all-token: 1338 − 1337 | −1.3 / +1.1 | −3.7 .. +1.1 / −1.3 .. +3.5 |
| Seed noise, constraints×4: 1338 − 1337 / 1339 − 1337 | +1.8 / +1.1 | −0.7 .. +4.4 / −1.7 .. +3.9 |
| Seed noise, synthetic: 1338 − 1337 / 1339 − 1337 | −0.2 / +1.3 | −3.1 .. +3.0 / −1.8 .. +4.4 |
| Quantity: 25% − 100% / 50% − 100% | −2.0 / −2.0 | −4.8 .. +0.7 / −4.6 .. +0.6 |

Figure 3 (`figures/fig3_comparisons.png`) shows these comparisons; Figure 2 (`figures/fig2_ifeval_by_model.png`) shows every model's IFEval score with its interval.

### Blind human grading (38 preregistered prompts, total 0–6)

| Model | Total | Instructions | Content | Form |
|---|---:|---:|---:|---:|
| Base 50B | 0.22 | 0.13 | 0.09 | 0.00 |
| SFT-answers | 3.09 | 0.61 | 1.26 | 1.22 |
| SFT-all-tokens | 3.07 | 0.55 | 1.26 | 1.25 |
| SFT-constraints×4 | 3.21 | 0.58 | 1.29 | 1.34 |
| SFT-synthetic | 3.17 | **0.82** | 1.18 | 1.17 |

- **Preregistered comparisons:** best SFT (SFT-synthetic, chosen on IFEval before grading) − base **+2.95** (CI +2.39 to +3.50); SFT-synthetic − SFT-constraints×4 **−0.04** (CI −0.51 to +0.45).
- **Exploratory:** the *instructions* criterion is +0.24 (CI +0.03 to +0.47), in line with IFEval, while content and form are slightly lower.
- **Graders and agreement:** one team member prepared the shuffled, anonymised sheets (and so knew the key); the other two graded blind to the model; 30 answers were graded twice. Agreement was 61% exact and 90% within one point.
- **Disclosed correction:** one grader scored *instructions = 2* on answers whose constraint was objectively violated. Those 36 scores were set to 0 wherever the automatic strict check failed, following the rubric. Agreement before the correction was 37% exact.

### Data quantity (Figure 5, `figures/fig5_data_quantity.png`)

| Data | Conversations | Updates | Dev CE | Test CE | L2 CE | IFEval strict | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25% | 105,925 | 1,398 | 1.2592 | 1.2545 | 3.148 | 0.111 | 66.5% |
| 50% | 211,850 | 2,794 | 1.1972 | 1.1925 | 3.228 | 0.111 | 63.2% |
| 100% | 423,699 | 5,589 | 1.1393 | 1.1341 | 3.330 | 0.131 | 61.9% |

### No-repeat decoding analysis (Figure 6, `figures/fig6_no_repeat.png`)

| Model | Stops on its own (greedy → rule) | Answers at 512 tokens (of which loops) | IFEval strict, rule − greedy (95% CI) |
|---|---|---|---|
| Base 50B | 0% → 0% | 471 → 245 (380 → 4) | −1.7 (−3.9 .. +0.6) |
| SFT-answers | 61.9% → 83.2% | 206 → 91 (179 → 2) | −0.6 (−2.4 .. +1.3) |
| SFT-synthetic, seed 1337 | 59.1% → 80.8% | 221 → 104 (174 → 0) | +0.2 (−2.0 .. +2.4) |
| SFT-constraints×4, seed 1339 | 61.4% → 83.9% | 209 → 87 (164 → 0) | −0.9 (−3.3 .. +1.5) |
| SFT-synthetic, seed 1339 | 59.3% → 82.1% | 220 → 97 (171 → 0) | +1.3 (−0.9 .. +3.5) |
| SFT-answers, 25% | 66.5% → 90.2% | 181 → 53 (154 → 0) | −2.8 (−4.8 .. −0.9) |
| SFT-answers, 50% | 63.2% → 86.5% | 199 → 73 (169 → 1) | −0.6 (−2.0 .. +0.9) |

On the 38 preregistered prompts, the share of SFT answers that stop rises to 95–100%; strict pass rates are unchanged.

### Training curves (Figures 1 and 4)

- **Dev answer loss** falls from 1.891 (base) to about 1.14 for all ten full-epoch runs; the final values differ by less than 0.01.
- **Frozen L2 loss** rises from 2.80 to about 3.33, or 3.23 with the all-token loss.
- **Training loss** of the answer-only runs ends at the dev value (1.139 for SFT-answers, averaged over the last 500 updates), so a single epoch shows no overfitting.
- **Different objective.** The all-token run optimises a different objective and is plotted separately.

## Interpretation

**What the ablations establish.**
1. **The loss mask is not what limits instruction following.** Answer-only and all-token losses give the same IFEval over two seeds (mean −0.1 points, CI −2.0 to +1.8; the sign flips between seeds) and the same human scores. The only measurable difference is forgetting: training on prompts as well keeps the model closer to plain text (L2 3.23 vs 3.33, slightly better HellaSwag).
2. **More of the same data does not help IFEval.** Quadrupling the constraint subset (Exp. 2) and quadrupling the number of conversations (quantity curve) both lower the loss on the corresponding data. They raise IFEval only in categories that the data already covers (format: +12.7) or not at all, and more data costs more forgetting. A second epoch would most likely behave the same way.
3. **Coverage of instruction types is what helps.** Ten thousand synthetic examples (1.7% of tokens) improve exactly the six targeted types: lowercase 0.00 → 0.15, whole reply in quotes 0.07 → 0.22 at seed 1337. The five untouched types do not move. Simple global rules are learned; rules that require copying or structuring text exactly (repeat the prompt, JSON, exact closing sentence) barely improve, partly because loops prevent the model from reaching the end of its answer.

**Effect size versus variability.** Retraining the same recipe with another seed moves IFEval by up to 1.8 points (CIs including zero), comparable to the effects in Exp. 1 and Exp. 2. That is why both the main experiment and Exp. 3 were replicated. Exp. 1's +1.1 at seed 1337 became −1.3 at seed 1338. In Exp. 3, two of its three seeds are individually significant, and the three-seed mean (+2.9, CI +1.2 to +4.6) is larger than the seed noise. Human grading, with 38 prompts, can only resolve large effects (base vs SFT).

**Could something else explain the results?**
- **Compute is equal** for every recipe comparison (5,589 updates), except in the quantity study, where data and compute change together by design.
- **Learning rate.** It was tuned once on the answer-only pilot and reused; it was not re-tuned for the 25%/50% runs.
- **Packing.** Upsampled short conversations pack slightly better: about 4% more real tokens per update in Exp. 2, which is disclosed.
- **Precision and decoding** are identical across models.
- **Contamination:**
  - training conversations sharing a 13-gram with IFEval were removed;
  - synthetic data shares no 6-gram with IFEval or with the 38 prompts;
  - only 44 test conversations (0.38%, 0.08% of test answer tokens) are near-duplicates of training conversations. Their loss is *higher* (about 1.47) than the average (1.13), so the model does not benefit from memorising them.
- **The main caveat** is that the targeted types were chosen by looking at IFEval errors of earlier models, so IFEval also served as a development set for Exp. 3. The within-benchmark control group, the fresh preregistered prompt set and the human *instructions* criterion all point the same way, but the gain should be read as **coverage of specific instruction types, not general instruction following**.

**Representative failures** (`chat.py`, SFT-synthetic, greedy):
- **Works and stops.** *"Write about the city of Rome in few sentences."* gives a fluent, relevant description ("Rome, the Eternal City, is a city that has captivated the hearts of people for centuries…") that stops on its own after 265 tokens, though it is longer than the requested few sentences.
- **Hallucination, then loop.** *"tell me about the lazio soccer team"*, after a first turn with the deliberate typo "socer", gets: "The Lazio Socratic Team is a professional soccer team that has been playing for over 20 years…". The model invents a team (the name echoes the typo in the earlier turn) and then repeats the same sentence until the token limit. It does not say that it does not know.
- **Wrong persona.** Asked its name, it sometimes claims to be a math assistant. This is probably inherited from system prompts merged into user turns: 20% of training conversations start with "You are…", including all 26,507 rewriting examples, whose task instruction lives in the system prompt.
- **Loops.** About 40% of IFEval answers reach 512 tokens and about 80% of those are loops. A data check (`sft_data_check.py`) shows they are not learned from the data:
  - training answers are short (median 239 tokens; 2.4% longer than 512);
  - training answers rarely repeat themselves (5.2% have more than 10% repeated 10-grams).

  Greedy decoding on a small model amplifies its own repetitions (Holtzman et al., 2020). The no-repeat rule removes the loops without changing IFEval, and the base model, without loops, still never stops. So **stopping is learned by SFT, while looping is a decoding failure**.
- **Copying.** The SFT models still copy the prompt in 85–112 of 541 IFEval answers.

**Negative results** (all reported):
- Exp. 1 (null, two seeds);
- Exp. 2 overall (null);
- the quantity curve on IFEval (null);
- secondary predictions that failed: in Exp. 2 the stopping rate did not rise; in Exp. 3 two small sources exceeded the 0.02 test-loss tolerance.

## Cost and limitations

**Compute and cost**
- **Training:** 12 SFT trainings totalling about **16.3 GPU-hours**: 10 full-epoch runs (1.30–1.80 h each) and the two quantity runs (0.40 h and 0.75 h), plus about 1 hour of LR pilots (8 short runs) and a 30-update smoke test.
- **Not logged per run:** evaluation, data preparation, interruptions and idle time.
- **Total bill:** **USD 14.22** for RTX 3090 rental (Vast.ai, one GPU at a time): USD 8.50 up to 07/12, USD 4.70 for the final studies on 12–13/12 and USD 1.02 for the second Exp. 1 seed on 14/12. This includes one abandoned machine with a broken network, interrupted sessions, and a night in which the last session sat idle after the bug above.
- **Preprocessing:** data preparation took about 3 minutes and synthetic-data generation a few minutes. Analyses ran on a laptop CPU at no cost. No teacher model or paid API was used.
- **Inherited:** 50B pretraining tokens from the course, not included in our cost.

**Limitations**
- **IFEval was not fully untouched.** It informed the design of Exp. 2 and Exp. 3, so the Exp. 3 result is a coverage effect on known instruction types.
- **Single seed** for Exp. 2 and each point of the quantity curve (two seeds for Exp. 1, three for Exp. 3).
- **Learning rate** tuned once on a 21× shorter pilot.
- **Human grading:** 38 prompts; mostly one grader per answer; graders were team members who knew the hypotheses, though blind to the model; one grader's scores were corrected by a rule (disclosed above).
- **Near-duplicates** were checked on the first user turn and first answer only, with a 50% coverage threshold of our choice (20% and 80% are also reported in `PROPOSAL.md`).
- **The no-repeat rule** was evaluated on 7 models (it needs the checkpoint on the GPU machine) and only at n = 6.
- **No model judge**, and no evaluation of safety or multi-turn coherence beyond qualitative examples.

**Next experiment.** The largest uncertainty is whether synthetic coverage teaches *instruction following* or only *these instruction types*. We would build synthetic data for one half of a fixed list of instruction types and measure only the other half, chosen before training. The measurement would use new IFEval-style prompts and the preregistered set, with IFEval treated purely as a test, over three seeds.

## Artifact index and references

**Code** (our additions to the course repository):
- **Data and training:** `sft_data.py`, `sft_train.py`, `sft_synth.py`.
- **Evaluation:** `sft_eval.py`, `fixed_prompts.py`.
- **Analysis:** `ifeval_analysis.py`, `near_duplicates.py`, `sft_data_check.py`, `test_loss_clean.py`, `make_figures.py`.
- **Demo and run scripts:** `chat.py`, `run_*.sh`.
- **Tests:** `tests/test_sft_*.py`, `tests/test_fixed_prompts.py`, `tests/test_near_duplicates.py`.

**Evaluation protocol:** `eval/fixed_prompts.jsonl`, `eval/RUBRIC.md`.

**Raw evidence** (`runs/`, not in Git; available on request or in the course storage):
- per run: `metrics.jsonl`, `run_config.json`, `summary.json`;
- per model under `runs/eval/`: `report.json`, `ifeval_responses.jsonl`, `test_generations.jsonl`, `l2_validation.json`, `benchmarks.json`, `fixed_prompts.jsonl`;
- comparisons: `compare_*.json`, `categories_*.json`, `seeds_comparison.json`, `seeds3_comparison.json`, `seeds_exp1_comparison.json`;
- analyses: `ifeval_analysis*.json`, `test_loss_clean.json`, `data_check/`;
- human grading: `grading_finale.xlsx/.json`, `grading_results.json`;
- logs and tables: `run_*.log`, `tabella_*.txt`;
- data manifests: `data/*/metadata.json`, `manifest.json`, `near_duplicates.json`.

**Figures:** `figures/fig1_training_curves.png` (dev and L2 curves), `fig2_ifeval_by_model.png`, `fig3_comparisons.png`, `fig4_training_loss.png` (training loss by objective), `fig5_data_quantity.png`, `fig6_no_repeat.png`.

**Checkpoints** (`runs/NAME/final.pt`, about 586 MB each; load with `sft_eval.load_model` or `chat.py --checkpoint`):

| Run | SHA256 |
|---|---|
| sft_assistant | `1da5baa3519eaa88ad4ecaa80e764617c4024e2950162d0fa19b61bf8ef2ad29` |
| sft_assistant_s1338 | `54dc6fd841be9327a38d439c508e0e4698375d1b779c8b54c3bb188da4566101` |
| sft_all | `f745da1eb8c4d98b4e97949ca2db6c42548e28c2560ec8d93992dc93f5aeb5be` |
| sft_all_s1338 | `8dd5f119a3aa710112e56989b8f40140bdad5dea0adc1a74596c12b01ce5156d` |
| sft_constraints4 | `93523e836340f2facf0693d31e65ac01b040561d945f3f943da1e48de379f791` |
| sft_constraints4_s1338 | `439b8a22d5e6c160bcb8c237bc5a66b3f3502be98458c09590927ea370ff51de` |
| sft_constraints4_s1339 | `465e73bd6b25227ff414e45a135325d9acc441b30c652dd28ca34fcd52ae2fd7` |
| sft_synth | `906b4f43585ae68931b19b0d82c73368b0077299f143a107ec4560c9d1207730` |
| sft_synth_s1338 | `4f416059769b799e949eda1b5632b86918d31a9c5b76d681c6374ea8b93457dd` |
| sft_synth_s1339 | `9a5679b78383dc2796cf55cef130ae7f3bceef84d54d75e05956b572882b344f` |
| sft_frac25 | `a7a85307dc4a6a2a2082a069aa5815d2024f893e13f88615392077eb34e9b06d` |
| sft_frac50 | `a9833492e49faa6db713a04f7c49c78249a7b7e1002b2233b81628bada273dc4` |
| base (supplied) | `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898` |

**External data and code:**
- Smol-SmolTalk (`HuggingFaceTB/smol-smoltalk` @ `f73fe857…`);
- IFEval (`google/IFEval` @ `966cd895…`);
- lm-evaluation-harness @ `d6de8164…`;
- course benchmarks: HellaSwag `Rowan/hellaswag`, PIQA `baber/piqa`, ARC `allenai/ai2_arc` (revisions pinned in `scripts/evaluate.py`);
- course tokenizer, base checkpoint and L2 validation file (`spindro/miniple-challenge` v1.1.0).

**Use of AI tools.** Code, the 38 preregistered prompts and the synthetic-data constraint sentences were written with the help of an AI assistant (Claude). All design decisions were preregistered, and all numbers come from the files listed above.

**References**
- Allal et al., 2025. *SmolLM2: When Smol Goes Big.* arXiv:2502.02737.
- Zhou et al., 2023. *Instruction-Following Evaluation for Large Language Models.* arXiv:2311.07911.
- Shi et al., 2024. *Instruction Tuning With Loss Over Instructions.* arXiv:2405.14394.
- Muennighoff et al., 2023. *Scaling Data-Constrained Language Models.* arXiv:2305.16264.
- Holtzman et al., 2020. *The Curious Case of Neural Text Degeneration.* ICLR 2020, arXiv:1904.09751.
- Paulus, Xiong and Socher, 2017. *A Deep Reinforced Model for Abstractive Summarization.* arXiv:1705.04304.
- Course repository `spindro/miniple-challenge` v1.1.0 (model, MuonAdamW optimizer, evaluation scripts).
