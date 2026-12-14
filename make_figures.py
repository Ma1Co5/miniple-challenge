"""Figures for the track-E report: dev/L2 curves, IFEval per model, paired differences, training loss.

    python make_figures.py                 # reads runs/, writes figures/*.png
    python make_figures.py --runs-dir runs --out-dir figures

Every number comes from files written by sft_train.py, sft_eval.py and
ifeval_analysis.py; nothing is simulated. Per-model IFEval intervals are a
percentile bootstrap over the 541 prompts (10,000 resamples, seed 0); the
differences are the paired bootstraps already saved by the evaluation scripts.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Reference palette (dataviz skill, light mode): categorical slots in fixed order + text inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

RECIPES = [  # (run, label, colour slot, line style: 0 solid, 1 dashed, 2 dotted)
    ("sft_assistant", "SFT-risposte (seed 1337)", 0, 0),
    ("sft_assistant_s1338", "SFT-risposte (seed 1338)", 0, 1),
    ("sft_all", "SFT-tutto (seed 1337)", 1, 0),
    ("sft_all_s1338", "SFT-tutto (seed 1338)", 1, 1),
    ("sft_constraints4", "SFT-vincoli×4 (seed 1337)", 2, 0),
    ("sft_constraints4_s1338", "SFT-vincoli×4 (seed 1338)", 2, 1),
    ("sft_constraints4_s1339", "SFT-vincoli×4 (seed 1339)", 2, 2),
    ("sft_synth", "SFT-sintetici (seed 1337)", 3, 0),
    ("sft_synth_s1338", "SFT-sintetici (seed 1338)", 3, 1),
    ("sft_synth_s1339", "SFT-sintetici (seed 1339)", 3, 2),
]
LINESTYLES = ["-", (0, (4, 2)), (0, (1, 1.5))]
QUANTITY = [("sft_frac25", "25%", 105925), ("sft_frac50", "50%", 211850), ("sft_assistant", "100%", 423699)]
NOREPEAT = [  # models evaluated with the no-repeat 6-gram rule
    ("base50b", "Base 50B"),
    ("sft_frac25", "SFT-risposte · 25% dei dati"),
    ("sft_frac50", "SFT-risposte · 50% dei dati"),
    ("sft_assistant", "SFT-risposte"),
    ("sft_constraints4_s1339", "SFT-vincoli×4 · seed 1339"),
    ("sft_synth", "SFT-sintetici · seed 1337"),
    ("sft_synth_s1339", "SFT-sintetici · seed 1339"),
]
IFEVAL_MODELS = [
    ("base50b", "Base 50B"),
    ("sft_frac25", "SFT-risposte · 25% dei dati"),
    ("sft_frac50", "SFT-risposte · 50% dei dati"),
    ("sft_assistant", "SFT-risposte · seed 1337"),
    ("sft_assistant_s1338", "SFT-risposte · seed 1338"),
    ("sft_all", "SFT-tutto · seed 1337"),
    ("sft_all_s1338", "SFT-tutto · seed 1338"),
    ("sft_constraints4", "SFT-vincoli×4 · seed 1337"),
    ("sft_constraints4_s1338", "SFT-vincoli×4 · seed 1338"),
    ("sft_constraints4_s1339", "SFT-vincoli×4 · seed 1339"),
    ("sft_synth", "SFT-sintetici · seed 1337"),
    ("sft_synth_s1338", "SFT-sintetici · seed 1338"),
    ("sft_synth_s1339", "SFT-sintetici · seed 1339"),
]

LANG = "en"
DEC, THOUSANDS = ".", ","
EN = {
 "SFT-risposte (seed 1337)": "SFT-answers (seed 1337)",
 "SFT-risposte (seed 1338)": "SFT-answers (seed 1338)",
 "SFT-tutto (seed 1337)": "SFT-all-tokens (seed 1337)",
 "SFT-tutto (seed 1338)": "SFT-all-tokens (seed 1338)",
 "SFT-risposte · seed 1337": "SFT-answers · seed 1337",
 "SFT-risposte · seed 1338": "SFT-answers · seed 1338",
 "SFT-tutto · seed 1337": "SFT-all-tokens · seed 1337",
 "SFT-tutto · seed 1338": "SFT-all-tokens · seed 1338",
 "Esp. 1 · solo risposte − tutti i token, seed 1337": "Exp. 1 · answer-only − all-token loss, seed 1337",
 "Esp. 1 · solo risposte − tutti i token, seed 1338": "Exp. 1 · answer-only − all-token loss, seed 1338",
 "Esp. 1 · media dei due seed": "Exp. 1 · mean of the two seeds",
 "SFT-vincoli×4 (seed 1339)": "SFT-constraints×4 (seed 1339)",
 "SFT-sintetici (seed 1339)": "SFT-synthetic (seed 1339)",
 "SFT-vincoli×4 · seed 1339": "SFT-constraints×4 · seed 1339",
 "SFT-sintetici · seed 1339": "SFT-synthetic · seed 1339",
 "SFT-risposte · 25% dei dati": "SFT-answers · 25% of the data",
 "SFT-risposte · 50% dei dati": "SFT-answers · 50% of the data",
 "le 10 curve quasi coincidono\n(a fine training differiscono < 0,01)": "the 10 curves almost coincide\n(final difference < 0.01)",
 "Curve di training dei 10 modelli SFT da una epoca intera (valutazione ogni 10% dell'epoca)": "Training curves of the 10 full-epoch SFT models (evaluated every 10% of the epoch)",
 "Obiettivo: loss sulle sole risposte (8 modelli)": "Objective: loss on answer tokens only (8 models)",
 "Esp. 3 · sintetici − vincoli×4, seed 1339": "Exp. 3 · synthetic − constraints×4, seed 1339",
 "Esp. 3 · media dei tre seed": "Exp. 3 · mean of the three seeds",
 "Quantità · 25% − 100% dei dati": "Quantity · 25% − 100% of the data",
 "Quantità · 50% − 100% dei dati": "Quantity · 50% − 100% of the data",
 "Loss sulle risposte del test (più bassa = meglio)": "Test answer loss (lower = better)",
 "IFEval prompt strict; barre = IC 95% bootstrap": "IFEval prompt strict; bars = 95% bootstrap CI",
 "quota del train (conversazioni), una epoca ciascuno": "share of train (conversations), one epoch each",
 "Curva della quantità di dati (SFT-risposte, seed 1337): la loss migliora, IFEval no": "Data-quantity curve (SFT-answers, seed 1337): loss improves, IFEval does not",
 "Risposte IFEval che si fermano da sole": "IFEval answers that stop on their own",
 "% delle 541 risposte (grigio: greedy; blu: con la regola)": "% of the 541 answers (grey: greedy; blue: with the rule)",
 "IFEval strict: regola − greedy, stesso modello": "IFEval strict: rule − greedy, same model",
 "punti percentuali; barre = IC 95% bootstrap appaiato": "percentage points; bars = 95% CI, paired bootstrap",
 "Regola anti-ripetizione (vietato ripetere 6 token già scritti): analisi separata dalla greedy": "No-repeat rule (no 6-token sequence may be written twice): separate analysis, not the main greedy results",
 "loss sulle risposte del dev": "dev answer loss",
 "SFT-tutto (2 seed): obiettivo diverso, loss su tutti i token": "SFT-all-tokens (2 seeds): different objective, loss on every token",
 "Loss di training per aggiornamento (linea piena: media mobile su 100 aggiornamenti; chiara: valori registrati ogni 10)": "Training loss per update (solid: moving average over 100 updates; light: values logged every 10)",
 "SFT-vincoli×4 (seed 1337)": "SFT-constraints×4 (seed 1337)",
 "SFT-vincoli×4 (seed 1338)": "SFT-constraints×4 (seed 1338)",
 "SFT-sintetici (seed 1337)": "SFT-synthetic (seed 1337)",
 "SFT-sintetici (seed 1338)": "SFT-synthetic (seed 1338)",
 "SFT-risposte": "SFT-answers",
 "SFT-tutto": "SFT-all-tokens",
 "SFT-vincoli×4 · seed 1337": "SFT-constraints×4 · seed 1337",
 "SFT-vincoli×4 · seed 1338": "SFT-constraints×4 · seed 1338",
 "SFT-sintetici · seed 1337": "SFT-synthetic · seed 1337",
 "SFT-sintetici · seed 1338": "SFT-synthetic · seed 1338",
 "Loss sulle risposte del dev (più bassa = meglio)": "Dev answer loss (lower = better)",
 "Loss L2 congelata (più alta = più dimenticanza)": "Frozen L2 loss (higher = more forgetting)",
 "modello base 50B (prima della SFT)": "50B base model (before SFT)",
 "aggiornamenti (5.589 = 1 epoca, 366M posizioni di token)": "updates (5,589 = 1 epoch, 366M token positions)",
 "○ se copiare la domanda conta come errore: ": "○ if copying the prompt counts as a failure: ",
 "\n(il base ricopia la domanda in 418 risposte su 541)": "\n(the base model copies the prompt in 418 of 541 answers)",
 "IFEval, accuratezza prompt-level strict (541 prompt); barre = IC 95% bootstrap": "IFEval prompt-level strict accuracy (541 prompts); bars = 95% bootstrap CI",
 "IFEval per modello": "IFEval by model",
 "Esp. 1 · solo risposte − tutti i token": "Exp. 1 · answer-only − all-token loss",
 "Esp. 2 · vincoli×4 − solo risposte": "Exp. 2 · constraints×4 − answer-only",
 "Esp. 3 · sintetici − vincoli×4, seed 1337": "Exp. 3 · synthetic − constraints×4, seed 1337",
 "Esp. 3 · sintetici − vincoli×4, seed 1338": "Exp. 3 · synthetic − constraints×4, seed 1338",
 "Esp. 3 · istruzioni allenate (media seed)": "Exp. 3 · targeted instructions (seed mean)",
 "Esp. 3 · istruzioni di controllo (media seed)": "Exp. 3 · control instructions (seed mean)",
 "differenza in punti percentuali, IFEval strict (cerchi: per prompt; rombi: per istruzione)": "difference in percentage points, IFEval strict (circles: prompt-level; diamonds: instruction-level)",
 "\nbarre = IC 95% del bootstrap appaiato sui prompt": "\nbars = 95% CI, paired bootstrap over prompts",
 "differenza  [IC 95%]": "difference  [95% CI]",
 "Confronti tra ricette: cosa cambia davvero": "Recipe comparisons: what actually changes",
 "IC che non contiene lo zero (differenza reale)": "CI excludes zero (real difference)",
 "IC che contiene lo zero (non distinguibile dal caso)": "CI includes zero (indistinguishable from chance)"
}


def T(text):
    """Label in the chosen language (Italian source strings, English translation)."""
    return EN.get(text, text) if LANG == "en" else text


comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", DEC))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def evaluations(path: Path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ev = [r for r in rows if r.get("event") == "evaluation"]
    return [r["step"] for r in ev], [r["dev"]["loss"] for r in ev], [r["l2_loss"] for r in ev]


def fig_curves(runs: Path, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    panels = [(1, T("Loss sulle risposte del dev (più bassa = meglio)"), "loss"),
              (2, T("Loss L2 congelata (più alta = più dimenticanza)"), "loss")]
    base = None
    for run, label, slot, style_id in RECIPES:
        steps, dev, l2 = evaluations(runs / run / "metrics.jsonl")
        base = (dev[0], l2[0])
        for ax, (index, _, _) in zip(axes, panels):
            y = dev if index == 1 else l2
            ax.plot(steps, y, color=SERIES[slot], lw=2, ls=LINESTYLES[style_id],
                    marker="o", ms=4, label=T(label), solid_capstyle="round")
    for ax, (index, title, ylabel), ref in zip(axes, panels, base):
        style(ax)
        ax.axhline(ref, color=NEUTRAL, lw=1, ls=":")
        ax.text(2800, ref, T("modello base 50B (prima della SFT)"), color=TEXT2, fontsize=8,
                va="bottom" if index == 1 else "top", ha="center")
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel(T("aggiornamenti (5.589 = 1 epoca, 366M posizioni di token)"), color=TEXT2, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
        ax.yaxis.set_major_formatter(comma)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", THOUSANDS)))
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="center right")
    axes[0].text(5589, 1.21, T("le 10 curve quasi coincidono\n(a fine training differiscono < 0,01)"),
                 color=TEXT2, fontsize=8, ha="right", va="bottom")
    fig.suptitle(T("Curve di training dei 10 modelli SFT da una epoca intera (valutazione ogni 10% dell'epoca)"),
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(out / "fig1_curve_training.png", dpi=200, facecolor="white")
    plt.close(fig)


def bootstrap_ci(values, samples=10000, seed=0):
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return sum(values) / n, means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def fig_ifeval(runs: Path, out: Path):
    rows = []
    for run, label in IFEVAL_MODELS:
        data = [json.loads(line) for line in (runs / "eval" / run / "ifeval_responses.jsonl").read_text().splitlines()]
        rows.append((T(label), run, *bootstrap_ci([float(r["prompt_level_strict_acc"]) for r in data])))
    analysis = json.loads((runs / "eval" / "ifeval_analysis.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6), constrained_layout=True)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for i, (label, run, mean, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        colour = NEUTRAL if run == "base50b" else (SERIES[3] if "synth" in run else
                                                   SERIES[2] if "constraints" in run else SERIES[0])
        ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax.plot(mean, y, "o", ms=9, color=colour, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 0.006, y, f"{mean:.3f}".replace(".", DEC), va="center", fontsize=9, color=TEXT)
    adjusted = analysis["base50b"]["prompt_level_strict_acc_copy_counts_as_fail"]
    ax.plot(adjusted, len(rows) - 1, "o", ms=8, mfc="white", mec=NEUTRAL, mew=1.5)
    ax.text(adjusted, len(rows) - 1.38, T("○ se copiare la domanda conta come errore: ")
            + f"{adjusted:.3f}".replace(".", DEC) + T("\n(il base ricopia la domanda in 418 risposte su 541)"),
            fontsize=8, color=TEXT2, ha="left", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9.5, color=TEXT)
    ax.set_xlim(0, 0.30)
    ax.xaxis.set_major_formatter(comma)
    ax.set_xlabel(T("IFEval, accuratezza prompt-level strict (541 prompt); barre = IC 95% bootstrap"),
                  color=TEXT2, fontsize=9)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    fig.suptitle(T("IFEval per modello"), color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(out / "fig2_ifeval_modelli.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_differences(runs: Path, out: Path):
    ev = runs / "eval"
    def cmp(name):
        r = json.loads((ev / name).read_text())["prompt_level_strict_acc"]
        return r["difference"], *r["ci95"]
    seeds = json.loads((ev / "seeds3_comparison.json").read_text())
    exp1 = json.loads((ev / "seeds_exp1_comparison.json").read_text())["prompt_level_strict"]
    def pooled(key):
        r = seeds[key]
        return r["difference"], *r["ci95"]
    rows = [
        (T("Esp. 1 · solo risposte − tutti i token, seed 1337"), cmp("compare_sft_assistant_vs_sft_all.json"), "prompt"),
        (T("Esp. 1 · solo risposte − tutti i token, seed 1338"), cmp("compare_sft_assistant_s1338_vs_sft_all_s1338.json"), "prompt"),
        (T("Esp. 1 · media dei due seed"), (exp1["difference"], *exp1["ci95"]), "prompt"),
        (T("Esp. 2 · vincoli×4 − solo risposte"), cmp("compare_sft_constraints4_vs_sft_assistant.json"), "prompt"),
        (T("Esp. 3 · sintetici − vincoli×4, seed 1337"), cmp("compare_sft_synth_vs_sft_constraints4.json"), "prompt"),
        (T("Esp. 3 · sintetici − vincoli×4, seed 1338"), cmp("compare_sft_synth_s1338_vs_sft_constraints4_s1338.json"), "prompt"),
        (T("Esp. 3 · sintetici − vincoli×4, seed 1339"), cmp("compare_sft_synth_s1339_vs_sft_constraints4_s1339.json"), "prompt"),
        (T("Esp. 3 · media dei tre seed"), pooled("prompt_level_strict"), "prompt"),
        (T("Esp. 3 · istruzioni allenate (media seed)"), pooled("prereg_treated"), "instr"),
        (T("Esp. 3 · istruzioni di controllo (media seed)"), pooled("prereg_control"), "instr"),
        (T("Quantità · 25% − 100% dei dati"), cmp("compare_sft_frac25_vs_sft_assistant.json"), "prompt"),
        (T("Quantità · 50% − 100% dei dati"), cmp("compare_sft_frac50_vs_sft_assistant.json"), "prompt"),
    ]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.6), constrained_layout=True)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(0, color=TEXT2, lw=1)
    for i, (label, (d, lo, hi), kind) in enumerate(rows):
        y = len(rows) - 1 - i
        significant = lo > 0 or hi < 0
        colour = SERIES[0] if significant else NEUTRAL
        ax.plot([lo * 100, hi * 100], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax.plot(d * 100, y, "D" if kind == "instr" else "o", ms=8, color=colour if significant else "white",
                markeredgecolor=colour, markeredgewidth=2)
        txt = f"{d * 100:+.1f}  [{lo * 100:+.1f}; {hi * 100:+.1f}]".replace(".", DEC)
        ax.text(1.02, y, txt, va="center", ha="left", fontsize=8.5, color=TEXT,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9.5, color=TEXT)
    ax.set_xlim(-6, 11)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}".replace("+0", "0")))
    ax.set_xlabel(T("differenza in punti percentuali, IFEval strict (cerchi: per prompt; rombi: per istruzione)")
                  + T("\nbarre = IC 95% del bootstrap appaiato sui prompt"), color=TEXT2, fontsize=9)
    ax.text(1.02, len(rows) - 0.35, T("differenza  [IC 95%]"), transform=ax.get_yaxis_transform(),
            fontsize=8.5, color=TEXT2, ha="left", va="bottom")
    fig.suptitle(T("Confronti tra ricette: cosa cambia davvero"), color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.legend(handles=[
        Line2D([], [], marker="o", color=SERIES[0], lw=2, label=T("IC che non contiene lo zero (differenza reale)")),
        Line2D([], [], marker="o", color=NEUTRAL, mfc="white", lw=2, label=T("IC che contiene lo zero (non distinguibile dal caso)")),
    ], frameon=False, fontsize=8.5, loc="upper right", ncol=2, labelcolor=TEXT)
    fig.savefig(out / "fig3_confronti.png", dpi=200, facecolor="white")
    plt.close(fig)


def training_losses(path: Path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    tr = [r for r in rows if r.get("event") == "train"]
    return [r["step"] for r in tr], [r["loss"] for r in tr]


def moving_average(values, window: int):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def fig_train(runs: Path, out: Path, window: int = 10):
    """Training objective per update (logged every 10 updates) next to the dev answer loss.

    The all-token run optimises a different objective (loss on every token), so it gets its own panel.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True, sharey=True)
    for run, label, slot, style_id in RECIPES:
        ax = axes[1] if run.startswith("sft_all") else axes[0]
        steps, loss = training_losses(runs / run / "metrics.jsonl")
        ls = LINESTYLES[style_id]
        ax.plot(steps, loss, color=SERIES[slot], lw=0.6, alpha=0.25)
        ax.plot(steps, moving_average(loss, window), color=SERIES[slot], lw=2, ls=ls, label=T(label))
    for ax, run, name in ((axes[0], "sft_assistant", "SFT-risposte"), (axes[1], "sft_all", "SFT-tutto")):  # seed 1337
        ev_steps, dev, _ = evaluations(runs / run / "metrics.jsonl")
        ax.plot(ev_steps, dev, ls="none", marker="o", ms=5, mfc="white", mec=TEXT, mew=1.3,
                label=T("loss sulle risposte del dev") + f" ({T(name)})")
    titles = [T("Obiettivo: loss sulle sole risposte (8 modelli)"),
              T("SFT-tutto (2 seed): obiettivo diverso, loss su tutti i token")]
    for ax, title in zip(axes, titles):
        style(ax)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel(T("aggiornamenti (5.589 = 1 epoca, 366M posizioni di token)"), color=TEXT2, fontsize=9)
        ax.yaxis.set_major_formatter(comma)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", THOUSANDS)))
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right")
    axes[0].set_ylabel("loss", color=TEXT2, fontsize=9)
    fig.suptitle(T("Loss di training per aggiornamento (linea piena: media mobile su 100 aggiornamenti; "
                   "chiara: valori registrati ogni 10)"), color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(out / "fig4_loss_training.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_quantity(runs: Path, out: Path):
    """Data-quantity curve: one epoch on 25%, 50% and 100% of the training conversations."""
    ev = runs / "eval"
    xs = list(range(len(QUANTITY)))
    test = [json.loads((ev / run / "report.json").read_text())["test_loss"]["loss"] for run, _, _ in QUANTITY]
    l2 = [json.loads((ev / run / "l2_validation.json").read_text())["loss"] for run, _, _ in QUANTITY]
    ife = []
    for run, _, _ in QUANTITY:
        data = [json.loads(line) for line in (ev / run / "ifeval_responses.jsonl").read_text().split("\n") if line.strip()]
        ife.append(bootstrap_ci([float(r["prompt_level_strict_acc"]) for r in data]))
    labels = [f"{share}\n{n:,}".replace(",", THOUSANDS) for _, share, n in QUANTITY]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    panels = [(T("Loss sulle risposte del test (più bassa = meglio)"), test, 4),
              (T("Loss L2 congelata (più alta = più dimenticanza)"), l2, 3),
              (T("IFEval prompt strict; barre = IC 95% bootstrap"), None, 3)]
    for ax, (title, values, digits) in zip(axes, panels):
        style(ax)
        ax.set_title(title, color=TEXT, fontsize=10.5, loc="left")
        if values is not None:
            ax.plot(xs, values, color=SERIES[0], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5)
            for x, v in zip(xs, values):
                ax.text(x, v, f"  {v:.{digits}f}".replace(".", DEC), fontsize=8.5, color=TEXT, va="bottom", ha="left")
        else:
            for x, (mean, lo, hi) in zip(xs, ife):
                ax.plot([x, x], [lo, hi], color=SERIES[0], lw=2, solid_capstyle="round")
                ax.plot(x, mean, "o", ms=8, color=SERIES[0], markeredgecolor="white", markeredgewidth=1.5)
                ax.text(x, mean, f"  {mean:.3f}".replace(".", DEC), fontsize=8.5, color=TEXT, va="center", ha="left")
            ax.set_ylim(0, 0.2)
        ax.set_xticks(xs, labels, fontsize=8.5, color=TEXT2)
        ax.set_xlim(-0.4, len(xs) - 0.4)
        ax.yaxis.set_major_formatter(comma)
        ax.set_xlabel(T("quota del train (conversazioni), una epoca ciascuno"), color=TEXT2, fontsize=8.5)
    fig.suptitle(T("Curva della quantità di dati (SFT-risposte, seed 1337): la loss migliora, IFEval no"),
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(out / "fig5_quantita_dati.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_norepeat(runs: Path, out: Path):
    """No-repeat 6-gram decoding (separate analysis) against greedy for the same checkpoint."""
    ev = runs / "eval"
    rows = []
    for run, label in NOREPEAT:
        greedy = json.loads((ev / run / "report.json").read_text())["ifeval"]["stopping"]["stopped_with_assistant_end"]
        rule = json.loads((ev / f"norep6_{run}" / "report.json").read_text())["ifeval"]["stopping"]["stopped_with_assistant_end"]
        c = json.loads((ev / f"compare_norep6_{run}_vs_{run}.json").read_text())["prompt_level_strict_acc"]
        rows.append((T(label), greedy, rule, c["difference"], *c["ci95"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(rows) + 1.9), constrained_layout=True, sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in axes:
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax = axes[0]
    for i, (label, greedy, rule, *_rest) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([greedy * 100, rule * 100], [y, y], color=GRID, lw=3, solid_capstyle="round")
        ax.plot(greedy * 100, y, "o", ms=8, color=NEUTRAL, markeredgecolor="white", markeredgewidth=1.5)
        ax.plot(rule * 100, y, "o", ms=8, color=SERIES[0], markeredgecolor="white", markeredgewidth=1.5)
        ax.text(max(greedy, rule) * 100 + 2, y, f"{greedy * 100:.0f}% → {rule * 100:.0f}%", va="center",
                fontsize=8.5, color=TEXT)
    ax.set_xlim(-2, 112)
    ax.set_title(T("Risposte IFEval che si fermano da sole"), color=TEXT, fontsize=10.5, loc="left")
    ax.set_xlabel(T("% delle 541 risposte (grigio: greedy; blu: con la regola)"), color=TEXT2, fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9.5, color=TEXT)
    ax = axes[1]
    ax.axvline(0, color=TEXT2, lw=1)
    for i, (label, _g, _r, d, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        significant = lo > 0 or hi < 0
        colour = SERIES[1] if significant else NEUTRAL
        ax.plot([lo * 100, hi * 100], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax.plot(d * 100, y, "o", ms=8, color=colour if significant else "white", markeredgecolor=colour,
                markeredgewidth=2)
        ax.text(hi * 100 + 0.4, y, f"{d * 100:+.1f}".replace(".", DEC), va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(-7, 6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}".replace("+0", "0")))
    ax.set_title(T("IFEval strict: regola − greedy, stesso modello"), color=TEXT, fontsize=10.5, loc="left")
    ax.set_xlabel(T("punti percentuali; barre = IC 95% bootstrap appaiato"), color=TEXT2, fontsize=8.5)
    fig.suptitle(T("Regola anti-ripetizione (vietato ripetere 6 token già scritti): analisi separata dalla greedy"),
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(out / "fig6_anti_ripetizione.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=Path("figures"))
    p.add_argument("--lang", choices=("en", "it"), default="en")
    args = p.parse_args()
    global LANG, DEC, THOUSANDS
    LANG = args.lang
    DEC, THOUSANDS = (".", ",") if LANG == "en" else (",", ".")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_curves(args.runs_dir, args.out_dir)
    fig_ifeval(args.runs_dir, args.out_dir)
    fig_differences(args.runs_dir, args.out_dir)
    fig_train(args.runs_dir, args.out_dir)
    fig_quantity(args.runs_dir, args.out_dir)
    fig_norepeat(args.runs_dir, args.out_dir)
    print(f"saved 6 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
