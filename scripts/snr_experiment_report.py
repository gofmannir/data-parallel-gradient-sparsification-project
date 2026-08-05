"""Adam-SNR Top-K vs magnitude Top-K report (project_plan.md M1-M3).

Reads data/mask_runs/<arm>/ (losses.parquet, meta.json, diag.parquet) and builds
reports/snr_experiment_report.pdf + reports/snr/*.png:
  - Pareto: final/best acc vs keep-fraction, mag vs snr x {no-EF, EF}, dense + random refs
  - acc-vs-step curves per rung (90 / 99 / 99.9% drop)
  - diagnostics: SNR-set vs magnitude-set overlap over time (are they different sets?)
  - results table + auto verdict

    python scripts/snr_experiment_report.py --data-dir data/mask_runs --out reports
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# rung -> {series -> arm dir name}
RUNGS = [0.90, 0.95, 0.99, 0.999]
ARMS = {
    ("mag", False): {0.90: "p2_mag90", 0.95: "p2_mag95", 0.99: "p2_mag99", 0.999: "mag999"},
    ("snr", False): {0.90: "snr90", 0.95: "snr95", 0.99: "snr99", 0.999: "snr999"},
    ("mag", True): {0.90: "mag_ef90", 0.99: "mag_ef99", 0.999: "mag_ef999"},
    ("snr", True): {0.90: "snr_ef90", 0.99: "snr_ef99", 0.999: "snr_ef999"},
    ("rand", False): {0.90: "p2_rand90", 0.99: "p2_rand99"},
    ("rand", True): {0.99: "rand_ef99"},
}
STYLE = {("mag", False): ("tab:blue", "--", "mag Top-K"), ("mag", True): ("tab:blue", "-", "mag Top-K + EF"),
         ("snr", False): ("tab:red", "--", "Adam-SNR Top-K"), ("snr", True): ("tab:red", "-", "Adam-SNR Top-K + EF"),
         ("rand", False): ("tab:gray", "--", "random"), ("rand", True): ("tab:gray", "-", "random + EF")}
DENSE = "p2_base"


def load(dd, arm):
    d = os.path.join(dd, arm)
    fp = os.path.join(d, "losses.parquet")
    if not os.path.exists(fp):
        return None, None
    df = pd.read_parquet(fp)
    df["loss_s"] = df.train_loss.rolling(150, min_periods=1).mean()
    meta = None
    mp = os.path.join(d, "meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    return df, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/mask_runs")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "snr"), exist_ok=True)

    D, M = {}, {}
    for key, rmap in ARMS.items():
        for q, arm in rmap.items():
            df, m = load(args.data_dir, arm)
            if df is not None:
                D[(key, q)] = df
                M[(key, q)] = m
    base_df, base_meta = load(args.data_dir, DENSE)

    def savef(pdf, fig, name):
        fig.savefig(os.path.join(args.out, "snr", name + ".png"), dpi=130, bbox_inches="tight")
        pdf.savefig(fig)
        plt.close(fig)

    def textpage(pdf, title, body):
        fig = plt.figure(figsize=(11, 8.5))
        plt.axis("off")
        fig.text(0.06, 0.93, title, fontsize=17, fontweight="bold", va="top")
        fig.text(0.06, 0.85, body, fontsize=10, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(os.path.join(args.out, "snr_experiment_report.pdf")) as pdf:
        textpage(pdf, "Adam-SNR Top-K vs magnitude Top-K", (
            "HYPOTHESIS (project plan): for a fixed communication budget (same K), selecting\n"
            "coordinates by SIGNAL-TO-NOISE (Adam's |m|/sqrt(v)) reaches better accuracy than\n"
            "selecting by MAGNITUDE (|g|), because magnitude wastes budget on noisy-but-large\n"
            "coordinates. Framing: magnitude = 'PCA on the gradient'; SNR = 'LDA on the gradient'.\n\n"
            "THE RULE (per worker, per step, worker-local):\n"
            "  m <- 0.9m + 0.1g ; v <- 0.999v + 0.001g^2   (moments of the RAW local stream)\n"
            "  score = |m_hat| / (sqrt(v_hat) + 1e-8)       (bias-corrected)\n"
            "  keep top-K coordinates by score; payload = EF-corrected value where EF is on.\n"
            "  Moments track the raw gradient every step -> dropped coords are never starved.\n\n"
            "BUDGET FAIRNESS: same K = identical nonzero count = identical bytes per step under\n"
            "any encoding -> exact apples-to-apples with magnitude Top-K.\n\n"
            "ARMS: ResNet-18/CIFAR-10, 4 non-IID workers (Dirichlet 0.3), Adam 1e-3, 10k steps.\n"
            "keep in {10%, 5%, 1%, 0.1%} x {mag, snr} x {no-EF, EF}; dense + random refs.\n"
            "(dense/mag-noEF/random arms reused from Phase 2 - identical recipe.)\n\n"
            "COLD START: at step 1 the SNR score is monotone in |g| (score ~ 1 - eps/|g|), so\n"
            "selection smoothly degrades to magnitude while moments warm up (measured overlap\n"
            "at step 0 ~ 0.99, dropping to ~6% by step 2 - the sets genuinely diverge)."))

        # ---- Pareto ----
        fig = plt.figure(figsize=(12, 5))
        fig.suptitle("Pareto: accuracy vs keep-fraction (same K = same bytes)", fontsize=13, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        for key in [("mag", False), ("snr", False), ("mag", True), ("snr", True)]:
            col, ls, lbl = STYLE[key]
            ks, fa, ba = [], [], []
            for q in RUNGS:
                if (key, q) in M and M[(key, q)] and M[(key, q)].get("final_test_acc"):
                    ks.append(1 - q)
                    fa.append(M[(key, q)]["final_test_acc"])
                    ba.append(M[(key, q)]["best_test_acc"])
            if ks:
                ax1.plot(ks, fa, marker="o", color=col, ls=ls, label=lbl)
                ax2.plot(ks, ba, marker="o", color=col, ls=ls, label=lbl)
        for key in [("rand", False), ("rand", True)]:
            col, ls, lbl = STYLE[key]
            for q, arm in ARMS[key].items():
                if (key, q) in M and M[(key, q)]:
                    ax1.scatter([1 - q], [M[(key, q)]["final_test_acc"]], color=col, marker="x", label=lbl)
                    ax2.scatter([1 - q], [M[(key, q)]["best_test_acc"]], color=col, marker="x", label=lbl)
                    lbl = None
        for ax, t in ((ax1, "final acc"), (ax2, "best acc")):
            if base_meta:
                ax.axhline(base_meta["final_test_acc" if t == "final acc" else "best_test_acc"],
                           color="k", lw=1, ls=":", label="dense")
            ax.set_xscale("log")
            ax.set_xlabel("keep fraction (K/P)")
            ax.set_title(t)
            ax.grid(alpha=0.3)
            h, l = ax.get_legend_handles_labels()
            uniq = dict(zip(l, h))
            ax.legend(uniq.values(), uniq.keys(), fontsize=7)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        savef(pdf, fig, "pareto")

        # ---- curves per rung ----
        fig = plt.figure(figsize=(13, 4.6))
        fig.suptitle("Test accuracy vs step per rung (solid = EF, dashed = no EF)", fontsize=12, fontweight="bold")
        for i, q in enumerate([0.90, 0.99, 0.999]):
            ax = fig.add_subplot(1, 3, i + 1)
            if base_df is not None:
                ta = base_df.dropna(subset=["test_acc"])
                ax.plot(ta.step, ta.test_acc, "k:", lw=1, label="dense")
            for key in [("mag", False), ("snr", False), ("mag", True), ("snr", True)]:
                if (key, q) in D:
                    col, ls, lbl = STYLE[key]
                    ta = D[(key, q)].dropna(subset=["test_acc"])
                    ax.plot(ta.step, ta.test_acc, color=col, ls=ls, label=lbl)
            ax.set_title(f"keep {100 * (1 - q):.1f}%")
            ax.set_xlabel("step")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        savef(pdf, fig, "curves")

        # ---- diagnostics: set overlap ----
        fig = plt.figure(figsize=(12, 4.6))
        fig.suptitle("Diagnostics: do SNR and magnitude select DIFFERENT coordinates?", fontsize=12, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        for key in [("snr", False), ("snr", True)]:
            for q, arm in ARMS[key].items():
                dp = os.path.join(args.data_dir, arm, "diag.parquet")
                if os.path.exists(dp):
                    dg = pd.read_parquet(dp)
                    _, ls, _ = STYLE[key]
                    ax1.plot(dg.step, dg.overlap, ls=ls, label=f"{arm} (keep {100 * (1 - q):.1f}%)")
                    ax2.plot(dg.step, dg.med_absg_snrkept / dg.med_absg_all.clip(lower=1e-12),
                             ls=ls, label=f"{arm}")
        ax1.set_title("|SNR-set ∩ mag-set| / K")
        ax1.set_xlabel("step")
        ax1.set_ylim(0, 1)
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=6)
        ax2.set_title("median |g| of SNR-kept ÷ median |g| overall")
        ax2.set_xlabel("step")
        ax2.set_yscale("log")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=6)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        savef(pdf, fig, "diagnostics")

        # ---- table + verdict ----
        rows = []
        for key, rmap in ARMS.items():
            for q in sorted(rmap):
                if (key, q) in M and M[(key, q)]:
                    m = M[(key, q)]
                    rows.append([rmap[q], f"{STYLE[key][2]}", f"{100 * (1 - q):.1f}%",
                                 f"{m.get('final_test_acc') or float('nan'):.4f}",
                                 f"{m.get('best_test_acc') or float('nan'):.4f}"])
        if base_meta:
            rows.insert(0, [DENSE, "dense", "100%", f"{base_meta['final_test_acc']:.4f}", f"{base_meta['best_test_acc']:.4f}"])
        if rows:
            fig = plt.figure(figsize=(11, 8.5))
            fig.suptitle("Results", fontsize=14, fontweight="bold")
            axt = fig.add_subplot(1, 1, 1)
            axt.axis("off")
            tb = axt.table(cellText=rows, colLabels=["arm", "rule", "keep", "final acc", "best acc"],
                           loc="center", cellLoc="center")
            tb.auto_set_font_size(False)
            tb.set_fontsize(9)
            tb.scale(1, 1.4)
            savef(pdf, fig, "results_table")

        lines = []
        for q in RUNGS:
            for ef in (False, True):
                km, ks = ("mag", ef), ("snr", ef)
                if (km, q) in M and (ks, q) in M and M[(km, q)] and M[(ks, q)]:
                    d = M[(ks, q)]["final_test_acc"] - M[(km, q)]["final_test_acc"]
                    db = M[(ks, q)]["best_test_acc"] - M[(km, q)]["best_test_acc"]
                    lines.append(f"  keep {100 * (1 - q):5.1f}%  EF={str(ef):5s}  SNR-mag: final {d:+.4f}  best {db:+.4f}")
        textpage(pdf, "Verdict: SNR minus magnitude (positive = SNR wins)", (
            "\n".join(lines) if lines else "  (arms incomplete)") + (
            "\n\nHOW TO READ\n"
            "  * Deltas within +-0.01 are single-seed noise.\n"
            "  * The hypothesis predicts SNR>mag especially at tight budgets (keep <= 1%).\n"
            "  * The EF rows test whether error feedback washes out the selector difference\n"
            "    (theory suggests it shrinks it - either outcome is informative).\n"
            "  * See diagnostics page: low overlap = the two rules genuinely pick different\n"
            "    coordinates, so any accuracy tie is a real 'equally good, different sets' result."))

    print("wrote", os.path.join(args.out, "snr_experiment_report.pdf"))


if __name__ == "__main__":
    main()
