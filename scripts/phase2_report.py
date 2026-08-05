"""Phase-2 report: (1) sparsity ladder phase-diagram (where do selection rules separate?),
(2) drop-C0 adversarial control (does coordinate identity matter?), (3) IID-vs-non-IID
consensus (why do workers disagree?).

Reads data/mask_runs/p2_* (+ phase-1 arms for comparison windows) and builds
reports/phase2_report.pdf + reports/phase2/*.png.

    python scripts/phase2_report.py --data-dir data/mask_runs --out reports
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

QS = [0.90, 0.95, 0.99]
RULES = {"mag": ("mag_topk (drop smallest |g|)", "tab:blue"),
         "rand": ("random (same budget)", "tab:gray"),
         "c1s": ("c1score (drop most C1-like)", "tab:red")}


def load(d):
    fp = os.path.join(d, "losses.parquet")
    if not os.path.exists(fp):
        return None, None
    df = pd.read_parquet(fp)
    df["loss_s"] = df.train_loss.rolling(150, min_periods=1).mean()
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else None
    return df, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/mask_runs")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "phase2"), exist_ok=True)
    dd = args.data_dir

    def savef(pdf, fig, name):
        fig.savefig(os.path.join(args.out, "phase2", name + ".png"), dpi=130, bbox_inches="tight")
        pdf.savefig(fig)
        plt.close(fig)

    def textpage(pdf, title, body):
        fig = plt.figure(figsize=(11, 8.5))
        plt.axis("off")
        fig.text(0.06, 0.93, title, fontsize=17, fontweight="bold", va="top")
        fig.text(0.06, 0.85, body, fontsize=10, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

    base_df, base_meta = load(os.path.join(dd, "p2_base"))
    with PdfPages(os.path.join(args.out, "phase2_report.pdf")) as pdf:
        textpage(pdf, "Phase 2 -- where does gradient selection start to matter?", (
            "Three follow-up experiments (all ResNet-18/CIFAR-10, 10k steps, 4 non-IID workers\n"
            "unless stated; same recipe as before):\n\n"
            "1. SPARSITY LADDER: drop 90/95/99% of coordinates per worker per step under three\n"
            "   rules -- magnitude (drop smallest |g|), random, c1score (drop the most C1-like by\n"
            "   the prior's cluster-affinity score). Phase 1 showed ~40% drop is harmless for any\n"
            "   rule; this finds the density where the rules SEPARATE and which survives deepest.\n\n"
            "2. DROP-C0 ADVERSARIAL CONTROL: drop the coordinates classified into C0 (the LARGE,\n"
            "   worker-agreeing cluster) instead of C1. If this damages training while dropping\n"
            "   C1 didn't, coordinate IDENTITY matters -- the clustering captures communication\n"
            "   value, and 'C1 is dispensable' is a real asymmetry, not 'anything goes'.\n\n"
            "3. CONSENSUS: IID vs non-IID: Phase 1 found only ~9% of coords are UNANIMOUSLY C1\n"
            "   (vs 42% per-worker) -> workers disagree massively. Re-running consensus with IID\n"
            "   shards tests whether that disagreement is DATA HETEROGENEITY (unanimity should\n"
            "   jump) or MINI-BATCH NOISE (unchanged). K=2 (majority-ish) traces the frontier."))

        # ---- 1. ladder phase diagram ----
        fig = plt.figure(figsize=(12, 5))
        fig.suptitle("Sparsity ladder: final / best test acc vs drop fraction (10k steps)", fontsize=13, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        for key, (lbl, col) in RULES.items():
            fa, ba, qs = [], [], []
            for q in QS:
                _, m = load(os.path.join(dd, f"p2_{key}{int(q * 100)}"))
                if m and m.get("final_test_acc"):
                    qs.append(q)
                    fa.append(m["final_test_acc"])
                    ba.append(m["best_test_acc"])
            ax1.plot(qs, fa, "-o", color=col, label=lbl)
            ax2.plot(qs, ba, "-o", color=col, label=lbl)
        for ax, t in ((ax1, "final acc"), (ax2, "best acc")):
            if base_meta and base_meta.get("final_test_acc"):
                ax.axhline(base_meta["best_test_acc" if t == "best acc" else "final_test_acc"],
                           color="k", ls="--", lw=1, label="dense baseline (10k)")
            ax.set_xlabel("drop fraction")
            ax.set_title(t)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        savef(pdf, fig, "ladder_phase_diagram")

        fig = plt.figure(figsize=(13, 4.6))
        fig.suptitle("Ladder: test-acc curves per density", fontsize=13, fontweight="bold")
        for i, q in enumerate(QS):
            ax = fig.add_subplot(1, 3, i + 1)
            if base_df is not None:
                ta = base_df.dropna(subset=["test_acc"])
                ax.plot(ta.step, ta.test_acc, "k--", lw=1, label="baseline")
            for key, (lbl, col) in RULES.items():
                df, _ = load(os.path.join(dd, f"p2_{key}{int(q * 100)}"))
                if df is not None:
                    ta = df.dropna(subset=["test_acc"])
                    ax.plot(ta.step, ta.test_acc, color=col, label=lbl.split(" ")[0])
            ax.set_title(f"drop {q:.0%}")
            ax.set_xlabel("step")
            ax.set_ylim(0, 1)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        savef(pdf, fig, "ladder_curves")

        # ---- 2. drop-C0 asymmetry ----
        fig = plt.figure(figsize=(12, 5))
        fig.suptitle("Asymmetry control: drop C0 (large/agreeing) vs drop C1 (quiet bulk)", fontsize=13, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        arms = [("p2_base", "baseline (dense)", "k"), ("p2_c0drop", "drop C0", "tab:orange"),
                ("resnet18_c1", "drop C1 (phase 1, first 10k)", "tab:red")]
        for name, lbl, col in arms:
            df, _ = load(os.path.join(dd, name))
            if df is None:
                continue
            df = df[df.step <= 10000]
            sty = dict(color=col, ls="--", lw=1) if col == "k" else dict(color=col)
            ax1.plot(df.step, df.loss_s, label=lbl, **sty)
            ta = df.dropna(subset=["test_acc"])
            ax2.plot(ta.step, ta.test_acc, "-o", ms=2.5, label=lbl, **sty)
        ax1.set_yscale("log")
        ax1.set_title("train loss (smoothed)")
        ax1.set_xlabel("step")
        ax1.legend(fontsize=8)
        ax2.set_title("test accuracy")
        ax2.set_xlabel("step")
        ax2.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        savef(pdf, fig, "c0_asymmetry")

        # ---- 3. consensus IID vs non-IID + K sweep ----
        fig = plt.figure(figsize=(12, 5))
        fig.suptitle("Consensus: unanimity rate & convergence -- IID vs non-IID, K=2 vs K=4", fontsize=13, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        cons = [("resnet18_c1_consensus", "non-IID, K=4 (phase 1)", "tab:purple"),
                ("p2_cons_iid", "IID, K=4", "tab:green"),
                ("p2_cons_k2", "non-IID, K=2", "tab:brown")]
        for name, lbl, col in cons:
            df, _ = load(os.path.join(dd, name))
            if df is None:
                continue
            df = df[df.step <= 10000]
            dcols = [c for c in df.columns if c.startswith("drop_w")]
            ax1.plot(df.step, df[dcols].mean(axis=1).rolling(150, min_periods=1).mean(), color=col, label=lbl)
            ta = df.dropna(subset=["test_acc"])
            ax2.plot(ta.step, ta.test_acc, "-o", ms=2.5, color=col, label=lbl)
        ax1.set_title("consensus drop rate (fraction agreed)")
        ax1.set_xlabel("step")
        ax1.set_ylim(0, 1)
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)
        ax2.set_title("test accuracy")
        ax2.set_xlabel("step")
        ax2.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        savef(pdf, fig, "consensus_iid")

        # ---- results table ----
        rows = []
        names = ["p2_base"] + [f"p2_{k}{int(q * 100)}" for k in RULES for q in QS] + \
                ["p2_c0drop", "p2_cons_iid", "p2_cons_k2"]
        for n in names:
            _, m = load(os.path.join(dd, n))
            if m:
                rows.append([n, m["mode"], f"{m.get('final_test_acc') or float('nan'):.4f}",
                             f"{m.get('best_test_acc') or float('nan'):.4f}", f"{m['avg_drop']:.1%}"])
        if rows:
            fig = plt.figure(figsize=(11, 8.5))
            fig.suptitle("Phase-2 results", fontsize=14, fontweight="bold")
            axt = fig.add_subplot(1, 1, 1)
            axt.axis("off")
            tb = axt.table(cellText=rows, colLabels=["arm", "mode", "final acc", "best acc", "avg drop"],
                           loc="center", cellLoc="center")
            tb.auto_set_font_size(False)
            tb.set_fontsize(9)
            tb.scale(1, 1.5)
            savef(pdf, fig, "phase2_table")

    print("wrote", os.path.join(args.out, "phase2_report.pdf"))


if __name__ == "__main__":
    main()
