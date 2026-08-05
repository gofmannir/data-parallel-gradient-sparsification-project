"""Report for the C1 masked all-reduce experiment: does training still converge when
each worker drops its C1-classified (low-magnitude bulk) gradient coordinates?

Reads data/mask_runs/<model>_<mode>/ (losses.parquet, layerprof.parquet, meta.json)
for model in {resnet18, vgg11} x mode in {baseline, c1, random} and builds
reports/mask_experiment_report.pdf + reports/mask/*.png.

    python scripts/mask_experiment_report.py --data-dir data/mask_runs --out reports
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

MODELS = ["resnet18", "vgg11"]
MODES = ["baseline", "c1", "random", "c1_consensus"]
MODE_COLOR = {"baseline": "tab:blue", "c1": "tab:red", "random": "tab:gray", "c1_consensus": "tab:purple"}
MODE_LBL = {"baseline": "baseline (dense all-reduce)", "c1": "C1-masked (drop C1, no EF)",
            "random": "random drop (same budget)",
            "c1_consensus": "C1 consensus (ALL workers agree -> full silencing)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/mask_runs")
    ap.add_argument("--prior", default="models/cluster_prior.json")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "mask"), exist_ok=True)
    prior = json.load(open(args.prior))

    D, M = {}, {}
    for mdl in MODELS:
        for mode in MODES:
            d = os.path.join(args.data_dir, f"{mdl}_{mode}")
            if os.path.exists(os.path.join(d, "losses.parquet")):
                df = pd.read_parquet(os.path.join(d, "losses.parquet"))
                df["loss_s"] = df.train_loss.rolling(200, min_periods=1).mean()
                dcols = [c for c in df.columns if c.startswith("drop_w")]
                df["drop_mean"] = df[dcols].mean(1)
                D[(mdl, mode)] = df
                M[(mdl, mode)] = json.load(open(os.path.join(d, "meta.json")))

    def savef(pdf, fig, name):
        fig.savefig(os.path.join(args.out, "mask", name + ".png"), dpi=130, bbox_inches="tight")
        pdf.savefig(fig)
        plt.close(fig)

    def textpage(pdf, title, body):
        fig = plt.figure(figsize=(11, 8.5))
        plt.axis("off")
        fig.text(0.06, 0.93, title, fontsize=17, fontweight="bold", va="top")
        fig.text(0.06, 0.85, body, fontsize=10, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(os.path.join(args.out, "mask_experiment_report.pdf")) as pdf:
        textpage(pdf, "C1 masked all-reduce -- does training still converge?", (
            "THE EXPERIMENT (instructor's ask):\n"
            "  The whole-data k-means on 1.44B collected gradient rows found 4 clusters; C1 is the\n"
            "  LOW-MAGNITUDE BULK (37% of rows: lowest log|g| -5.59, lowest rank/ewma-snr).\n"
            "  Here, during FRESH training, every worker classifies EVERY gradient coordinate each\n"
            "  step with that fixed prior and does NOT send C1-classified coordinates to the\n"
            "  all-reduce. No error feedback -- dropped means gone. Aggregation = sum(sent)/N.\n\n"
            "WORKER-LOCAL IDENTIFICATION (deployment-faithful):\n"
            "  7 of the 8 clustering features are computable by a worker alone (log|g|, log(sqrt v),\n"
            "  log|m|, snr, ewma_snr, per-layer mag_rank from its OWN grad + OWN local Adam moments,\n"
            "  + static depth). w_signagree needs other workers -> EXCLUDED. On held-out collected\n"
            f"  rows, the 7-dim rule matches the full 8-dim C1-vs-rest decision {prior['agree_c1_vs_rest']:.1%}.\n\n"
            "ARMS (per model: ResNet-18/C10 and VGG-11/C10, same recipe as the collections --\n"
            "  Adam lr 1e-3, batch 128, 4 non-IID Dirichlet(0.3) workers, 30k steps):\n"
            "  baseline  dense mean all-reduce\n"
            "  c1        drop C1-classified coords (the experiment)\n"
            "  random    drop RANDOM coords at the same per-(step,worker) rate -- the control that\n"
            "            tells us whether the C1 rule matters or any equal-size drop behaves the same."))

        for mdl in MODELS:
            fig = plt.figure(figsize=(12, 5))
            fig.suptitle(f"{mdl}: convergence under C1 masking", fontsize=13, fontweight="bold")
            ax1 = fig.add_subplot(1, 2, 1)
            ax2 = fig.add_subplot(1, 2, 2)
            for mode in MODES:
                if (mdl, mode) not in D:
                    continue
                df = D[(mdl, mode)]
                ax1.plot(df.step, df.loss_s, color=MODE_COLOR[mode], label=MODE_LBL[mode], lw=1.2)
                ta = df.dropna(subset=["test_acc"])
                ax2.plot(ta.step, ta.test_acc, "-o", ms=3, color=MODE_COLOR[mode], label=MODE_LBL[mode])
            ax1.set_yscale("log")
            ax1.set_xlabel("step")
            ax1.set_title("train loss (smoothed)")
            ax1.legend(fontsize=8)
            ax2.set_xlabel("step")
            ax2.set_title("test accuracy")
            ax2.legend(fontsize=8)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            savef(pdf, fig, f"curves_{mdl}")

        fig = plt.figure(figsize=(12, 4.6))
        fig.suptitle("How much is dropped (C1 arm): per-step mean drop fraction", fontsize=12, fontweight="bold")
        for i, mdl in enumerate(MODELS):
            ax = fig.add_subplot(1, 2, i + 1)
            if (mdl, "c1") in D:
                df = D[(mdl, "c1")]
                ax.plot(df.step, df.drop_mean.rolling(200, min_periods=1).mean(), color="tab:red", lw=1.0)
            ax.set_ylim(0, 1)
            ax.set_xlabel("step")
            ax.set_title(mdl)
            ax.grid(alpha=0.3)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        savef(pdf, fig, "drop_rate")

        fig = plt.figure(figsize=(12, 4.6))
        fig.suptitle("WHERE it drops: per-layer drop fraction (C1 arm, snapshots)", fontsize=12, fontweight="bold")
        for i, mdl in enumerate(MODELS):
            ax = fig.add_subplot(1, 2, i + 1)
            fp = os.path.join(args.data_dir, f"{mdl}_c1", "layerprof.parquet")
            if os.path.exists(fp):
                lp = pd.read_parquet(fp).groupby(["step", "layer_id"]).drop_frac.mean().reset_index()
                sc = ax.scatter(lp.layer_id, lp.drop_frac, c=lp.step, cmap="viridis", s=12, alpha=0.7)
                fig.colorbar(sc, ax=ax, label="step")
            ax.set_xlabel("layer id")
            ax.set_ylabel("drop fraction")
            ax.set_ylim(0, 1)
            ax.set_title(mdl)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        savef(pdf, fig, "layer_profile")

        rows = []
        for mdl in MODELS:
            for mode in MODES:
                if (mdl, mode) in M:
                    m = M[(mdl, mode)]
                    rows.append([mdl, mode, f"{m['final_test_acc']:.4f}" if m["final_test_acc"] else "-",
                                 f"{m['best_test_acc']:.4f}" if m["best_test_acc"] else "-",
                                 f"{m['final_train_loss']:.4f}", f"{m['avg_drop']:.1%}"])
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("Results table", fontsize=14, fontweight="bold")
        axt = fig.add_subplot(1, 1, 1)
        axt.axis("off")
        tb = axt.table(cellText=rows, colLabels=["model", "arm", "final acc", "best acc", "final loss", "avg drop"],
                       loc="center", cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(9)
        tb.scale(1, 1.6)
        savef(pdf, fig, "results_table")

        concl = []
        for mdl in MODELS:
            if (mdl, "baseline") in M and (mdl, "c1") in M:
                b, c = M[(mdl, "baseline")], M[(mdl, "c1")]
                if b["final_test_acc"] and c["final_test_acc"]:
                    d = c["final_test_acc"] - b["final_test_acc"]
                    concl.append(f"  {mdl}: C1-masked final acc {c['final_test_acc']:.4f} vs baseline "
                                 f"{b['final_test_acc']:.4f} (delta {d:+.4f}), avg drop {c['avg_drop']:.1%}")
        textpage(pdf, "Reading the result", (
            "CONVERGENCE VERDICT:\n" + ("\n".join(concl) if concl else "  (arms incomplete)") + "\n\n"
            "HOW TO READ:\n"
            "  * If the c1 curve tracks the baseline: the C1 gradients were indeed dispensable --\n"
            "    training converges without ever communicating them (supports selective all-reduce).\n"
            "  * Compare c1 vs random-at-same-budget: if c1 does BETTER, the prior identifies\n"
            "    coordinates that are safer to drop than chance -> the clustering carries real\n"
            "    signal about communication value. If they tie, any equal-size drop suffices.\n"
            "  * Drop-rate dynamics: high at step 0 (cold moments look 'dead'), settling after\n"
            "    warm-up; typically rising later as converged gradients shrink toward C1.\n\n"
            "CAVEATS:\n"
            "  * No error feedback -- this isolates 'never send C1' in its purest form.\n"
            "  * The prior was fit on training runs WITHOUT masking; masking shifts the gradient\n"
            "    distribution mid-run (mild distribution shift, inherent to the design).\n"
            "  * ewma_snr updates every step here vs every 4th step in collection (same beta).\n"
            "  * mag_rank is percentile within a layer over ALL its coords (collection: within the\n"
            "    sampled subset) -- same percentile semantics."))

    print("wrote", os.path.join(args.out, "mask_experiment_report.pdf"))


if __name__ == "__main__":
    main()
