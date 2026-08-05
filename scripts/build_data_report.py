"""Build an executive-summary PDF of the COLLECTED RAW DATA (no labels).

Reads sampled shards under data/samples/<run>/ and writes
reports/data_collection_report.pdf.
    python scripts/build_data_report.py
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

RUNS = {
    "gen_resnet18_cifar10": "ResNet-18 / CIFAR-10",
    "gen_resnet18_cifar100": "ResNet-18 / CIFAR-100",
    "gen_smallcnn_cifar10": "SmallCNN / CIFAR-10",
}
COLORS = {"gen_resnet18_cifar10": "tab:blue", "gen_resnet18_cifar100": "tab:orange",
          "gen_smallcnn_cifar10": "tab:green"}
COLS = ["step", "worker_id", "depth_frac", "abs_g", "snr", "sqrt_v", "mag_rank", "w_signagree", "g_agg"]
SAMPLE_DIR = "data/samples"
OUT = "reports/data_collection_report.pdf"


def load_run(run):
    files = sorted(glob.glob(os.path.join(SAMPLE_DIR, run, "shard_*.parquet")))
    return pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True)


def text_page(pdf, title, body, subtitle=None):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.93, title, fontsize=20, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.08, 0.885, subtitle, fontsize=11, color="gray", va="top")
    fig.text(0.08, 0.83, body, fontsize=10, va="top", family="monospace")
    plt.axis("off")
    pdf.savefig(fig); plt.close(fig)


def fig_page(pdf, build_axes, title, caption):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.96)
    build_axes(fig)
    fig.text(0.08, 0.085, caption, fontsize=9.5, va="top", wrap=True, color="#222222")
    pdf.savefig(fig); plt.close(fig)


def main():
    os.makedirs("reports", exist_ok=True)
    agg, samples = {}, {}
    for run in RUNS:
        df = load_run(run)
        samples[run] = df.sample(n=min(200000, len(df)), random_state=0)
        agg[run] = {
            "trend": df.groupby("step")[["abs_g", "snr"]].mean(),
            "wsign": df["w_signagree"].round(3).value_counts(normalize=True).sort_index(),
            "depth": df.groupby("depth_frac")[["abs_g", "snr"]].mean(),
            "mean_snr": float(df.snr.mean()), "mean_wsign": float(df.w_signagree.mean()),
            "mean_absg": float(df.abs_g.mean()),
        }
        del df

    with PdfPages(OUT) as pdf:
        text_page(
            pdf, "Gradient-Collection Dataset", body=(
                "EXECUTIVE SUMMARY\n\n"
                "Goal. Communication-efficient data-parallel training selects which gradient\n"
                "coordinates to send during all-reduce. To study a LEARNED selection rule, we\n"
                "first collect a dataset describing each weight's gradient behaviour during real\n"
                "training. This report summarises that collected RAW data. (Labels and the\n"
                "learned model are a separate, later step and are NOT included here.)\n\n"
                "What was collected. Three 'donor' training runs, each logging cheap per-coordinate\n"
                "gradient statistics for a fixed sample of weights, every few steps, for each of\n"
                "4 simulated (non-IID) data-parallel workers:\n"
                "   * ResNet-18 / CIFAR-10        (160,000,000 rows)\n"
                "   * ResNet-18 / CIFAR-100       (160,000,000 rows)\n"
                "   * SmallCNN  / CIFAR-10        (160,000,000 rows)\n"
                "   ~480M rows total, stored as Parquet in a cloud bucket, each self-describing\n"
                "   via a manifest. The 3 runs span two models and two datasets, enabling later\n"
                "   model-transfer and dataset-transfer studies.\n\n"
                "Real vs simulated. The training is real (real model, data, Adam, gradients). The\n"
                "data-parallelism is simulated on one GPU: N workers = the batch split N ways,\n"
                "'all-reduce' = an in-memory mean; non-IID = each worker gets a class-skewed slice.\n\n"
                "What each row is. One tracked weight, at one training step, as seen by one worker:\n"
                "its local gradient and Adam statistics (the cheap features a worker could use\n"
                "to decide what to send), plus 'teacher' signals (aggregate gradient, cross-worker\n"
                "disagreement) used only later to build labels.\n\n"
                "The visualisations that follow characterise this collected data."
            ),
            subtitle="Executive summary - collected raw data, no labels (2026-06-17)")

        text_page(
            pdf, "What is in the data", subtitle="19 columns per row; grouped by role", body=(
                "IDENTITY (which weight / when / which worker)\n"
                "   step, coord_id, worker_id, layer_id, depth_frac\n\n"
                "DEPLOY FEATURES  (worker-LOCAL, available BEFORE all-reduce - the only signals a\n"
                "real worker could use to decide what to send):\n"
                "   g_local   local gradient (signed)\n"
                "   abs_g     its magnitude\n"
                "   m, v, sqrt_v   the worker's local Adam moments\n"
                "   snr = |m|/sqrt(v)   signal-to-noise ratio (direction consistency)\n"
                "   ewma_snr  smoothed SNR over steps\n"
                "   mag_rank  within-layer percentile rank of |g_local|\n\n"
                "LABEL / TEACHER SIGNALS  (used only OFFLINE to build labels later - never inputs\n"
                "to the deployed selector):\n"
                "   g_agg     the aggregated (all-reduced) gradient = true update direction\n"
                "   w_var, w_signagree   cross-worker disagreement / sign-agreement\n"
                "   g_bar, fisher_jj, snr_persample   per-sample Fisher SNR (left OFF in these\n"
                "       runs - those columns are empty)\n\n"
                "COLLECTION SETTINGS  (per run): 4 non-IID workers (Dirichlet alpha=0.3), batch 128,\n"
                "Adam lr 1e-3, 20,000 steps, logging a sample of 8,000 weights every 4 steps.\n"
                "   rows = (20000/4 logged steps) x 8000 weights x 4 workers = 160,000,000.\n\n"
                "Note on the figures: they are computed from a representative SAMPLE of shards\n"
                "(early / middle / late in training) from each run, not all 480M rows."
            ))

        r0 = "gen_resnet18_cifar10"; s0 = samples[r0]
        def f_dist(fig):
            ax = fig.subplots(2, 2)
            a = s0["abs_g"].to_numpy(); a = a[a > 0]
            ax[0, 0].hist(np.log10(a), bins=60, color="tab:blue"); ax[0, 0].set_title("log10 |gradient|"); ax[0, 0].set_ylabel("count")
            ax[0, 1].hist(np.clip(s0["snr"], 0, np.quantile(s0["snr"], 0.99)), bins=60, color="tab:purple"); ax[0, 1].set_title("SNR = |m|/sqrt(v)")
            sv = s0["sqrt_v"].to_numpy(); sv = sv[sv > 0]
            ax[1, 0].hist(np.log10(sv), bins=60, color="tab:red"); ax[1, 0].set_title("log10 sqrt(v)  (gradient volatility)"); ax[1, 0].set_ylabel("count")
            ax[1, 1].hist(s0["mag_rank"], bins=40, color="tab:green"); ax[1, 1].set_title("within-layer magnitude rank [0,1]")
            fig.subplots_adjust(top=0.88, bottom=0.2, hspace=0.35, wspace=0.25)
        fig_page(pdf, f_dist, "1. Distributions of the collected gradient features (ResNet-18/CIFAR-10)",
                 "What it shows: the spread of each per-coordinate feature we log. Gradient magnitudes |g| span "
                 "several orders of magnitude (note the log axis) - most weights have tiny gradients, a few are large. "
                 "SNR and the within-layer rank are bounded summaries. Together these are the cheap, locally-computable "
                 "signals a worker could use to decide what to send. Takeaway: the data captures a wide dynamic range "
                 "of gradient behaviour, which is exactly the structure a selection rule must exploit.")

        def f_trend(fig):
            ax = fig.subplots(1, 2)
            for run, label in RUNS.items():
                t = agg[run]["trend"]
                ax[0].plot(t.index, t["abs_g"], marker="o", ms=3, label=label, color=COLORS[run])
                ax[1].plot(t.index, t["snr"], marker="o", ms=3, label=label, color=COLORS[run])
            ax[0].set_title("mean |gradient| vs step"); ax[0].set_xlabel("training step"); ax[0].set_yscale("log")
            ax[1].set_title("mean SNR vs step"); ax[1].set_xlabel("training step")
            ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
            fig.subplots_adjust(top=0.86, bottom=0.22, wspace=0.25)
        fig_page(pdf, f_trend, "2. How gradient signal evolves over training",
                 "What it shows: average gradient magnitude and SNR across the sampled early / mid / late training "
                 "windows, for all three runs. Gradient magnitude shrinks as training converges; SNR shifts as the "
                 "optimiser settles. Takeaway: 'which coordinates matter' is not static - it changes over training, "
                 "which is why we collect across the whole trajectory rather than a single snapshot.")

        def f_wsign(fig):
            ax = fig.subplots(1, 3)
            for i, (run, label) in enumerate(RUNS.items()):
                w = agg[run]["wsign"]
                ax[i].bar([str(x) for x in w.index], w.values, color=COLORS[run])
                ax[i].set_title(label, fontsize=9); ax[i].set_xlabel("w_signagree"); ax[i].set_ylim(0, 1)
            ax[0].set_ylabel("fraction of rows")
            fig.subplots_adjust(top=0.84, bottom=0.22, wspace=0.3)
        fig_page(pdf, f_wsign, "3. Cross-worker sign-agreement (the non-IID signal)",
                 "What it shows: how often the 4 workers agree on a weight's gradient SIGN. 1.0 = all agree; "
                 "0.0 = evenly split. Most mass sits below 1.0, confirming the non-IID split creates real "
                 "heterogeneity - workers frequently disagree. Takeaway: this 'per-worker noise' is information a "
                 "naive magnitude rule ignores; the dataset captures it as a candidate signal for smarter selection.")

        def f_magsnr(fig):
            ax = fig.subplots(1, 1)
            a = s0["abs_g"].to_numpy(); mask = a > 0
            x = np.log10(a[mask]); y = np.clip(s0["snr"].to_numpy()[mask], 0, np.quantile(s0["snr"], 0.99))
            hb = ax.hexbin(x, y, gridsize=45, bins="log", cmap="viridis")
            ax.set_xlabel("log10 |gradient|"); ax.set_ylabel("SNR = |m|/sqrt(v)")
            fig.colorbar(hb, ax=ax, label="log10 count")
            fig.subplots_adjust(top=0.88, bottom=0.22, left=0.12, right=0.95)
        fig_page(pdf, f_magsnr, "4. Magnitude vs SNR: are the biggest gradients the most reliable?",
                 "(ResNet-18/CIFAR-10.) What it shows: the joint distribution of gradient magnitude (x) and SNR (y). If magnitude and SNR were "
                 "the same thing this would be a tight diagonal - it is not. Many large-magnitude coordinates have "
                 "modest SNR, and vice versa. Takeaway: this is the core motivation of the project - 'send the biggest "
                 "gradients' (magnitude) is NOT the same as 'send the most reliable gradients' (SNR), so there may be "
                 "room for a smarter, signal-aware selection rule.")

        def f_depth(fig):
            ax = fig.subplots(1, 2)
            for run, label in RUNS.items():
                d = agg[run]["depth"]
                ax[0].plot(d.index, d["abs_g"], marker="o", ms=3, label=label, color=COLORS[run])
                ax[1].plot(d.index, d["snr"], marker="o", ms=3, label=label, color=COLORS[run])
            ax[0].set_title("mean |gradient| by layer depth"); ax[0].set_xlabel("depth (0=first, 1=last)"); ax[0].set_yscale("log")
            ax[1].set_title("mean SNR by layer depth"); ax[1].set_xlabel("depth (0=first, 1=last)")
            ax[0].legend(fontsize=7)
            fig.subplots_adjust(top=0.86, bottom=0.22, wspace=0.25)
        fig_page(pdf, f_depth, "5. Gradient statistics vary across network depth",
                 "What it shows: average gradient magnitude and SNR as a function of how deep a weight's layer is. "
                 "Different layers have systematically different gradient scales. Takeaway: a good selection rule may "
                 "need to be layer-aware (a fixed global threshold treats shallow and deep layers unfairly); the "
                 "dataset records layer identity and depth so this can be modelled.")

        def f_cmp(fig):
            ax = fig.subplots(1, 3)
            ax[0].bar(range(3), [agg[r]["mean_snr"] for r in RUNS], color=[COLORS[r] for r in RUNS]); ax[0].set_title("mean SNR")
            ax[1].bar(range(3), [agg[r]["mean_wsign"] for r in RUNS], color=[COLORS[r] for r in RUNS]); ax[1].set_title("mean worker agreement")
            ax[2].bar(range(3), [np.log10(agg[r]["mean_absg"]) for r in RUNS], color=[COLORS[r] for r in RUNS]); ax[2].set_title("log10 mean |gradient|")
            for a in ax:
                a.set_xticks(range(3)); a.set_xticklabels(["R18/C10", "R18/C100", "CNN/C10"], fontsize=7, rotation=15)
            fig.subplots_adjust(top=0.84, bottom=0.22, wspace=0.35)
        fig_page(pdf, f_cmp, "6. The three runs differ - enabling transfer studies",
                 "What it shows: summary statistics across the three donor runs. They differ in gradient scale, SNR and "
                 "worker agreement because they are different models/datasets. Takeaway: collecting ResNet-18/CIFAR-10, "
                 "ResNet-18/CIFAR-100 and SmallCNN/CIFAR-10 lets us later test whether a selection rule learned on one "
                 "(model, dataset) transfers to another - dataset transfer (CIFAR-10 vs CIFAR-100) and model transfer "
                 "(ResNet-18 vs SmallCNN).")

        text_page(
            pdf, "Status & next steps", subtitle="Collected-data phase complete", body=(
                "DONE\n"
                "   * ~480M rows of raw gradient-characteristic data collected on a cloud GPU and\n"
                "     stored durably (3 runs: ResNet-18/CIFAR-10, ResNet-18/CIFAR-100, SmallCNN/CIFAR-10).\n"
                "   * Each row is the worker-local view of one weight at one step, plus teacher signals.\n"
                "   * The data spans the full training trajectory and a non-IID worker setup.\n\n"
                "NOT YET DONE (deliberately separate)\n"
                "   * Labels: 'was this coordinate worth sending?' - computed offline from the logged\n"
                "     future gradient behaviour (its own configuration; under discussion).\n"
                "   * The learned selection model and the accuracy-vs-communication comparison against\n"
                "     the magnitude Top-K baseline.\n\n"
                "WHY THIS DATA IS USEFUL\n"
                "   The figures show the dataset captures (a) a wide range of gradient magnitudes,\n"
                "   (b) the fact that magnitude != reliability (SNR), (c) genuine cross-worker\n"
                "   disagreement from non-IID data, and (d) layer-dependent structure - all signals a\n"
                "   learned, communication-efficient selection rule could exploit, and which a plain\n"
                "   magnitude rule ignores."
            ))

    print("wrote", OUT)


if __name__ == "__main__":
    main()
