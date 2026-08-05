"""Feature <-> loss correlation analysis.

Joins the collected per-coordinate gradient features to the model's per-step loss
curve (losses.parquet) and asks: which gradient features predict the loss going
down? Outputs reports/feature_loss_report.pdf + reports/floss/*.png

    python scripts/feature_loss_analysis.py
"""
import glob
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore")
RUNS = {"gen_resnet18_cifar10": "R18/C10", "gen_resnet18_cifar100": "R18/C100", "gen_smallcnn_cifar10": "CNN/C10"}
RUN_COLOR = {"R18/C10": "tab:blue", "R18/C100": "tab:orange", "CNN/C10": "tab:green"}
SRC = "data/loss_samples"
OUTDIR = "reports/floss"
W = 300  # future loss-decrease window (steps)
FCOLS = ["step", "worker_id", "depth_frac", "abs_g", "m", "sqrt_v", "snr", "ewma_snr", "mag_rank", "g_agg", "w_var", "w_signagree"]


def log10s(x):
    return np.log10(np.abs(np.asarray(x, float)) + 1e-12)


def loss_table(run):
    L = pd.read_parquet(f"{SRC}/{run}/losses.parquet", columns=["step", "train_loss", "test_acc"]).sort_values("step")
    L["loss_s"] = L["train_loss"].rolling(100, center=True, min_periods=1).mean()
    L["dloss"] = L["loss_s"] - L["loss_s"].shift(-W)   # future decrease over next W steps (>0 = progress)
    return L


def save(pdf, fig, name):
    fig.savefig(os.path.join(OUTDIR, name + ".png"), dpi=130, bbox_inches="tight")
    pdf.savefig(fig); plt.close(fig)


def text_page(pdf, title, body, subtitle=None):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.93, title, fontsize=19, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.08, 0.885, subtitle, fontsize=11, color="gray", va="top")
    fig.text(0.08, 0.83, body, fontsize=9.5, va="top", family="monospace")
    plt.axis("off")
    save(pdf, fig, title.split(".")[0].strip().replace(" ", "_").lower()[:28])


STEP_FEATS = ["log_mean|g|", "log_grad_var", "mean_snr", "mean_ewma", "frac_unanim", "log_mean_wvar"]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    losses, step_rows, coord_pool = {}, [], []
    for run, rl in RUNS.items():
        L = loss_table(run)
        losses[rl] = L
        files = sorted(glob.glob(f"{SRC}/{run}/shard_*.parquet"))
        df = pd.concat([pd.read_parquet(f, columns=FCOLS) for f in files], ignore_index=True)
        df["step"] = df["step"].astype(int)
        g = df.groupby("step")
        agg = pd.DataFrame({
            "log_mean|g|": log10s(g.abs_g.mean()),
            "mean_snr": g.snr.mean(),
            "mean_ewma": g.ewma_snr.mean(),
            "frac_unanim": g.w_signagree.apply(lambda x: (x > 0.99).mean()),
            "log_mean_wvar": log10s(g.w_var.mean())})
        gv = df[df.worker_id == 0].groupby("step").g_agg.var()
        agg["log_grad_var"] = log10s(gv)
        agg = agg.reset_index().merge(L[["step", "loss_s", "dloss"]], on="step", how="left").dropna()
        agg["run"] = rl
        step_rows.append(agg)
        s = df.sample(min(60000, len(df)), random_state=0).merge(L[["step", "dloss", "loss_s"]], on="step", how="left").dropna(subset=["dloss"])
        s["run"] = rl
        coord_pool.append(s)
        del df
    S = pd.concat(step_rows, ignore_index=True)
    CP = pd.concat(coord_pool, ignore_index=True)

    with PdfPages("reports/feature_loss_report.pdf") as pdf:
        text_page(pdf, "Feature <-> loss correlation",
                  subtitle="do gradient features predict the loss going down? (3 runs, 30k-step curves)", body=(
            "SETUP\n"
            "We logged the model's loss every step alongside the gradient features. This report\n"
            "joins them and measures whether the collected features predict the LOSS DECREASE.\n\n"
            "Future loss-decrease (the target):\n"
            f"   dloss(t) = smoothed_train_loss(t) - smoothed_train_loss(t+{W} steps)\n"
            "   > 0 means the loss drops over the next window (the model is making progress).\n\n"
            "Two levels:\n"
            "  STEP-LEVEL  - aggregate features across coordinates per step, correlate the\n"
            "                per-step aggregate with dloss and with the loss value.\n"
            "  PER-COORD   - each coordinate's features vs its step's dloss (note: dloss is\n"
            "                shared within a step, so this mostly reflects the step-level signal).\n\n"
            "Caveat: correlation over training is dominated by the early-vs-late regime (early =\n"
            "big gradients + fast loss drop; late = small gradients + flat). So these correlations\n"
            "describe 'which gradient signatures coincide with the high-progress phase'."))

        fig = plt.figure(figsize=(11, 4.6)); fig.suptitle("The collected loss curves (per-step, 30k steps)", fontsize=13, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1); ax2 = fig.add_subplot(1, 2, 2)
        for rl in RUN_COLOR:
            L = losses[rl]
            ax1.plot(L.step, L.loss_s, color=RUN_COLOR[rl], label=rl)
            ta = L.dropna(subset=["test_acc"])
            ax2.plot(ta.step, ta.test_acc, color=RUN_COLOR[rl], marker="o", ms=2, label=rl)
        ax1.set_title("train loss (smoothed)"); ax1.set_xlabel("step"); ax1.set_yscale("log"); ax1.legend(fontsize=8)
        ax2.set_title("test accuracy"); ax2.set_xlabel("step"); ax2.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.93]); save(pdf, fig, "loss_curves")

        def corr_by_run(target):
            out = {}
            for rl in RUN_COLOR:
                sub = S[S.run == rl]
                out[rl] = [np.corrcoef(sub[f], sub[target])[0, 1] if sub[f].std() > 0 else 0.0 for f in STEP_FEATS]
            return out
        cd = corr_by_run("dloss"); cl = corr_by_run("loss_s")
        fig = plt.figure(figsize=(11, 8.5)); fig.suptitle("STEP-LEVEL: corr(feature, loss)  (per run)", fontsize=13, fontweight="bold")
        for k, (cc, ttl) in enumerate([(cd, "corr with FUTURE loss-decrease (dloss)"), (cl, "corr with loss VALUE")]):
            ax = fig.add_subplot(2, 1, k + 1)
            x = np.arange(len(STEP_FEATS)); wd = 0.26
            for i, rl in enumerate(RUN_COLOR):
                ax.bar(x + (i - 1) * wd, cc[rl], wd, color=RUN_COLOR[rl], label=rl)
            ax.set_xticks(x); ax.set_xticklabels(STEP_FEATS, fontsize=8, rotation=12); ax.axhline(0, color="k", lw=0.5)
            ax.set_ylim(-1, 1); ax.set_title(ttl); ax.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); save(pdf, fig, "step_corr_bars")

        fig = plt.figure(figsize=(13, 4.4)); fig.suptitle("STEP-LEVEL scatters: feature vs future loss-decrease", fontsize=13, fontweight="bold")
        for j, f in enumerate(["log_mean|g|", "log_grad_var", "mean_snr"]):
            ax = fig.add_subplot(1, 3, j + 1)
            for rl in RUN_COLOR:
                sub = S[S.run == rl]; ax.scatter(sub[f], sub.dloss, s=10, alpha=0.6, color=RUN_COLOR[rl], label=rl)
            ax.set_xlabel(f); ax.set_ylabel("dloss (next %d steps)" % W); ax.axhline(0, color="k", lw=0.5)
            if j == 0:
                ax.legend(fontsize=7)
        fig.tight_layout(rect=[0, 0, 1, 0.92]); save(pdf, fig, "step_scatter_dloss")

        fig = plt.figure(figsize=(11, 4.4)); fig.suptitle("How features relate to the loss value over training", fontsize=13, fontweight="bold")
        for j, f in enumerate(["mean_snr", "log_grad_var"]):
            ax = fig.add_subplot(1, 2, j + 1)
            for rl in RUN_COLOR:
                sub = S[S.run == rl]; ax.scatter(sub.loss_s, sub[f], s=12, alpha=0.6, color=RUN_COLOR[rl], label=rl)
            ax.set_xlabel("train loss (smoothed)"); ax.set_ylabel(f); ax.set_xscale("log")
            if j == 0:
                ax.legend(fontsize=7)
        fig.tight_layout(rect=[0, 0, 1, 0.92]); save(pdf, fig, "feature_vs_loss")

        pc_feats = {"snr": CP.snr, "log|g|": log10s(CP.abs_g), "log|m|": log10s(CP.m),
                    "log_sqrt_v": log10s(CP.sqrt_v), "mag_rank": CP.mag_rank,
                    "w_signagree": CP.w_signagree, "ewma_snr": CP.ewma_snr}
        cors = {k: np.corrcoef(v, CP.dloss)[0, 1] for k, v in pc_feats.items()}
        fig = plt.figure(figsize=(9, 4.6)); ax = fig.add_subplot(1, 1, 1)
        ax.barh(list(cors), list(cors.values()), color="teal"); ax.axvline(0, color="k", lw=0.5)
        ax.set_title("PER-COORDINATE: corr(feature, future loss-decrease)"); ax.set_xlabel("correlation")
        fig.text(0.08, 0.02, "Note: dloss is shared within a step, so this largely reflects the step-level relationship "
                 "(which gradient signatures coincide with high-progress phases), not a per-coordinate causal value.",
                 fontsize=8, va="bottom")
        fig.tight_layout(rect=[0, 0.07, 1, 1]); save(pdf, fig, "percoord_corr")

        def avg(cc):
            return {f: np.nanmean([cc[rl][i] for rl in RUN_COLOR]) for i, f in enumerate(STEP_FEATS)}
        ad = avg(cd)
        top = sorted(ad.items(), key=lambda kv: -abs(kv[1]))
        lines = "\n".join(f"   {f:>16s} : {v:+.2f}" for f, v in top)
        text_page(pdf, "Summary", subtitle="what predicts the loss dropping", body=(
            "STEP-LEVEL corr(feature, future loss-decrease), averaged over the 3 runs:\n\n"
            f"{lines}\n\n"
            "Reading it:\n"
            " * Large positive corr for gradient magnitude / variance means: when gradients are\n"
            "   big and spread out, the loss is dropping fast - i.e. these track the high-progress\n"
            "   (early) phase, and ->0 as training converges.\n"
            " * SNR / agreement correlations show whether 'how consistent' the gradients are\n"
            "   (not just how big) carries extra signal about progress.\n\n"
            "Caveat (important for interpretation): over a full run, almost everything correlates\n"
            "with the early-vs-late regime. A stronger, regime-controlled test (e.g. within-phase\n"
            "or partial correlation) is the natural next step if a feature looks promising.\n\n"
            "All figures saved as PNGs in reports/floss/."))

    print("wrote reports/feature_loss_report.pdf | step-points:", len(S), "| coord-rows:", len(CP))


if __name__ == "__main__":
    main()
