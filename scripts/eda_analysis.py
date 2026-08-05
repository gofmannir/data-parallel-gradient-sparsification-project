"""EDA on the collected gradient data (3 runs) for the instructor review.

Covers: PCA + t-SNE (2D & 3D) under THREE "data point" framings, k-means clusters
(named), and temporal variance (start-vs-end + per-parameter activity).
Outputs: reports/eda_report.pdf  and  reports/eda/*.png

    python scripts/eda_analysis.py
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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG = 0
np.random.seed(RNG)

RUNS = {"gen_resnet18_cifar10": "R18/C10", "gen_resnet18_cifar100": "R18/C100", "gen_smallcnn_cifar10": "CNN/C10"}
PHASES = {"00000": "early", "00078": "mid", "00156": "late"}
PHASE_COLOR = {"early": "tab:green", "mid": "tab:orange", "late": "tab:red"}
RUN_COLOR = {"R18/C10": "tab:blue", "R18/C100": "tab:orange", "CNN/C10": "tab:green"}
COLS = ["step", "coord_id", "worker_id", "layer_id", "depth_frac", "abs_g", "m", "v",
        "sqrt_v", "snr", "ewma_snr", "mag_rank", "g_agg", "w_var", "w_signagree"]
OUTDIR = "reports/eda"


def log10s(x):
    return np.log10(np.abs(np.asarray(x, float)) + 1e-12)


def load():
    rows = []
    for run, rlab in RUNS.items():
        for shard, phase in PHASES.items():
            fs = glob.glob(f"data/samples/{run}/shard_{shard}.parquet")
            if not fs:
                continue
            d = pd.read_parquet(fs[0], columns=COLS)
            d["run"] = rlab
            d["phase"] = phase
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def save(pdf, fig, name):
    fig.savefig(os.path.join(OUTDIR, name + ".png"), dpi=130, bbox_inches="tight")
    pdf.savefig(fig)
    plt.close(fig)


def text_page(pdf, title, body, subtitle=None):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.93, title, fontsize=19, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.08, 0.885, subtitle, fontsize=11, color="gray", va="top")
    fig.text(0.08, 0.83, body, fontsize=9.5, va="top", family="monospace")
    plt.axis("off")
    save(pdf, fig, title.split(".")[0].strip().replace(" ", "_").lower()[:30])


def kmeans_table(ax, X_std, scaler, feat_names, k):
    km = KMeans(k, n_init=10, random_state=RNG).fit(X_std)
    cents = scaler.inverse_transform(km.cluster_centers_)
    rows = []
    for c in range(k):
        frac = (km.labels_ == c).mean()
        rows.append([f"C{c}", f"{frac:.0%}"] + [f"{cents[c, j]:.2f}" for j in range(len(feat_names))])
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=["clu", "size"] + feat_names, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(6); tbl.scale(1, 1.4)
    return km.labels_


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    print("loading...")
    df = load()
    print("rows:", len(df), "| runs:", df.run.unique().tolist())

    with PdfPages("reports/eda_report.pdf") as pdf:
        text_page(pdf, "Gradient data: exploratory analysis",
                  subtitle="PCA / t-SNE / clustering / temporal variance - 3 runs, no labels", body=(
            "PURPOSE\n"
            "Evaluate whether the collected gradient data has EXPLOITABLE STRUCTURE before\n"
            "building a meta-model: natural groupings (t-SNE/k-means), low intrinsic dimension\n"
            "(PCA), and meaningful change over time (variance). Done on a sample spanning\n"
            "early / mid / late training for all three runs (R18/C10, R18/C100, CNN/C10).\n\n"
            "THREE 'DATA POINT' FRAMINGS (we try all, as requested):\n"
            "  A. per ROW      - one weight at one step (feature space)   -> 'gradient states'\n"
            "  B. per WEIGHT   - one coordinate, summarised over time      -> 'types of weights'\n"
            "  C. per STEP     - one step, summarised over coordinates     -> 'training phases'\n\n"
            "'Loss landscape / see the field' = the 2D/3D embeddings of the collected data below\n"
            "(PCA & t-SNE scatters), per the clarified scope (not the training loss surface).\n\n"
            f"Sample size analysed: {len(df):,} rows."))

        # ---------- FRAMING A: per row ----------
        fa_cols = ["log|g|", "logVv", "log|m|", "snr", "ewma", "rank", "depth", "wsign"]
        A = pd.DataFrame({
            "log|g|": log10s(df.abs_g), "logVv": log10s(df.sqrt_v), "log|m|": log10s(df.m),
            "snr": df.snr, "ewma": df.ewma_snr, "rank": df.mag_rank,
            "depth": df.depth_frac, "wsign": df.w_signagree})
        idx = np.random.choice(len(A), size=min(30000, len(A)), replace=False)
        Xa = A.iloc[idx].to_numpy(float)
        sa = StandardScaler().fit(Xa); Xas = sa.transform(Xa)
        phase_a = df.phase.to_numpy()[idx]
        pca_a = PCA(n_components=3).fit(Xas); Ya = pca_a.transform(Xas)

        fig = plt.figure(figsize=(11, 8.5)); fig.suptitle("Framing A (per row): PCA", fontsize=14, fontweight="bold")
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(np.arange(1, 4), np.cumsum(pca_a.explained_variance_ratio_), "o-")
        ax1.set_title("cumulative explained variance"); ax1.set_xlabel("# components"); ax1.set_ylim(0, 1); ax1.grid(alpha=0.3)
        ax2 = fig.add_subplot(2, 2, 2)
        for ph in ["early", "mid", "late"]:
            m = phase_a == ph; ax2.scatter(Ya[m, 0], Ya[m, 1], s=3, alpha=0.3, color=PHASE_COLOR[ph], label=ph)
        ax2.set_title("PC1-PC2 (colour = phase)"); ax2.set_xlabel("PC1"); ax2.set_ylabel("PC2"); ax2.legend(markerscale=3, fontsize=8)
        ax3 = fig.add_subplot(2, 2, 3)
        load_m = pca_a.components_[:2].T
        ax3.barh(np.arange(len(fa_cols)) - 0.2, load_m[:, 0], height=0.4, label="PC1")
        ax3.barh(np.arange(len(fa_cols)) + 0.2, load_m[:, 1], height=0.4, label="PC2")
        ax3.set_yticks(range(len(fa_cols))); ax3.set_yticklabels(fa_cols, fontsize=8); ax3.set_title("feature loadings"); ax3.legend(fontsize=8); ax3.axvline(0, color="k", lw=0.5)
        ax4 = fig.add_subplot(2, 2, 4, projection="3d")
        for ph in ["early", "mid", "late"]:
            m = phase_a == ph; ax4.scatter(Ya[m, 0], Ya[m, 1], Ya[m, 2], s=2, alpha=0.3, color=PHASE_COLOR[ph])
        ax4.set_title("PCA 3D (colour = phase)"); ax4.set_xlabel("PC1"); ax4.set_ylabel("PC2"); ax4.set_zlabel("PC3")
        fig.tight_layout(rect=[0, 0, 1, 0.96]); save(pdf, fig, "A_pca")

        sub = np.random.choice(len(Xas), size=min(8000, len(Xas)), replace=False)
        ya_tsne = TSNE(n_components=2, perplexity=40, init="pca", random_state=RNG).fit_transform(Xas[sub])
        km_a = KMeans(4, n_init=10, random_state=RNG).fit(Xas[sub])
        fig = plt.figure(figsize=(11, 8.5)); fig.suptitle("Framing A (per row): t-SNE + k-means", fontsize=14, fontweight="bold")
        axa = fig.add_subplot(2, 2, 1)
        for ph in ["early", "mid", "late"]:
            m = phase_a[sub] == ph; axa.scatter(ya_tsne[m, 0], ya_tsne[m, 1], s=4, alpha=0.4, color=PHASE_COLOR[ph], label=ph)
        axa.set_title("t-SNE (colour = phase)"); axa.legend(markerscale=3, fontsize=8); axa.set_xticks([]); axa.set_yticks([])
        axb = fig.add_subplot(2, 2, 2)
        axb.scatter(ya_tsne[:, 0], ya_tsne[:, 1], s=4, alpha=0.5, c=km_a.labels_, cmap="tab10")
        axb.set_title("t-SNE (colour = k-means cluster, k=4)"); axb.set_xticks([]); axb.set_yticks([])
        axt = fig.add_subplot(2, 1, 2)
        kmeans_table(axt, Xas[sub], sa, fa_cols, 4)
        axt.set_title("cluster centroids (original feature units) - name the >=3 groups from these", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.96]); save(pdf, fig, "A_tsne")

        # ---------- FRAMING B: per weight ----------
        print("framing B...")
        g = df.groupby(["run", "coord_id"])
        B = pd.DataFrame({
            "log|g|": log10s(g.abs_g.mean()),
            "logact": log10s(g.g_agg.std()),
            "snr": g.snr.mean(),
            "snrstd": g.snr.std(),
            "logv": log10s(g.v.mean()),
            "wsign": g.w_signagree.mean(),
            "depth": g.depth_frac.first(),
            "rank": g.mag_rank.mean()}).dropna()
        runs_b = B.index.get_level_values("run").to_numpy()
        fb_cols = list(B.columns)
        Xb = B.to_numpy(float); sb = StandardScaler().fit(Xb); Xbs = sb.transform(Xb)
        pca_b = PCA(n_components=3).fit(Xbs); Yb = pca_b.transform(Xbs)
        subb = np.random.choice(len(Xbs), size=min(9000, len(Xbs)), replace=False)
        yb_tsne = TSNE(n_components=2, perplexity=40, init="pca", random_state=RNG).fit_transform(Xbs[subb])
        km_b = KMeans(4, n_init=10, random_state=RNG).fit(Xbs[subb])

        fig = plt.figure(figsize=(11, 8.5)); fig.suptitle("Framing B (per weight): types of weights", fontsize=14, fontweight="bold")
        ax1 = fig.add_subplot(2, 2, 1)
        for rl in RUN_COLOR:
            m = runs_b == rl; ax1.scatter(Yb[m, 0], Yb[m, 1], s=4, alpha=0.4, color=RUN_COLOR[rl], label=rl)
        ax1.set_title("PCA PC1-PC2 (colour = run)"); ax1.set_xlabel("PC1"); ax1.set_ylabel("PC2"); ax1.legend(markerscale=2, fontsize=8)
        ax2 = fig.add_subplot(2, 2, 2)
        s2 = ax2.scatter(Yb[:, 0], Yb[:, 1], s=4, alpha=0.4, c=B["depth"], cmap="viridis")
        ax2.set_title("PCA (colour = layer depth)"); ax2.set_xlabel("PC1"); fig.colorbar(s2, ax=ax2, label="depth")
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.scatter(yb_tsne[:, 0], yb_tsne[:, 1], s=5, alpha=0.5, c=km_b.labels_, cmap="tab10")
        ax3.set_title("t-SNE (colour = k-means cluster, k=4)"); ax3.set_xticks([]); ax3.set_yticks([])
        ax4 = fig.add_subplot(2, 2, 4)
        kmeans_table(ax4, Xbs[subb], sb, fb_cols, 4)
        ax4.set_title("cluster centroids -> name the weight-types", fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.96]); save(pdf, fig, "B_types")

        # ---------- FRAMING C: per step ----------
        print("framing C...")
        w0 = df[df.worker_id == 0]
        gc = w0.groupby(["run", "phase", "step"])
        C = pd.DataFrame({
            "lgmean": log10s(gc.abs_g.mean()),
            "lgstd": log10s(gc.abs_g.std()),
            "snrmean": gc.snr.mean(),
            "snrstd": gc.snr.std(),
            "unanim": gc.w_signagree.apply(lambda x: (x > 0.99).mean()),
            "lvmean": log10s(gc.v.mean())}).dropna()
        runs_c = C.index.get_level_values("run").to_numpy()
        phase_c = C.index.get_level_values("phase").to_numpy()
        Xc = StandardScaler().fit_transform(C.to_numpy(float))
        Yc = PCA(n_components=2).fit_transform(Xc)
        perp_c = max(5, min(30, len(Xc) // 4))
        yc_tsne = TSNE(n_components=2, perplexity=perp_c, init="pca", random_state=RNG).fit_transform(Xc)
        marker = {"R18/C10": "o", "R18/C100": "s", "CNN/C10": "^"}
        fig = plt.figure(figsize=(11, 5.5)); fig.suptitle("Framing C (per step): training trajectory in gradient space", fontsize=13, fontweight="bold")
        for j, (Y, t) in enumerate([(Yc, "PCA"), (yc_tsne, "t-SNE")]):
            ax = fig.add_subplot(1, 2, j + 1)
            for rl in RUN_COLOR:
                for ph in ["early", "mid", "late"]:
                    m = (runs_c == rl) & (phase_c == ph)
                    ax.scatter(Y[m, 0], Y[m, 1], s=30, color=PHASE_COLOR[ph], marker=marker[rl], edgecolor="k", linewidth=0.3, alpha=0.85)
            ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
        fig.text(0.5, 0.02, "colour = phase (green early / orange mid / red late);  marker = run (o R18C10, s R18C100, ^ CNNC10)", ha="center", fontsize=8)
        fig.tight_layout(rect=[0, 0.04, 1, 0.95]); save(pdf, fig, "C_steps")

        # ---------- TEMPORAL: start vs end ----------
        fig = plt.figure(figsize=(11, 5.5)); fig.suptitle("Temporal: start vs end of training", fontsize=13, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1)
        data, labs, cols = [], [], []
        for rl in RUN_COLOR:
            for ph in ["early", "late"]:
                sl = df[(df.run == rl) & (df.phase == ph)]
                v = log10s(sl.abs_g.sample(min(5000, len(sl)), random_state=RNG))
                data.append(v); labs.append(f"{rl}\n{ph}"); cols.append(PHASE_COLOR[ph])
        bp = ax1.boxplot(data, tick_labels=labs, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        ax1.set_title("log|gradient| distribution"); ax1.tick_params(axis="x", labelsize=6)
        ax2 = fig.add_subplot(1, 2, 2)
        xr = np.arange(len(RUN_COLOR)); w = 0.35
        var_e = [df[(df.run == rl) & (df.phase == "early")].g_agg.var() for rl in RUN_COLOR]
        var_l = [df[(df.run == rl) & (df.phase == "late")].g_agg.var() for rl in RUN_COLOR]
        ax2.bar(xr - w / 2, var_e, w, label="early", color="tab:green")
        ax2.bar(xr + w / 2, var_l, w, label="late", color="tab:red")
        ax2.set_yscale("log"); ax2.set_xticks(xr); ax2.set_xticklabels(list(RUN_COLOR), fontsize=8)
        ax2.set_title("variance of aggregate gradient"); ax2.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.93]); save(pdf, fig, "temporal_startend")

        # ---------- TEMPORAL: per-parameter activity ----------
        act = B["logact"]
        fig = plt.figure(figsize=(11, 5.5)); fig.suptitle("Temporal: which parameters change more (per-weight activity)", fontsize=13, fontweight="bold")
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.hist(act, bins=60, color="tab:purple"); ax1.set_title("distribution of per-weight activity\n(log std of its gradient over time)")
        ax1.set_xlabel("log10 temporal std of g_agg"); ax1.set_ylabel("# weights")
        ax2 = fig.add_subplot(1, 2, 2)
        s = ax2.scatter(B["depth"], act, s=4, alpha=0.3, c=B["snr"], cmap="plasma")
        ax2.set_title("activity vs layer depth"); ax2.set_xlabel("depth (0=first..1=last)"); ax2.set_ylabel("log activity")
        fig.colorbar(s, ax=ax2, label="mean snr")
        fig.tight_layout(rect=[0, 0, 1, 0.93]); save(pdf, fig, "temporal_activity")

        ev = np.cumsum(pca_a.explained_variance_ratio_)
        text_page(pdf, "Summary", subtitle="What the structure says", body=(
            "READING GUIDE (how to interpret these plots)\n\n"
            "PCA explained variance (Framing A): top-3 components capture\n"
            f"  {ev[0]:.0%} / {ev[1]:.0%} / {ev[2]:.0%} (cumulative) of the variance ->\n"
            "  higher = the data is more low-dimensional / structured / compressible.\n\n"
            "t-SNE + k-means: if >=3 distinct blobs appear and the centroid table shows\n"
            "  clearly different feature profiles, the weights fall into interpretable TYPES\n"
            "  (e.g. high-SNR signal / large-magnitude-noisy / dormant). Read the centroid\n"
            "  tables to NAME the clusters.\n\n"
            "Framing C (per step): if points separate by phase (green->orange->red) the\n"
            "  gradient distribution changes systematically over training; by run = the three\n"
            "  models/datasets occupy different regions.\n\n"
            "Temporal: |gradient| typically shrinks early->late (box plot + variance bars).\n"
            "  The activity histogram shows HETEROGENEITY across weights - a long tail = a few\n"
            "  weights change far more than the rest, the structure that justifies SELECTIVE\n"
            "  communication.\n\n"
            "All figures are also saved individually as PNGs in reports/eda/."))

    print("wrote reports/eda_report.pdf")


if __name__ == "__main__":
    main()
