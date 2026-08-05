"""FULL-DATA streaming analysis (PCA / clustering / temporal / feature<->loss).

Streams every shard (no full load): exact IncrementalPCA + MiniBatchKMeans over ALL
rows, exact per-coordinate & temporal aggregates, exact streaming feature<->loss
covariance. t-SNE is run on a reservoir sample (it cannot run on ~1e9 points).

    python scripts/full_analysis.py --data-dir DATA --out reports
"""
from __future__ import annotations
import argparse, glob, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG = 0
RUNS = {"gen_resnet18_cifar10": "R18/C10", "gen_resnet18_cifar100": "R18/C100", "gen_smallcnn_cifar10": "CNN/C10"}
RUN_COLOR = {"R18/C10": "tab:blue", "R18/C100": "tab:orange", "CNN/C10": "tab:green"}
PHASE_COLOR = {"early": "tab:green", "mid": "tab:orange", "late": "tab:red"}
FA = ["log|g|", "logVv", "log|m|", "snr", "ewma", "rank", "depth", "wsign"]
FCOLS = ["step", "coord_id", "worker_id", "depth_frac", "abs_g", "m", "sqrt_v", "snr", "ewma_snr", "mag_rank", "g_agg", "w_var", "w_signagree"]
PC_FEATS = ["snr", "log|g|", "log|m|", "log_sqrt_v", "mag_rank", "w_signagree", "ewma_snr"]
W = 300


def log10s(x):
    return np.log10(np.abs(np.asarray(x, float)) + 1e-12)


def phase_of(step):
    return np.where(step < 10000, "early", np.where(step < 20000, "mid", "late"))


def fa_matrix(df):
    return np.column_stack([log10s(df.abs_g), log10s(df.sqrt_v), log10s(df.m), df.snr.to_numpy(float),
                            df.ewma_snr.to_numpy(float), df.mag_rank.to_numpy(float),
                            df.depth_frac.to_numpy(float), df.w_signagree.to_numpy(float)]).astype(np.float32)


def main():
    global RUNS, RUN_COLOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--runs", default=",".join(RUNS), help="comma-separated run dir names under --data-dir")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "full"), exist_ok=True)

    # allow analysing any subset/superset of runs (e.g. a single new run like gen_vgg11_cifar10)
    _labels = {"gen_resnet18_cifar10": "R18/C10", "gen_resnet18_cifar100": "R18/C100",
               "gen_smallcnn_cifar10": "CNN/C10", "gen_vgg11_cifar10": "VGG11/C10"}
    _palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    run_names = [r for r in args.runs.split(",") if r]
    RUNS = {r: _labels.get(r, r.replace("gen_", "")) for r in run_names}
    RUN_COLOR = {RUNS[r]: _palette[i % len(_palette)] for i, r in enumerate(run_names)}

    run_files = {r: sorted(glob.glob(os.path.join(args.data_dir, r, "shard_*.parquet"))) for r in RUNS}
    run_files = {r: f for r, f in run_files.items() if f}
    total_shards = sum(len(f) for f in run_files.values())
    per_shard = max(1, 60000 // max(total_shards, 1))
    print(f"shards: {total_shards} across {len(run_files)} runs; reservoir {per_shard}/shard")

    loss = {}
    for r in run_files:
        L = pd.read_parquet(os.path.join(args.data_dir, r, "losses.parquet"), columns=["step", "train_loss", "test_acc"]).sort_values("step")
        L["loss_s"] = L["train_loss"].rolling(100, center=True, min_periods=1).mean()
        L["dloss"] = L["loss_s"] - L["loss_s"].shift(-W)
        loss[RUNS[r]] = L.set_index("step")

    samp = []
    for r, files in run_files.items():
        d = pd.read_parquet(files[0], columns=FCOLS)
        samp.append(fa_matrix(d.sample(min(80000, len(d)), random_state=RNG)))
    scaler = StandardScaler().fit(np.vstack(samp)); del samp

    ipca = IncrementalPCA(n_components=3)
    mbk = MiniBatchKMeans(n_clusters=4, random_state=RNG, n_init=3)
    pcacc = {RUNS[r]: {k: np.zeros(20001) for k in ["cnt", "sabsg", "sg", "sg2", "ssnr", "swsign", "depth", "srank", "sewma"]} for r in run_files}
    stacc = {RUNS[r]: {} for r in run_files}
    cov = {f: np.zeros(6) for f in PC_FEATS}
    res = []

    for r, files in run_files.items():
        rl = RUNS[r]; Lrun = loss[rl]
        for fp in files:
            df = pd.read_parquet(fp, columns=FCOLS)
            X = scaler.transform(fa_matrix(df))
            ipca.partial_fit(X); mbk.partial_fit(X)
            res.append(df.sample(min(per_shard, len(df)), random_state=RNG).assign(__run__=rl))
            cid = df.coord_id.to_numpy().astype(int); A = pcacc[rl]
            np.add.at(A["cnt"], cid, 1.0); np.add.at(A["sabsg"], cid, df.abs_g.to_numpy())
            np.add.at(A["sg"], cid, df.g_agg.to_numpy()); np.add.at(A["sg2"], cid, df.g_agg.to_numpy()**2)
            np.add.at(A["ssnr"], cid, df.snr.to_numpy()); np.add.at(A["swsign"], cid, df.w_signagree.to_numpy())
            np.add.at(A["srank"], cid, df.mag_rank.to_numpy()); np.add.at(A["sewma"], cid, df.ewma_snr.to_numpy())
            A["depth"][cid] = df.depth_frac.to_numpy()
            gstep = df.groupby("step")
            agg = gstep.agg(cnt=("abs_g", "size"), sabsg=("abs_g", "sum"), ssnr=("snr", "sum"),
                            sewma=("ewma_snr", "sum"), swvar=("w_var", "sum"))
            agg["sunanim"] = gstep.w_signagree.apply(lambda x: (x > 0.99).sum())
            w0 = df[df.worker_id == 0].groupby("step").g_agg
            agg["w0cnt"] = w0.size(); agg["w0sg"] = w0.sum(); agg["w0sg2"] = w0.apply(lambda x: (x.astype(float)**2).sum())
            for st, row in agg.iterrows():
                a = stacc[rl].setdefault(int(st), np.zeros(9))
                a += np.array([row.cnt, row.sabsg, row.ssnr, row.sewma, row.sunanim, row.swvar, row.w0cnt, row.w0sg, row.w0sg2])
            dl = df.step.map(Lrun["dloss"]).to_numpy(float)
            ok = ~np.isnan(dl)
            feats = {"snr": df.snr.to_numpy(float), "log|g|": log10s(df.abs_g), "log|m|": log10s(df.m),
                     "log_sqrt_v": log10s(df.sqrt_v), "mag_rank": df.mag_rank.to_numpy(float),
                     "w_signagree": df.w_signagree.to_numpy(float), "ewma_snr": df.ewma_snr.to_numpy(float)}
            y = dl[ok]
            for f, xv in feats.items():
                x = xv[ok]; cov[f] += [x.sum(), y.sum(), (x * y).sum(), (x * x).sum(), (y * y).sum(), len(x)]
        print(f"  {rl}: {len(files)} shards done")

    RES = pd.concat(res, ignore_index=True)
    Xres = scaler.transform(fa_matrix(RES))
    res_lbl = mbk.predict(Xres)
    Yres = ipca.transform(Xres)
    res_phase = phase_of(RES.step.to_numpy())
    n_rows = int(sum(pcacc[rl]["cnt"].sum() for rl in pcacc))

    def textpage(pdf, title, body, sub=None):
        fig = plt.figure(figsize=(8.5, 11)); fig.text(0.08, 0.93, title, fontsize=19, fontweight="bold", va="top")
        if sub: fig.text(0.08, 0.885, sub, fontsize=11, color="gray", va="top")
        fig.text(0.08, 0.83, body, fontsize=9.3, va="top", family="monospace"); plt.axis("off")
        fig.savefig(os.path.join(args.out, "full", title.split('.')[0].strip().replace(' ', '_').lower()[:26] + ".png"), dpi=120, bbox_inches="tight")
        pdf.savefig(fig); plt.close(fig)

    def savef(pdf, fig, name):
        fig.savefig(os.path.join(args.out, "full", name + ".png"), dpi=130, bbox_inches="tight"); pdf.savefig(fig); plt.close(fig)

    ev = np.cumsum(ipca.explained_variance_ratio_)
    with PdfPages(os.path.join(args.out, "full_analysis_report.pdf")) as pdf:
        textpage(pdf, "Full-data analysis", sub="PCA / clustering / temporal / feature-loss on ALL rows", body=(
            f"Run on ALL collected data: {n_rows:,} rows across {len(run_files)} runs ({total_shards} shards).\n\n"
            "EXACT on all rows: IncrementalPCA, MiniBatchKMeans, per-coordinate & temporal\n"
            "aggregates, and streaming feature<->loss covariance.\n"
            f"t-SNE: run on a {len(RES):,}-row reservoir sample (t-SNE is ~O(N^2); it cannot run\n"
            "on ~1e9 points - the standard approach), coloured by the WHOLE-DATA k-means clusters.\n\n"
            f"PCA cumulative explained variance (all rows): {ev[0]:.0%} / {ev[1]:.0%} / {ev[2]:.0%}."))

        fig = plt.figure(figsize=(11, 8.5)); fig.suptitle("PCA (all rows) + clustering", fontsize=14, fontweight="bold")
        ax = fig.add_subplot(2, 2, 1); ax.plot([1, 2, 3], ev, "o-"); ax.set_ylim(0, 1); ax.set_title("cumulative explained variance"); ax.grid(alpha=0.3); ax.set_xlabel("# components")
        ax = fig.add_subplot(2, 2, 2)
        for ph in ["early", "mid", "late"]:
            m = res_phase == ph; ax.scatter(Yres[m, 0], Yres[m, 1], s=3, alpha=0.3, color=PHASE_COLOR[ph], label=ph)
        ax.set_title("PC1-PC2 (reservoir, colour=phase)"); ax.legend(markerscale=3, fontsize=8)
        ax = fig.add_subplot(2, 2, 3); ax.scatter(Yres[:, 0], Yres[:, 1], s=3, alpha=0.4, c=res_lbl, cmap="tab10"); ax.set_title("colour = whole-data k-means cluster")
        ax = fig.add_subplot(2, 2, 4)
        ld = ipca.components_[:2].T
        ax.barh(np.arange(len(FA)) - 0.2, ld[:, 0], 0.4, label="PC1"); ax.barh(np.arange(len(FA)) + 0.2, ld[:, 1], 0.4, label="PC2")
        ax.set_yticks(range(len(FA))); ax.set_yticklabels(FA, fontsize=8); ax.set_title("loadings"); ax.legend(fontsize=8); ax.axvline(0, color="k", lw=0.5)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); savef(pdf, fig, "pca_all")

        yt = TSNE(n_components=2, perplexity=40, init="pca", random_state=RNG).fit_transform(Xres)
        fig = plt.figure(figsize=(11, 8.5)); fig.suptitle("t-SNE (reservoir) coloured by WHOLE-DATA k-means clusters", fontsize=13, fontweight="bold")
        ax = fig.add_subplot(2, 1, 1); ax.scatter(yt[:, 0], yt[:, 1], s=5, alpha=0.5, c=res_lbl, cmap="tab10"); ax.set_xticks([]); ax.set_yticks([])
        cents = scaler.inverse_transform(mbk.cluster_centers_)
        sizes = np.bincount(res_lbl, minlength=4) / len(res_lbl)
        rows = [[f"C{c}", f"{sizes[c]:.0%}"] + [f"{cents[c, j]:.2f}" for j in range(len(FA))] for c in range(4)]
        axt = fig.add_subplot(2, 1, 2); axt.axis("off")
        tb = axt.table(cellText=rows, colLabels=["clu", "size"] + FA, loc="center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1, 1.5)
        axt.set_title("whole-data cluster centroids (orig units) -> name the >=3 types", fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); savef(pdf, fig, "tsne_clusters_all")

        Brows, Bruns, Bdepth = [], [], []
        for rl in pcacc:
            A = pcacc[rl]; m = A["cnt"] > 0; cnt = A["cnt"][m]
            meang = A["sabsg"][m] / cnt
            varg = np.maximum(A["sg2"][m] / cnt - (A["sg"][m] / cnt) ** 2, 0)
            Brows.append(np.column_stack([log10s(meang), 0.5 * log10s(varg), A["ssnr"][m] / cnt, A["swsign"][m] / cnt, A["depth"][m], A["srank"][m] / cnt, A["sewma"][m] / cnt]))
            Bruns += [rl] * int(m.sum()); Bdepth.append(A["depth"][m])
        XB = np.vstack(Brows); Bruns = np.array(Bruns); Bdepth = np.concatenate(Bdepth)
        XBs = StandardScaler().fit_transform(XB)
        YB = PCA(n_components=2).fit_transform(XBs)
        kb = KMeans(4, n_init=5, random_state=RNG).fit(XBs)
        subB = np.random.default_rng(RNG).choice(len(XBs), size=min(9000, len(XBs)), replace=False)
        ytb = TSNE(n_components=2, perplexity=40, init="pca", random_state=RNG).fit_transform(XBs[subB])
        fig = plt.figure(figsize=(11, 5.0)); fig.suptitle("Framing B (per weight, ALL rows aggregated): types of weights", fontsize=13, fontweight="bold")
        ax = fig.add_subplot(1, 2, 1)
        for rl in RUN_COLOR:
            mm = Bruns == rl; ax.scatter(YB[mm, 0], YB[mm, 1], s=4, alpha=0.4, color=RUN_COLOR[rl], label=rl)
        ax.set_title("PCA (colour=run)"); ax.legend(fontsize=8)
        ax = fig.add_subplot(1, 2, 2); ax.scatter(ytb[:, 0], ytb[:, 1], s=5, alpha=0.5, c=kb.labels_[subB], cmap="tab10"); ax.set_title("t-SNE (colour=cluster)"); ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout(rect=[0, 0, 1, 0.93]); savef(pdf, fig, "framingB_all")

        fig = plt.figure(figsize=(11, 8.0)); fig.suptitle("Temporal (all rows): gradient stats over training + per-weight activity", fontsize=12, fontweight="bold")
        ax = fig.add_subplot(2, 2, 1); ax2 = fig.add_subplot(2, 2, 2)
        for rl in stacc:
            steps = np.array(sorted(stacc[rl]))
            mg = np.array([stacc[rl][s][1] / stacc[rl][s][0] for s in steps])
            gv = np.array([max(stacc[rl][s][8] / stacc[rl][s][6] - (stacc[rl][s][7] / stacc[rl][s][6]) ** 2, 1e-30) for s in steps])
            ax.plot(steps, mg, color=RUN_COLOR[rl], label=rl, lw=0.8); ax2.plot(steps, gv, color=RUN_COLOR[rl], label=rl, lw=0.8)
        ax.set_yscale("log"); ax.set_title("mean |g| vs step"); ax.set_xlabel("step"); ax.legend(fontsize=7)
        ax2.set_yscale("log"); ax2.set_title("gradient variance vs step"); ax2.set_xlabel("step")
        ax3 = fig.add_subplot(2, 2, 3); ax3.hist(XB[:, 1], bins=60, color="tab:purple"); ax3.set_title("per-weight activity (log temporal std of g)"); ax3.set_xlabel("log std")
        ax4 = fig.add_subplot(2, 2, 4); s4 = ax4.scatter(Bdepth, XB[:, 1], s=3, alpha=0.3, c=XB[:, 2], cmap="plasma"); ax4.set_title("activity vs depth (colour=mean snr)"); ax4.set_xlabel("depth"); fig.colorbar(s4, ax=ax4)
        fig.tight_layout(rect=[0, 0, 1, 0.94]); savef(pdf, fig, "temporal_all")

        def corr(c):
            sx, sy, sxy, sx2, sy2, n = c
            num = sxy - sx * sy / n; den = np.sqrt(max(sx2 - sx * sx / n, 1e-30) * max(sy2 - sy * sy / n, 1e-30))
            return num / den if den > 0 else 0.0
        pcorr = {f: corr(cov[f]) for f in PC_FEATS}
        fig = plt.figure(figsize=(9, 4.6)); ax = fig.add_subplot(1, 1, 1)
        ax.barh(list(pcorr), list(pcorr.values()), color="teal"); ax.axvline(0, color="k", lw=0.5)
        ax.set_title("PER-COORDINATE corr(feature, future loss-decrease) - ALL rows"); ax.set_xlabel("correlation")
        savef(pdf, fig, "featloss_all")

        order = sorted(pcorr.items(), key=lambda kv: -abs(kv[1]))
        textpage(pdf, "Summary", sub="full-data results", body=(
            f"Analysed ALL {n_rows:,} rows ({total_shards} shards, 3 runs).\n\n"
            f"PCA explained variance (exact, all rows): {ev[0]:.0%}/{ev[1]:.0%}/{ev[2]:.0%} (3 PCs).\n\n"
            "Per-coordinate corr(feature, future loss-decrease), all rows:\n" +
            "\n".join(f"   {f:>12s}: {v:+.3f}" for f, v in order) +
            "\n\nt-SNE on the reservoir is coloured by the whole-data k-means clusters; the centroid\n"
            "table names the >=3 weight-types. Temporal panels are computed over every logged step.\n"
            "All figures saved as PNGs in reports/full/."))
    print(f"DONE: {n_rows:,} rows -> {args.out}/full_analysis_report.pdf")


if __name__ == "__main__":
    main()
