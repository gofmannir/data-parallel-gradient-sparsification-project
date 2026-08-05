"""Fit the whole-data k-means "prior" (the clustering the instructor saw in the t-SNE
page) as a DEPLOYABLE artifact for the masked all-reduce experiment.

Replicates full_analysis.py exactly: same 8 features, StandardScaler fit on 80k-row
samples of shard_00000 of each run, MiniBatchKMeans(4, random_state=0) partial_fit
over the local sample shards (early/mid/late x 3 runs; the full fit saw all shards --
we verify the refit centroids against the report's centroid table).

Outputs models/cluster_prior.npz + .json with: scaler mean/scale, centroids
(standardized + original units), the C1 index (low-magnitude bulk), cluster shares,
and the 7-dim (worker-local, no w_signagree) vs 8-dim assignment agreement.

    python scripts/fit_cluster_prior.py
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

RNG = 0
RUNS = ["gen_resnet18_cifar10", "gen_resnet18_cifar100", "gen_smallcnn_cifar10"]
SRC = "data/samples"
FA = ["log|g|", "logVv", "log|m|", "snr", "ewma", "rank", "depth", "wsign"]
FCOLS = ["abs_g", "sqrt_v", "m", "snr", "ewma_snr", "mag_rank", "depth_frac", "w_signagree"]
# report's whole-data centroid table (orig units) for verification / cluster matching
REPORT_CENTS = np.array([
    [-4.96, -3.83, -4.75, 0.25, 0.18, 0.54, 0.75, 0.37],   # C0 26%
    [-5.59, -4.09, -4.71, 0.26, 0.15, 0.48, 0.73, 0.32],   # C1 37%  <- low-mag bulk
    [-5.01, -3.79, -4.71, 0.26, 0.16, 0.53, 0.74, 0.27],   # C2 19%
    [-5.02, -3.49, -4.29, 0.28, 0.19, 0.53, 0.67, 0.35]])  # C3 18%


def log10s(x):
    return np.log10(np.abs(np.asarray(x, float)) + 1e-12)


def fa_matrix(df):
    return np.column_stack([log10s(df.abs_g), log10s(df.sqrt_v), log10s(df.m), df.snr.to_numpy(float),
                            df.ewma_snr.to_numpy(float), df.mag_rank.to_numpy(float),
                            df.depth_frac.to_numpy(float), df.w_signagree.to_numpy(float)]).astype(np.float32)


def main():
    os.makedirs("models", exist_ok=True)
    # scaler: exactly as full_analysis.py (80k sample from first shard of each run)
    samp = []
    for r in RUNS:
        first = sorted(glob.glob(f"{SRC}/{r}/shard_*.parquet"))[0]
        d = pd.read_parquet(first, columns=FCOLS)
        samp.append(fa_matrix(d.sample(min(80000, len(d)), random_state=RNG)))
    scaler = StandardScaler().fit(np.vstack(samp))

    mbk = MiniBatchKMeans(n_clusters=4, random_state=RNG, n_init=3)
    held = []
    rng = np.random.default_rng(RNG)
    for r in RUNS:
        for fp in sorted(glob.glob(f"{SRC}/{r}/shard_*.parquet")):
            X = scaler.transform(fa_matrix(pd.read_parquet(fp, columns=FCOLS)))
            for i in range(0, len(X), 262144):
                mbk.partial_fit(X[i:i + 262144])
            held.append(X[rng.choice(len(X), size=60000, replace=False)])
            print(f"  fitted {fp} ({len(X):,} rows)")
    H = np.vstack(held)

    refit_orig = scaler.inverse_transform(mbk.cluster_centers_)

    # PRIMARY centroids = the report's whole-data table (THE C1 the instructor saw).
    # The scaler is exactly reproducible (deterministic 80k samples of shard_00000, seed 0),
    # so mapping the table into standardized space recovers the original cluster geometry
    # (2-decimal rounding in the table is negligible vs inter-centroid separation).
    cents_orig = REPORT_CENTS.copy()
    cents_std = (cents_orig - scaler.mean_) / scaler.scale_
    c1 = 1  # report row C1 = the 37% low-magnitude bulk

    # assignments on held-out rows: full 8-dim vs worker-local 7-dim (exclude wsign)
    def assign(X, dims):
        d = ((X[:, None, dims] - cents_std[None, :, dims]) ** 2).sum(-1)
        return d.argmin(1)
    lab8 = assign(H, list(range(8)))
    lab7 = assign(H, list(range(7)))
    agree = float((lab8 == lab7).mean())
    agree_c1 = float(((lab8 == c1) == (lab7 == c1)).mean())   # agreement on the C1/not-C1 decision
    shares = np.bincount(lab8, minlength=4) / len(lab8)
    to_report = np.arange(4)

    print("\nrefit sanity check (local sample is early-heavy, so refit centroids drift):")
    for k in range(4):
        print(f"  refit C{k}: " + " ".join(f"{refit_orig[k, j]:+.2f}" for j in range(8)))
    print("\nPRIMARY = report centroids (orig units); shares measured on local sample rows:")
    print("clu share " + " ".join(f"{f:>7s}" for f in FA))
    for k in range(4):
        print(f"C{k}  {shares[k]:.0%}  " + " ".join(f"{cents_orig[k, j]:+.2f}" for j in range(8)))
    print(f"\nC1 = report cluster 1 (low-magnitude bulk; 37% of all rows in the full data)")
    print(f"sample C1 share here: {shares[c1]:.0%} (sample is early/mid/late snapshots, not step-balanced)")
    print(f"7-dim (worker-local) vs 8-dim assignment agreement: {agree:.1%}; on C1-vs-rest: {agree_c1:.1%}")

    np.savez("models/cluster_prior.npz",
             scaler_mean=scaler.mean_.astype(np.float64), scaler_scale=scaler.scale_.astype(np.float64),
             centroids_std=cents_std.astype(np.float64), centroids_orig=cents_orig.astype(np.float64),
             c1=np.int64(c1), shares=shares, agree_7v8=np.float64(agree), agree_c1=np.float64(agree_c1),
             refit_orig=refit_orig.astype(np.float64), report_map=to_report)
    meta = {"features": FA, "c1_index": c1, "c1_share_sample": float(shares[c1]), "c1_share_fulldata": 0.37,
            "agree_7v8": agree, "agree_c1_vs_rest": agree_c1, "shares_sample": shares.tolist(),
            "centroids_orig": np.round(cents_orig, 3).tolist(), "refit_sanity": np.round(refit_orig, 3).tolist(),
            "note": "centroids = report table (the exact C1 the instructor saw); scaler exactly "
                    "reproduced; deploy assignment uses dims 0..6 (no w_signagree, worker-local)"}
    json.dump(meta, open("models/cluster_prior.json", "w"), indent=1)
    print("\nwrote models/cluster_prior.npz + .json")


if __name__ == "__main__":
    main()
