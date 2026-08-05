"""Approach-(B) label generation: forward-looking gradient "drift ratio".

Reads the per-coordinate gradient time-series logged by `src/donor_collect.py`
and, for each (coordinate, step) row, computes a self-supervised label from the
NEXT W logged steps:

    drift_ratio = |sum_{s in (t, t+W]} g_s| / (sum_{s} |g_s| + eps)   in [0, 1]

High drift  -> the coordinate keeps a consistent direction -> real signal (KEEP).
Low drift   -> it flips sign / cancels out -> redundant noise (safe to DROP).

This is the forward-looking target a deployable scorer learns to predict from
cheap present features (it must NOT peek at the future at deploy time).

Usage:
    python -m src.labels --run-dir data/runs/dev_fashionmnist_mlp --window 20
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

EPS = 1e-12


def compute_labels(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Compute forward-window labels per (coord_id, step) from the shared aggregate
    gradient `g_agg`, then merge them back onto every row (works for the long,
    per-worker format: a (coord_id, step) shares one label across all worker rows)."""
    # one row per (coord_id, step): g_agg is identical across workers
    base = (df[["coord_id", "step", "g_agg"]]
            .drop_duplicates(["coord_id", "step"])
            .sort_values(["coord_id", "step"], kind="stable")
            .reset_index(drop=True))
    out_chunks = []
    for _, grp in base.groupby("coord_id", sort=False):
        g = grp["g_agg"].to_numpy(np.float64)  # AGGREGATE gradient = true update direction
        L = len(g)
        if L <= window:
            continue
        P = np.concatenate([[0.0], np.cumsum(g)])
        A = np.concatenate([[0.0], np.cumsum(np.abs(g))])
        idx = np.arange(L - window)
        lo, hi = idx + 1, idx + 1 + window         # future window (t, t+W]
        net = np.abs(P[hi] - P[lo])                # future NET movement |Σ g| (magnitude-AWARE)
        absnet = A[hi] - A[lo]
        keep = grp.iloc[idx][["coord_id", "step"]].copy()
        keep["label_drift"] = (net / (absnet + EPS)).astype(np.float32)   # sign-consistency (magnitude-BLIND)
        keep["future_netmove"] = net.astype(np.float32)
        keep["future_absmean"] = (absnet / window).astype(np.float32)
        out_chunks.append(keep)
    if not out_chunks:
        raise RuntimeError("no coordinate had more than `window` logged steps")
    lab = pd.concat(out_chunks, ignore_index=True)
    # magnitude-aware target: per-step percentile rank (in [0,1]) of future net movement
    lab["label_netrank"] = lab.groupby("step")["future_netmove"].rank(pct=True).astype(np.float32)
    # broadcast labels back to every (worker) row for this (coord_id, step)
    return df.merge(lab, on=["coord_id", "step"], how="inner")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="dir with shard_*.parquet")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--out", default=None, help="output parquet (default: <run-dir>/labeled.parquet)")
    args = ap.parse_args()

    shards = sorted(glob.glob(os.path.join(args.run_dir, "shard_*.parquet")))
    if not shards:
        raise SystemExit(f"no shards found in {args.run_dir}")
    df = pq.ParquetDataset(shards).read().to_pandas()
    print(f"[labels] read {len(df):,} rows from {len(shards)} shard(s), "
          f"{df['coord_id'].nunique()} coords, {df['step'].nunique()} steps")

    labeled = compute_labels(df, args.window)
    out = args.out or os.path.join(args.run_dir, "labeled.parquet")
    labeled.to_parquet(out, compression="zstd", index=False)

    d = labeled["label_drift"].to_numpy()
    qs = np.quantile(d, [0.1, 0.5, 0.9])
    print(f"[labels] wrote {len(labeled):,} labeled rows -> {out}")
    print(f"[labels] drift  mean={d.mean():.3f}  q10/50/90={qs[0]:.3f}/{qs[1]:.3f}/{qs[2]:.3f}  "
          f"frac>0.5={np.mean(d > 0.5):.3f}")


if __name__ == "__main__":
    main()
