"""The judge / scorer: a tiny per-coordinate MLP that predicts the forward-looking
redundancy label (drift) from DEPLOY-ELIGIBLE local features only.

It must beat the single best heuristic (raw Adam SNR) at predicting the label,
otherwise "learned selection collapses to Adam-SNR" (still a valid result).

Usage:
    python -m src.scorer --labeled data/runs/dev_fashionmnist_mlp/labeled.parquet \
        --out data/runs/dev_fashionmnist_mlp/judge
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Deploy-eligible features only (see docs/DESIGN_CONSTRAINTS.md). NOT g_agg / w_*.
FEATURE_NAMES = ["snr", "ewma_snr", "log_abs_m", "log_sqrt_v", "log_abs_g", "mag_rank", "depth_frac"]


def featurize_arrays(snr, ewma_snr, m, sqrt_v, abs_g, mag_rank, depth_frac) -> np.ndarray:
    """Build the judge's input matrix from raw per-coordinate arrays.
    Used identically at training time (donor data) and at deploy time (eval)."""
    return np.stack([
        np.asarray(snr, np.float32),
        np.asarray(ewma_snr, np.float32),
        np.log(np.abs(np.asarray(m, np.float32)) + 1e-12),
        np.log(np.asarray(sqrt_v, np.float32) + 1e-12),
        np.log(np.asarray(abs_g, np.float32) + 1e-12),
        np.asarray(mag_rank, np.float32),
        np.asarray(depth_frac, np.float32),
    ], axis=1).astype(np.float32)


class Judge(nn.Module):
    def __init__(self, d_in: int, hidden=(32, 32)):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_judge(out_dir: str, device):
    norm = np.load(os.path.join(out_dir, "norm.npz"))
    model = Judge(len(FEATURE_NAMES)).to(device)
    model.load_state_dict(torch.load(os.path.join(out_dir, "judge.pt"), map_location=device))
    model.eval()
    return model, norm["mu"].astype(np.float32), norm["sd"].astype(np.float32)


@torch.no_grad()
def score(model, mu, sd, X: np.ndarray, device) -> np.ndarray:
    Xn = (X - mu) / sd
    t = torch.as_tensor(Xn, dtype=torch.float32, device=device)
    return model(t).float().cpu().numpy()


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="label_drift",
                    help="label column to predict: label_drift (sign-consistency) | label_netrank (magnitude-aware)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = pick_device()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    df = pd.read_parquet(args.labeled)
    X = featurize_arrays(df["snr"], df["ewma_snr"], df["m"], df["sqrt_v"], df["abs_g"],
                         df["mag_rank"], df["depth_frac"])
    y = df[args.target].to_numpy(np.float32)
    print(f"[scorer] target = {args.target}")
    coords = df["coord_id"].to_numpy()

    # split by COORDINATE (no coordinate appears in both train and val -> no leakage)
    uniq = np.unique(coords)
    rng.shuffle(uniq)
    val_set = set(uniq[: max(1, int(0.2 * len(uniq)))].tolist())
    val = np.fromiter((c in val_set for c in coords), bool, len(coords))
    tr = ~val
    print(f"[scorer] {tr.sum():,} train rows / {val.sum():,} val rows ({len(uniq)} coords)")

    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = (X - mu) / sd
    Xtr = torch.as_tensor(Xn[tr], device=device)
    ytr = torch.as_tensor(y[tr], device=device)
    Xva = torch.as_tensor(Xn[val], device=device)

    model = Judge(X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = Xtr.shape[0]
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, args.batch):
            j = perm[i: i + args.batch]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(Xtr[j]), ytr[j])
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        print(f"[scorer] epoch {ep+1}/{args.epochs}  train_bce {tot/n:.4f}")

    with torch.no_grad():
        pred_va = torch.sigmoid(model(Xva)).float().cpu().numpy()
    yva = y[val]
    judge_corr = np.corrcoef(pred_va, yva)[0, 1]
    snr_corr = np.corrcoef(df["snr"].to_numpy()[val], yva)[0, 1]
    ewma_corr = np.corrcoef(df["ewma_snr"].to_numpy()[val], yva)[0, 1]
    mag_corr = np.corrcoef(df["abs_g"].to_numpy()[val], yva)[0, 1]

    torch.save(model.state_dict(), os.path.join(args.out, "judge.pt"))
    np.savez(os.path.join(args.out, "norm.npz"), mu=mu, sd=sd)
    print(f"[scorer] saved -> {args.out}")
    print(f"[scorer] VAL correlation with target '{args.target}' (higher = better predictor):")
    print(f"           learned judge  : {judge_corr:+.3f}")
    print(f"           magnitude |g|  : {mag_corr:+.3f}")
    print(f"           raw Adam SNR   : {snr_corr:+.3f}")
    print(f"           EWMA SNR       : {ewma_corr:+.3f}")
    best_base = max(mag_corr, snr_corr, ewma_corr)
    verdict = "JUDGE BEATS heuristics" if judge_corr > best_base + 0.02 else "judge ~= best heuristic (collapse)"
    print(f"[scorer] verdict: {verdict}")


if __name__ == "__main__":
    main()
