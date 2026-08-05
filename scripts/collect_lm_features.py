"""E8: does the 4-cluster gradient taxonomy exist in a transformer LM?

Runs a short TinyGPT/tiny-Shakespeare training (default 800 steps, 4 workers,
same harness semantics as masked_train), logs the 7 worker-local features on a
16k-coordinate sample every 4 steps (mirroring the original donor collection:
read-features-then-update-moments, ewma updated at log steps), fits k-means(k=4),
and saves a task-specific prior for batch-2's optional LM cluster arms:

    models/lm_cluster_prior.npz  {scaler_mean[7], scaler_scale[7],
                                  centroids_std[4,7], centroids_orig[4,7], shares[4]}

Also prints the LM centroids next to the CNN prior's (first 7 dims) -- the
"is the taxonomy universal or CNN-specific?" comparison.

    python scripts/collect_lm_features.py --steps 800 --coords 16000
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.donor_collect import pick_device                       # noqa: E402
from src.masked_train import WorkerFeatureState, flat_grad      # noqa: E402
from src.lm_task import TinyGPT, ShakespeareData                # noqa: E402

EPS = 1e-8
LOG_EPS = 1e-12
FA7 = ["log|g|", "logVv", "log|m|", "snr", "ewma", "rank", "depth"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--log-every", type=int, default=4)
    ap.add_argument("--coords", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cnn-prior", default="models/cluster_prior.npz")
    ap.add_argument("--out", default="models/lm_cluster_prior.npz")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device("auto")
    N = args.workers
    lm = ShakespeareData("data/datasets", N, device)
    model = TinyGPT(lm.vocab_size).to(device)
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    numels = [p.numel() for p in params]
    P = int(sum(numels))
    offs = np.cumsum([0, *numels])
    L = len(params)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=EPS)

    # sampled coordinates, grouped by owning parameter (rank is within-param over the sample)
    rng = np.random.default_rng(args.seed)
    S = min(args.coords, P)
    flat_idx = np.sort(rng.choice(P, size=S, replace=False))
    layer_of = np.searchsorted(offs, flat_idx, side="right") - 1
    idx_t = torch.tensor(flat_idx, dtype=torch.long, device=device)
    depth_s = torch.tensor(layer_of / max(L - 1, 1), dtype=torch.float32, device=device)
    seg_slices = []          # (start, end) runs of equal layer within the sample
    s0 = 0
    for i in range(1, S + 1):
        if i == S or layer_of[i] != layer_of[s0]:
            seg_slices.append((s0, i))
            s0 = i

    st = WorkerFeatureState(N, P, device)
    rows = []
    print(f"[e8] TinyGPT P={P:,} sample={S} steps={args.steps} device={device}")
    for gstep in range(args.steps):
        grads = []
        wl = []
        for w in range(N):
            optimizer.zero_grad(set_to_none=True)
            x, y = lm.get_batch(w, args.batch_size // N)
            out = model(x)
            loss = F.cross_entropy(out.view(-1, out.size(-1)), y.view(-1))
            loss.backward()
            wl.append(float(loss.item()))
            grads.append(flat_grad(params))
        if gstep > 0 and gstep % args.log_every == 0:   # skip gstep=0: moments still zero -> log(0) rows
            bc1 = 1.0 - 0.9 ** gstep if gstep > 0 else 1.0
            bc2 = 1.0 - 0.999 ** gstep if gstep > 0 else 1.0
            for w in range(N):
                g = grads[w]
                mhat = st.m[w] / bc1
                sv = (st.v[w] / bc2).clamp_min(0).sqrt()
                snr_full = mhat.abs() / (sv + EPS)
                st.ewma[w].mul_(0.9).add_(snr_full, alpha=0.1)
                gs = g[idx_t].abs()
                rank = torch.empty(S, device=device)
                for a, b in seg_slices:
                    seg = gs[a:b]
                    n = b - a
                    rank[a:b] = torch.argsort(torch.argsort(seg)).float() / max(n - 1, 1)
                feats = torch.stack([
                    torch.log10(gs + LOG_EPS),
                    torch.log10(sv[idx_t] + LOG_EPS),
                    torch.log10(mhat[idx_t].abs() + LOG_EPS),
                    snr_full[idx_t], st.ewma[w][idx_t], rank, depth_s], dim=1)
                rows.append(feats.cpu().numpy().astype(np.float32))
        for w in range(N):
            st.update(w, grads[w])          # read-then-update, mirroring the donor collector
        agg = torch.stack(grads).mean(0)
        o = 0
        for p in params:
            n = p.numel()
            p.grad = agg[o:o + n].view_as(p)
            o += n
        optimizer.step()
        if (gstep + 1) % 200 == 0:
            print(f"[e8] step {gstep + 1}/{args.steps} loss {np.mean(wl):.3f}", flush=True)

    X = np.concatenate(rows, axis=0)
    print(f"[e8] feature rows: {X.shape[0]:,} x {X.shape[1]}")
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X)
    km = KMeans(n_clusters=4, n_init=5, random_state=args.seed).fit(scaler.transform(X))
    shares = np.bincount(km.labels_, minlength=4) / len(km.labels_)
    cents_std = km.cluster_centers_
    cents_orig = scaler.inverse_transform(cents_std)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, scaler_mean=scaler.mean_.astype(np.float64),
             scaler_scale=scaler.scale_.astype(np.float64),
             centroids_std=cents_std.astype(np.float64),
             centroids_orig=cents_orig.astype(np.float64), shares=shares)
    print(f"[e8] wrote {args.out}")

    print("\nLM centroids (orig units):")
    print("clu share " + " ".join(f"{f:>8s}" for f in FA7))
    for k in range(4):
        print(f"C{k}  {shares[k]:.0%}  " + " ".join(f"{cents_orig[k, j]:+.2f}" for j in range(7)))
    if os.path.exists(args.cnn_prior):
        cnn = np.load(args.cnn_prior)["centroids_orig"][:, :7]
        print("\nCNN prior centroids (first 7 dims, for comparison):")
        for k in range(cnn.shape[0]):
            print(f"C{k}       " + " ".join(f"{cnn[k, j]:+.2f}" for j in range(7)))


if __name__ == "__main__":
    main()
