"""Masked all-reduce experiment (instructor's C1 ask).

Each step, each worker classifies EVERY gradient coordinate with the whole-data
k-means prior (models/cluster_prior.npz = the exact clusters from the t-SNE page)
using only WORKER-LOCAL features (7 dims; w_signagree excluded), and coordinates
assigned to C1 (the low-magnitude bulk, 37% of rows) are NOT sent to the all-reduce.
No error feedback -- pure drop. Aggregation = sum(sent)/N (missing = 0).

Feature computation replicates src/donor_collect.py exactly: per-worker local Adam
moments (b1=.9, b2=.999) updated AFTER the mask is computed (causal), bias correction
with t = completed updates, snr=|m_hat|/(sqrt(v_hat)+1e-8), per-PARAM double-argsort
mag_rank, depth_frac = layer_i/(L-1). One deviation: ewma_snr updates every step
(collection logged every 4th step), same beta=0.9.

Arms:
  --mode baseline   dense mean all-reduce (replicates the gen training recipe)
  --mode c1         drop C1-classified coords per worker per step
  --mode random     drop random coords at the SAME per-(step,worker) rate as a prior
                    c1 run (--rate-file its losses.parquet) -> budget-matched control

    python -m src.masked_train --model resnet18 --mode c1 --steps 30000 --out data/mask_runs/resnet18_c1
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import DataLoader

from src.donor_collect import (build_model, get_datasets, make_worker_loaders,
                               partition_indices, pick_device, evaluate)


@torch.no_grad()
def evaluate_perclass(model, loader, device, n_classes):
    """Overall accuracy + per-class accuracy (E6). One pass over the test loader.
    try/finally: a mid-eval exception must not leave the model in eval() mode
    (BatchNorm would silently use running stats for all subsequent training)."""
    try:
        model.eval()
        correct = torch.zeros(n_classes, dtype=torch.long)
        total = torch.zeros(n_classes, dtype=torch.long)
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            total += torch.bincount(y, minlength=n_classes)
            hit = pred == y
            if hit.any():
                correct += torch.bincount(y[hit], minlength=n_classes)
        acc = float(correct.sum().item()) / max(float(total.sum().item()), 1.0)
        per_class = (correct.float() / total.float().clamp(min=1)).numpy()
        return acc, per_class
    finally:
        model.train()

EPS = 1e-8
LOG_EPS = 1e-12


def flat_grad(params):
    return torch.cat([p.grad.reshape(-1) for p in params])


class WorkerFeatureState:
    """Per-worker local moments + ewma over the FULL flattened parameter vector."""

    def __init__(self, n_workers, P, device):
        self.m = [torch.zeros(P, device=device) for _ in range(n_workers)]
        self.v = [torch.zeros(P, device=device) for _ in range(n_workers)]
        self.ewma = [torch.zeros(P, device=device) for _ in range(n_workers)]

    def update(self, w, g):
        self.m[w].mul_(0.9).add_(g, alpha=0.1)
        self.v[w].mul_(0.999).addcmul_(g, g, value=0.001)


def per_param_rank(absg, offsets):
    """mag_rank exactly as the collector: percentile of |g| WITHIN each param tensor."""
    r = torch.empty_like(absg)
    for a, b in offsets:
        seg = absg[a:b]
        n = b - a
        r[a:b] = torch.argsort(torch.argsort(seg)).float() / max(n - 1, 1)
    return r


def cluster_scores(g, w, st, t, depth, offsets, mean7, scale7, cent7, half_norm):
    """(P,4) cluster affinity via matmul; argmax(row) = nearest centroid over the 7 local dims
    (identical math to argmin ||z-c||^2 since argmin ||z-c||^2 = argmax (z.c - ||c||^2/2)).
    Causal: reads moments only (update AFTER)."""
    bc1 = 1.0 - 0.9 ** t if t > 0 else 1.0
    bc2 = 1.0 - 0.999 ** t if t > 0 else 1.0
    absg = g.abs()
    mhat = st.m[w] / bc1
    vhat = (st.v[w] / bc2).clamp_min(0)
    sv = vhat.sqrt()
    snr = mhat.abs() / (sv + EPS)
    st.ewma[w].mul_(0.9).add_(snr, alpha=0.1)
    Z = torch.stack([torch.log10(absg + LOG_EPS), torch.log10(sv + LOG_EPS),
                     torch.log10(mhat.abs() + LOG_EPS), snr, st.ewma[w],
                     per_param_rank(absg, offsets), depth], dim=1)
    Z.sub_(mean7).div_(scale7)
    return Z @ cent7.T - half_norm


def c1_mask(g, w, st, t, depth, offsets, mean7, scale7, cent7, c1_idx, half_norm):
    """Return drop mask (True = classified C1 = do NOT send)."""
    sc = cluster_scores(g, w, st, t, depth, offsets, mean7, scale7, cent7, half_norm)
    return sc.argmax(1) == c1_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet18", "vgg11", "tinygpt"])
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "shakespeare"])
    ap.add_argument("--mode", required=True,
                    choices=["baseline", "c1", "random", "c1_consensus",
                             "cluster", "mag_topk", "random_frac", "c1score", "snr_topk",
                             "group_drop"])
    # ---- group_drop (shared-mask group ablations; see src/group_masks.py) ----
    ap.add_argument("--group-kind", default="cluster",
                    choices=["cluster", "quantile", "static", "random"])
    ap.add_argument("--group", type=int, default=1, help="cluster kind: which cluster to drop (0..3)")
    ap.add_argument("--q-action", default="drop_top", choices=["drop_top", "keep_top", "keep_band"])
    ap.add_argument("--q-frac", type=float, default=0.25, help="quantile/random kinds: fraction")
    ap.add_argument("--q-skip", type=float, default=0.0, help="keep_band: skip the top q_skip ranks")
    ap.add_argument("--mask-file", default=None, help="static kind: .npz with boolean 'mask' of length P")
    ap.add_argument("--rotate-every", type=int, default=0, help="static kind: redraw random same-size mask every T steps")
    ap.add_argument("--mask-warmup", type=int, default=100,
                    help="dense steps before the shared mask activates (uniform across ALL kinds/arms)")
    ap.add_argument("--per-class-eval", action="store_true",
                    help="classification: log per-class accuracy at eval steps -> perclass.parquet (E6)")
    ap.add_argument("--ef", action="store_true",
                    help="error feedback: accumulate dropped residual per worker, add back next step "
                         "(supported for mag_topk / random_frac / snr_topk)")
    ap.add_argument("--diag-every", type=int, default=0,
                    help="snr_topk: every D steps log SNR-set vs magnitude-set overlap diagnostics (worker 0)")
    ap.add_argument("--consensus-k", type=int, default=4,
                    help="c1_consensus: drop a coord (for ALL workers) iff >=K workers classify it C1")
    ap.add_argument("--drop-frac", type=float, default=0.9,
                    help="mag_topk/random_frac/c1score: fraction of coords dropped per worker per step")
    ap.add_argument("--drop-cluster", type=int, default=0,
                    help="cluster mode: which prior cluster to drop (0=big/agreeing, 1=C1 bulk, ...)")
    ap.add_argument("--iid", action="store_true", help="IID worker sharding (default: non-IID Dirichlet)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--prior", default="models/cluster_prior.npz")
    ap.add_argument("--rate-file", default=None, help="c1 run losses.parquet (random mode)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device("auto")
    N = args.workers

    is_lm = args.dataset == "shakespeare"
    if is_lm != (args.model == "tinygpt"):
        raise SystemExit("--dataset shakespeare requires --model tinygpt (and vice versa)")
    n_classes = {"cifar10": 10, "cifar100": 100}.get(args.dataset, 0)
    lm = test_loader = class_ownership = None
    loaders, sizes = [], []
    if is_lm:
        from src.lm_task import TinyGPT, ShakespeareData, evaluate_lm
        lm = ShakespeareData("data/datasets", N, device)
        sizes = lm.sizes
        model = TinyGPT(lm.vocab_size).to(device)
    else:
        train_ds, test_ds = get_datasets(args.dataset, "data/datasets")
        loaders, sizes = make_worker_loaders(train_ds, N, args.batch_size // N, not args.iid, args.alpha, args.seed)
        test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
        model = build_model(args.model, n_classes).to(device)
        # worker class-ownership matrix (E6): same deterministic partition as the loaders
        targets_np = np.asarray(train_ds.targets)
        parts = partition_indices(targets_np, N, not args.iid, args.alpha, args.seed)
        class_ownership = [np.bincount(targets_np[p], minlength=n_classes).tolist() for p in parts]
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    numels = [p.numel() for p in params]
    P = int(sum(numels))
    offs = np.cumsum([0, *numels])
    offsets = [(int(offs[i]), int(offs[i + 1])) for i in range(len(params))]
    L = len(params)
    depth = torch.cat([torch.full((n,), i / max(L - 1, 1), device=device) for i, n in enumerate(numels)])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=EPS)
    print(f"[mask] {args.model}/{args.mode} device={device} P={P:,} workers={N} shards={sizes}", flush=True)

    st = mean7 = scale7 = cent7 = half_norm = None
    c1_idx = -1
    if args.mode == "snr_topk":
        # Adam-SNR Top-K (project plan §6): per-worker LOCAL moments over the RAW gradient
        # stream (updated with unmasked g every step -> no starvation of dropped coords).
        # score = |m̂|/(√v̂+eps); keep top-K by score. ewma buffer unused here.
        st = WorkerFeatureState(N, P, device)
    if args.ef and args.mode not in ("mag_topk", "random_frac", "snr_topk"):
        raise SystemExit("--ef is only supported for mag_topk / random_frac / snr_topk")
    efbuf = [torch.zeros(P, device=device) for _ in range(N)] if args.ef else None
    diag_rows = []
    masker = None
    if args.mode == "group_drop":
        from src.group_masks import GroupMasker
        masker = GroupMasker(args, P, depth, offsets, device)
    if args.mode in ("c1", "c1_consensus", "cluster", "c1score"):
        pr = np.load(args.prior)
        mean7 = torch.tensor(pr["scaler_mean"][:7], dtype=torch.float32, device=device)
        scale7 = torch.tensor(pr["scaler_scale"][:7], dtype=torch.float32, device=device)
        cent7 = torch.tensor(pr["centroids_std"][:, :7], dtype=torch.float32, device=device)
        half_norm = 0.5 * (cent7 ** 2).sum(1)
        c1_idx = int(pr["c1"])
        st = WorkerFeatureState(N, P, device)
    rates = None
    if args.mode == "random":
        if not args.rate_file:
            raise SystemExit("--rate-file required for random mode")
        rt = pq.read_table(args.rate_file).to_pandas().set_index("step")
        rates = np.stack([rt[f"drop_w{w}"].to_numpy(float) for w in range(N)], 1)  # [steps, N]

    iters = [iter(l) for l in loaders]
    recs, lay_rows, perclass_rows, maskstats_rows = [], [], [], []
    for gstep in range(args.steps):
        xs, ys = [], []
        if is_lm:
            for w in range(N):
                xb, yb = lm.get_batch(w, args.batch_size // N)
                xs.append(xb)
                ys.append(yb)
        else:
            for w in range(N):
                try:
                    xb, yb = next(iters[w])
                except StopIteration:
                    iters[w] = iter(loaders[w])
                    xb, yb = next(iters[w])
                xs.append(xb.to(device))
                ys.append(yb.to(device))
        gmask = masker.mask(gstep) if masker is not None else None
        if masker is not None and gstep % 50 == 0:
            maskstats_rows.append({"step": gstep, **masker.last_stats})
        if masker is not None and gmask is not None and gstep % 1000 == 0:
            for li, (a, b) in enumerate(offsets):
                lay_rows.append({"step": gstep, "layer_id": li, "worker": -1,
                                 "drop_frac": float(gmask[a:b].float().mean().item())})

        agg = torch.zeros(P, device=device)
        wl, dr = [], []
        gs_list, votes = [], None
        for w in range(N):
            optimizer.zero_grad(set_to_none=True)
            out = model(xs[w])
            if is_lm:
                loss = F.cross_entropy(out.view(-1, out.size(-1)), ys[w].view(-1))
            else:
                loss = F.cross_entropy(out, ys[w])
            loss.backward()
            wl.append(float(loss.item()))
            g = flat_grad(params)
            g_work = g + efbuf[w] if efbuf is not None else g   # EF-corrected working vector
            if args.mode == "group_drop":
                # ONE shared mask for all workers this step -> dropped coords are truly
                # silenced in the aggregate (no cross-worker covering). drop_w columns are
                # identical across workers BY DESIGN. NOTE: masks raw g (g_work == g here;
                # --ef is rejected for group_drop) -- if EF is ever enabled, mask g_work.
                dr.append(float(gmask.float().mean().item()) if gmask is not None else 0.0)
                if gmask is not None:
                    g = g * (~gmask).float()
            elif args.mode == "c1":
                drop = c1_mask(g, w, st, gstep, depth, offsets, mean7, scale7, cent7, c1_idx, half_norm)
                st.update(w, g)  # causal: AFTER the mask
                dr.append(float(drop.float().mean().item()))
                if gstep % 1000 == 0:
                    for li, (a, b) in enumerate(offsets):
                        lay_rows.append({"step": gstep, "layer_id": li, "worker": w,
                                         "drop_frac": float(drop[a:b].float().mean().item())})
                g = g * (~drop).float()
            elif args.mode == "c1_consensus":
                drop_w = c1_mask(g, w, st, gstep, depth, offsets, mean7, scale7, cent7, c1_idx, half_norm)
                st.update(w, g)  # causal: AFTER the mask
                votes = drop_w.long() if votes is None else votes + drop_w.long()
                gs_list.append(g)  # flat_grad already copies (torch.cat)
                continue
            elif args.mode in ("cluster", "c1score"):
                sc = cluster_scores(g, w, st, gstep, depth, offsets, mean7, scale7, cent7, half_norm)
                st.update(w, g)  # causal: AFTER the mask
                if args.mode == "cluster":
                    drop = sc.argmax(1) == args.drop_cluster
                else:
                    # C1-ness score: affinity to C1 minus best other-cluster affinity;
                    # drop the drop_frac most C1-like coords (budgeted generalization of the C1 rule)
                    others = torch.cat([sc[:, :c1_idx], sc[:, c1_idx + 1:]], dim=1).max(1).values
                    s = sc[:, c1_idx] - others
                    kth = torch.kthvalue(s, max(P - int(args.drop_frac * P), 1)).values
                    drop = s >= kth
                dr.append(float(drop.float().mean().item()))
                if gstep % 1000 == 0:
                    for li, (a, b) in enumerate(offsets):
                        lay_rows.append({"step": gstep, "layer_id": li, "worker": w,
                                         "drop_frac": float(drop[a:b].float().mean().item())})
                g = g * (~drop).float()
            elif args.mode == "mag_topk":
                # with --ef: select on |g+e| (per-step-optimal EF-TopK, Sahu 2021) — the strong baseline
                absg = g_work.abs()
                kth = torch.kthvalue(absg, max(int(args.drop_frac * P), 1)).values
                drop = absg <= kth
                dr.append(float(drop.float().mean().item()))
                g = g_work * (~drop).float()
            elif args.mode == "snr_topk":
                # Adam-SNR Top-K: score = |m̂|/(√v̂+eps) from this worker's own moments of its
                # RAW gradient stream (Adam semantics: update with g_t, then read). Payload is
                # the EF-corrected g_work; the SCORE never sees the residual (signal model of
                # the true gradient, starvation-safe).
                st.update(w, g)
                bc1 = 1.0 - 0.9 ** (gstep + 1)
                bc2 = 1.0 - 0.999 ** (gstep + 1)
                score = (st.m[w] / bc1).abs() / ((st.v[w] / bc2).clamp_min(0).sqrt() + EPS)
                kth = torch.kthvalue(score, max(int(args.drop_frac * P), 1)).values
                drop = score <= kth
                if args.diag_every and w == 0 and gstep % args.diag_every == 0:
                    absg = g.abs()
                    mkth = torch.kthvalue(absg, max(int(args.drop_frac * P), 1)).values
                    magkeep = absg > mkth
                    snrkeep = ~drop
                    kk = float(snrkeep.sum().item())
                    diag_rows.append({
                        "step": gstep,
                        "overlap": float((magkeep & snrkeep).sum().item()) / max(kk, 1.0),
                        "med_score_magkept": float(score[magkeep].median().item()) if magkeep.any() else 0.0,
                        "med_score_all": float(score.median().item()),
                        "med_absg_snrkept": float(absg[snrkeep].median().item()) if snrkeep.any() else 0.0,
                        "med_absg_all": float(absg.median().item()),
                    })
                dr.append(float(drop.float().mean().item()))
                g = g_work * (~drop).float()
            elif args.mode == "random_frac":
                keep = torch.rand(P, device=device) >= args.drop_frac
                dr.append(args.drop_frac)
                g = g_work * keep.float()
            elif args.mode == "random":
                p_w = float(rates[min(gstep, len(rates) - 1), w])
                keep = torch.rand(P, device=device) >= p_w
                dr.append(p_w)
                g = g * keep.float()
            if efbuf is not None:
                efbuf[w] = g_work - g        # residual = what was NOT sent this step
            agg += g
        if args.mode == "c1_consensus":
            # workers AGREE: a coord is dropped for EVERYONE iff >=K workers classify it C1;
            # every coordinate therefore arrives from all N workers or from none (full silencing).
            drop = votes >= args.consensus_k
            agg = torch.stack(gs_list).sum(0) * (~drop).float()
            dr = [float(drop.float().mean().item())] * N
            if gstep % 1000 == 0:
                for li, (a, b) in enumerate(offsets):
                    lay_rows.append({"step": gstep, "layer_id": li, "worker": -1,
                                     "drop_frac": float(drop[a:b].float().mean().item())})
        agg /= N
        if masker is not None:
            masker.observe(agg, gmask)          # refresh last-seen ref on kept coords

        for (a, b), p in zip(offsets, params):
            p.grad = agg[a:b].view_as(p)
        optimizer.step()

        rec = {"step": gstep + 1, "train_loss": float(np.mean(wl)),
               "test_acc": float("nan"), "val_loss": float("nan")}
        for w in range(N):
            rec[f"loss_w{w}"] = wl[w]
            rec[f"drop_w{w}"] = dr[w] if dr else 0.0
        if (gstep + 1) % args.eval_every == 0:
            mdrop = float(np.mean(dr)) if dr else 0.0
            if is_lm:
                from src.lm_task import evaluate_lm
                rec["val_loss"] = evaluate_lm(model, lm)
                print(f"[mask] {args.model}/{args.mode} step {gstep + 1:6d} loss {rec['train_loss']:.4f} "
                      f"val_loss {rec['val_loss']:.4f} drop {mdrop:.3f}", flush=True)
            else:
                if args.per_class_eval:
                    rec["test_acc"], pc = evaluate_perclass(model, test_loader, device, n_classes)
                    for c in range(n_classes):
                        perclass_rows.append({"step": gstep + 1, "class_id": c, "acc": float(pc[c])})
                else:
                    rec["test_acc"] = evaluate(model, test_loader, device)
                print(f"[mask] {args.model}/{args.mode} step {gstep + 1:6d} loss {rec['train_loss']:.4f} "
                      f"acc {rec['test_acc']:.4f} drop {mdrop:.3f}", flush=True)
        recs.append(rec)

    cols = (["step", "train_loss", "test_acc", "val_loss"] +
            [f"loss_w{w}" for w in range(N)] + [f"drop_w{w}" for w in range(N)])
    pq.write_table(pa.table({c: np.array([r.get(c, float("nan")) for r in recs],
                                         dtype=np.int64 if c == "step" else np.float64) for c in cols}),
                   os.path.join(args.out, "losses.parquet"), compression="zstd")
    if lay_rows:
        pq.write_table(pa.Table.from_pylist(lay_rows), os.path.join(args.out, "layerprof.parquet"), compression="zstd")
    if diag_rows:
        pq.write_table(pa.Table.from_pylist(diag_rows), os.path.join(args.out, "diag.parquet"), compression="zstd")
    if perclass_rows:
        pq.write_table(pa.Table.from_pylist(perclass_rows), os.path.join(args.out, "perclass.parquet"), compression="zstd")
    if maskstats_rows:
        pq.write_table(pa.Table.from_pylist(maskstats_rows), os.path.join(args.out, "maskstats.parquet"), compression="zstd")
    accs = [r["test_acc"] for r in recs if not np.isnan(r["test_acc"])]
    vls = [r["val_loss"] for r in recs if not np.isnan(r["val_loss"])]
    meta = {"model": args.model, "dataset": args.dataset, "mode": args.mode, "ef": bool(args.ef),
            "metric": "val_loss" if is_lm else "test_acc", "steps": args.steps, "P": P,
            "final_test_acc": accs[-1] if accs else None, "best_test_acc": max(accs) if accs else None,
            "final_val_loss": vls[-1] if vls else None, "best_val_loss": min(vls) if vls else None,
            "final_train_loss": float(np.mean([r["train_loss"] for r in recs[-100:]]))}
    # avg_drop over the MASKED phase only (group_drop warmup steps would dilute it and
    # mislead the report's count-matched control selection)
    drop_recs = recs[args.mask_warmup:] if args.mode == "group_drop" else recs
    meta["avg_drop"] = (float(np.mean([np.mean([r[f"drop_w{w}"] for w in range(N)]) for r in drop_recs]))
                        if args.mode != "baseline" and drop_recs else 0.0)
    if args.mode == "group_drop":
        meta["shared_mask"] = True          # drop_w columns are identical by design
        meta["mask_warmup"] = args.mask_warmup
        meta["group_kind"] = args.group_kind
        meta["group"] = args.group if args.group_kind == "cluster" else None
        meta["q_action"] = args.q_action if args.group_kind == "quantile" else None
        meta["q_frac"] = args.q_frac
        meta["q_skip"] = args.q_skip
        meta["mask_file"] = args.mask_file
        meta["rotate_every"] = args.rotate_every
    if class_ownership is not None:
        meta["class_ownership"] = class_ownership
    with open(os.path.join(args.out, "meta.json"), "w") as f:   # written LAST = completion marker
        json.dump(meta, f, indent=1)
    print("[mask] done:", json.dumps(meta))


if __name__ == "__main__":
    main()
