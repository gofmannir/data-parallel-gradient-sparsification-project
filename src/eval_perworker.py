"""Non-IID PER-WORKER sparsified-all-reduce eval (deployment-faithful).

Each worker computes its LOCAL gradient on its non-IID shard, forms p_w = g_w + e_w
(its own error-feedback buffer), selects its top-K LOCAL coordinates by a LOCAL
score, "sends" them; the server sums the sparse uploads and averages. Every
compressed rule uses the SAME per-worker budget K.

This is the regime where per-worker magnitude is a NOISY estimate, so SNR /
learned selection has a chance to beat it (the core hypothesis). Rules:
    dense / random / magnitude / adam_snr / learned (judge on local features).

Usage:
    python -m src.eval_perworker --config configs/enhanced_fashionmnist.yaml \
        --judge-dir data/runs/enh_fashionmnist_mlp/judge_netrank --k 0.02 --steps 2000
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.donor_collect import (LocalMoments, build_model, evaluate, get_datasets,
                               make_worker_loaders, pick_device)
from src import scorer as J

RULES = ["dense", "random", "magnitude", "adam_snr", "learned"]


def worker_topk(scores, named, k, total):
    flat = torch.cat([scores[n].reshape(-1) for n, _ in named])
    kc = max(1, int(k * total))
    thr = torch.topk(flat, kc).values.min()
    return {n: (scores[n] >= thr) for n, _ in named}


def run_rule(rule, cfg, k, steps, eval_every, judge_bundle, device, use_ef=True):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = build_model(cfg["model"]).to(device)
    train_ds, test_ds = get_datasets(cfg["dataset"], cfg["data_dir"])
    N = cfg["num_workers_sim"]
    micro_bs = cfg["batch_size"] // N
    noniid = cfg.get("noniid", {}).get("enabled", False)
    alpha = cfg.get("noniid", {}).get("alpha", 0.5)
    worker_loaders, _ = make_worker_loaders(train_ds, N, micro_bs, noniid, alpha, cfg["seed"])
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    oc = cfg["optimizer"]
    opt = torch.optim.Adam(model.parameters(), lr=oc["lr"], betas=tuple(oc["betas"]), eps=float(oc["eps"]))
    b1, b2 = oc["betas"]
    eps = float(oc["eps"])
    ewma_beta = cfg["features"]["ewma_beta"]
    named = list(model.named_parameters())
    total = sum(p.numel() for _, p in named)
    L = len(named)

    ef = [{n: torch.zeros_like(p) for n, p in named} for _ in range(N)]   # per-worker error feedback
    lm = LocalMoments.build(N, dict(named), b1, b2)
    ewma = [{n: torch.zeros(p.numel(), device=device) for n, p in named} for _ in range(N)]
    depth_np = {n: np.full(p.numel(), i / max(L - 1, 1), np.float32) for i, (n, p) in enumerate(named)}
    judge, mu, sd = judge_bundle if judge_bundle else (None, None, None)

    iters = [iter(l) for l in worker_loaders]
    curve, gstep = [], 0
    model.train()
    while gstep < steps:
        xs, ys = [], []
        for w in range(N):
            try:
                xb, yb = next(iters[w])
            except StopIteration:
                iters[w] = iter(worker_loaders[w])
                xb, yb = next(iters[w])
            xs.append(xb.to(device))
            ys.append(yb.to(device))

        worker_grads = []
        for w in range(N):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xs[w]), ys[w]).backward()
            worker_grads.append({n: p.grad.detach().clone() for n, p in named if p.grad is not None})

        sent_sum = {n: torch.zeros_like(p) for n, p in named}
        bc1 = 1 - b1 ** gstep if gstep > 0 else 1.0
        bc2 = 1 - b2 ** gstep if gstep > 0 else 1.0
        for w in range(N):
            pw = {n: worker_grads[w][n] + (ef[w][n] if use_ef else 0) for n, _ in named}
            if rule == "dense":
                for n, _ in named:
                    sent_sum[n] += pw[n]
                continue
            scores = {}
            for n, p in named:
                if rule == "random":
                    scores[n] = torch.rand_like(pw[n])
                    continue
                if rule == "magnitude":
                    scores[n] = pw[n].abs()
                    continue
                m = (lm.m[w][n] / bc1).reshape(-1)
                v = (lm.v[w][n] / bc2).reshape(-1)
                sqrt_v = v.clamp_min(0).sqrt()
                snr = m.abs() / (sqrt_v + eps)
                ewma[w][n] = ewma_beta * ewma[w][n] + (1 - ewma_beta) * snr
                if rule == "adam_snr":
                    scores[n] = snr.reshape_as(pw[n])
                    continue
                absp = pw[n].detach().reshape(-1).abs()
                rank = absp.argsort().argsort().float() / max(absp.numel() - 1, 1)
                X = J.featurize_arrays(snr.cpu().numpy(), ewma[w][n].cpu().numpy(), m.cpu().numpy(),
                                       sqrt_v.cpu().numpy(), absp.cpu().numpy(), rank.cpu().numpy(), depth_np[n])
                scores[n] = torch.as_tensor(J.score(judge, mu, sd, X, device), device=device).reshape_as(pw[n])
            mask = worker_topk(scores, named, k, total)
            for n, _ in named:
                sent_sum[n] += pw[n] * mask[n]
                if use_ef:
                    ef[w][n] = pw[n] * (~mask[n])

        lm.update(worker_grads)                       # update local moments AFTER reading (causal)
        for n, p in named:
            p.grad = sent_sum[n] / N                  # server averages the sparse uploads
        opt.step()
        gstep += 1
        if gstep % eval_every == 0 or gstep == steps:
            acc = evaluate(model, test_loader, device)
            curve.append((gstep, acc))
            print(f"[pw:{rule:9s}] step {gstep:5d}  test_acc {acc:.4f}")
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--k", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--tag", default="noniid")
    ap.add_argument("--no-ef", action="store_true", help="disable error feedback (test bias sensitivity)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = pick_device("auto")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    judge_bundle = J.load_judge(args.judge_dir, device)

    results = {}
    for rule in RULES:
        print(f"\n=== per-worker rule: {rule} (K={args.k:.0%}, non-IID) ===")
        results[rule] = run_rule(rule, cfg, args.k, args.steps, args.eval_every, judge_bundle, device, use_ef=not args.no_ef)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    for rule in RULES:
        xs = [s for s, _ in results[rule]]
        ys = [a for _, a in results[rule]]
        plt.plot(xs, ys, "--" if rule == "dense" else "-", marker="o", ms=3, label=rule)
    plt.xlabel("step")
    plt.ylabel("test accuracy")
    plt.title(f"{cfg['dataset']}/{cfg['model']} — PER-WORKER non-IID selection @ K={args.k:.0%}")
    plt.legend()
    plt.grid(alpha=0.3)
    png = os.path.join(args.out_dir, f"perworker_{cfg['dataset']}_k{args.k}_{args.tag}.png")
    plt.savefig(png, dpi=130, bbox_inches="tight")

    finals = {r: results[r][-1][1] for r in RULES}
    with open(os.path.join(args.out_dir, f"perworker_results_k{args.k}_{args.tag}.json"), "w") as f:
        json.dump({"k": args.k, "steps": args.steps, "noniid": True, "final_acc": finals, "curves": results}, f, indent=2)

    print(f"\n=== FINAL per-worker test acc @ K={args.k:.0%} (non-IID) ===")
    for r in RULES:
        print(f"   {r:10s}: {finals[r]:.4f}")
    comp = {r: finals[r] for r in ("magnitude", "adam_snr", "learned")}
    best = max(comp, key=comp.get)
    print(f"\n[pw] plot -> {png}")
    print(f"[pw] best compressed: {best} ({comp[best]:.4f}) | magnitude {comp['magnitude']:.4f} | dense {finals['dense']:.4f}")


if __name__ == "__main__":
    main()
