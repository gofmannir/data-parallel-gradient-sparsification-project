"""PoC evaluation: does the learned judge SELECT better gradients than the
heuristics at a matched communication budget?

Compress-the-aggregate setting with error feedback (standard Stich-style
sparsified-SGD-with-memory). Each step we form p = g + error_buffer, keep the
global top-K coordinates by a selection SCORE, send those, accumulate the rest:

    dense     : send everything (K = 100%)  -> reference
    random    : random score                -> lower bound
    magnitude : |p|                          -> classic Top-K
    adam_snr  : |m|/sqrt(v) (pre-step)       -> the heuristic spine
    learned   : judge(local features)        -> our meta-model

All compressed rules use the SAME K, so any difference is purely *which*
coordinates get sent. See docs/DESIGN_CONSTRAINTS.md for the fidelity caveats.

Usage:
    python -m src.eval_compression --config configs/dev_fashionmnist.yaml \
        --judge-dir data/runs/dev_fashionmnist_mlp/judge --k 0.02 --steps 2000
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.donor_collect import build_loaders, build_model, evaluate, pick_device
from src import scorer as J

RULES = ["dense", "random", "magnitude", "adam_snr", "learned"]


def run_rule(rule, cfg, k, steps, eval_every, judge_bundle, device):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = build_model(cfg["model"]).to(device)
    train_loader, test_loader = build_loaders(cfg["dataset"], cfg["data_dir"], cfg["batch_size"])
    oc = cfg["optimizer"]
    opt = torch.optim.Adam(model.parameters(), lr=oc["lr"], betas=tuple(oc["betas"]), eps=float(oc["eps"]))
    b1, b2 = oc["betas"]
    eps = float(oc["eps"])
    ewma_beta = cfg["features"]["ewma_beta"]

    named = list(model.named_parameters())
    total = sum(p.numel() for _, p in named)
    L = len(named)
    ef = {n: torch.zeros_like(p) for n, p in named}
    ewma = {n: torch.zeros(p.numel(), device=device) for n, p in named}
    depth_np = {n: np.full(p.numel(), (i / max(L - 1, 1)), np.float32) for i, (n, p) in enumerate(named)}
    judge, mu, sd = judge_bundle if judge_bundle else (None, None, None)

    curve = []
    gstep = 0
    model.train()
    while gstep < steps:
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()

            pvals, scores = {}, {}
            for n, p in named:
                pcur = p.grad + ef[n]
                pvals[n] = pcur
                if rule == "dense":
                    continue
                if rule == "random":
                    scores[n] = torch.rand_like(pcur)
                    continue
                if rule == "magnitude":
                    scores[n] = pcur.abs()
                    continue
                # adam_snr / learned need pre-step moments
                st = opt.state.get(p, {})
                if "exp_avg" in st and float(st.get("step", 0.0)) > 0:
                    t = float(st["step"])
                    m = (st["exp_avg"] / (1 - b1 ** t)).reshape(-1)
                    v = (st["exp_avg_sq"] / (1 - b2 ** t)).reshape(-1)
                else:
                    m = torch.zeros(p.numel(), device=device)
                    v = torch.zeros(p.numel(), device=device)
                sqrt_v = v.clamp_min(0).sqrt()
                snr = m.abs() / (sqrt_v + eps)
                ewma[n] = ewma_beta * ewma[n] + (1 - ewma_beta) * snr
                if rule == "adam_snr":
                    scores[n] = snr.reshape_as(pcur)
                else:  # learned
                    absp = pcur.detach().reshape(-1).abs()
                    rank = absp.argsort().argsort().float() / max(absp.numel() - 1, 1)
                    X = J.featurize_arrays(
                        snr.cpu().numpy(), ewma[n].cpu().numpy(), m.cpu().numpy(),
                        sqrt_v.cpu().numpy(), absp.cpu().numpy(), rank.cpu().numpy(), depth_np[n],
                    )
                    logit = J.score(judge, mu, sd, X, device)
                    scores[n] = torch.as_tensor(logit, device=device).reshape_as(pcur)

            if rule == "dense":
                for n, p in named:
                    p.grad = pvals[n]
            else:
                flat = torch.cat([scores[n].reshape(-1) for n, _ in named])
                kc = max(1, int(k * total))
                thresh = torch.topk(flat, kc).values.min()
                for n, p in named:
                    mask = scores[n] >= thresh
                    p.grad = pvals[n] * mask
                    ef[n] = pvals[n] * (~mask)

            opt.step()
            gstep += 1
            if gstep % eval_every == 0 or gstep == steps:
                acc = evaluate(model, test_loader, device)
                curve.append((gstep, acc))
                print(f"[eval:{rule:9s}] step {gstep:5d}  test_acc {acc:.4f}")
            if gstep >= steps:
                break
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--k", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. 'netmove'")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    os.makedirs(args.out_dir, exist_ok=True)
    device = pick_device("auto")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    judge_bundle = J.load_judge(args.judge_dir, device)

    results = {}
    for rule in RULES:
        print(f"\n=== rule: {rule} (K={args.k:.0%}) ===")
        results[rule] = run_rule(rule, cfg, args.k, args.steps, args.eval_every, judge_bundle, device)

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    for rule in RULES:
        xs = [s for s, _ in results[rule]]
        ys = [a for _, a in results[rule]]
        style = "--" if rule == "dense" else "-"
        plt.plot(xs, ys, style, marker="o", ms=3, label=rule)
    plt.xlabel("step")
    plt.ylabel("test accuracy")
    plt.title(f"FashionMNIST/MLP — selection rules @ K={args.k:.0%} communication budget")
    plt.legend()
    plt.grid(alpha=0.3)
    png = os.path.join(args.out_dir, f"poc_fashionmnist_k{args.k}{suffix}.png")
    plt.savefig(png, dpi=130, bbox_inches="tight")

    finals = {r: results[r][-1][1] for r in RULES}
    with open(os.path.join(args.out_dir, f"poc_results_k{args.k}{suffix}.json"), "w") as f:
        json.dump({"k": args.k, "steps": args.steps, "final_acc": finals, "curves": results}, f, indent=2)

    print("\n=== FINAL test accuracy @ K={:.0%} ===".format(args.k))
    for r in RULES:
        print(f"   {r:10s}: {finals[r]:.4f}")
    print(f"\n[eval] plot -> {png}")
    comp = {r: finals[r] for r in ("magnitude", "adam_snr", "learned")}
    best = max(comp, key=comp.get)
    print(f"[eval] best compressed rule: {best} ({comp[best]:.4f})  | dense ref {finals['dense']:.4f}")


if __name__ == "__main__":
    main()
