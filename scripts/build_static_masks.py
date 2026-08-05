"""E3/E4: build STATIC coordinate masks from a short dense PROFILING run.

Why profiling and not the 1.44B collected rows: the collection sampled only 16k of the
11.17M coordinates, so full-coordinate masks cannot come from it. The collected data
established the HYPOTHESIS (bimodal per-weight activity: a dead spike + an active
lobe); this script measures per-coordinate activity for ALL coordinates with a cheap
dense profiling prefix (default 1k steps), then freezes quartile masks:

  static_dormant_qXX.npz -- bottom XX% by activity (predicted droppable)
  static_active_qXX.npz  -- top XX% by activity (predicted costly)
  static_random_qXX.npz  -- seeded random XX% (control)

Activity = per-coordinate std of the AGGREGATE gradient over the profiling steps
(Welford). RNG ORDER MIRRORS src/masked_train.py exactly (seed -> datasets -> loaders
-> test loader -> model) so the profiled network has the SAME INIT as the masked runs
that follow -- required for per-weight "roles" to be meaningful.

    python scripts/build_static_masks.py --model resnet18 --dataset cifar10 \
        --steps 1000 --frac 0.25 --out masks
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.donor_collect import build_model, get_datasets, make_worker_loaders, pick_device  # noqa: E402
from src.masked_train import flat_grad  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "vgg11", "tinygpt"])
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "shakespeare"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--iid", action="store_true")
    ap.add_argument("--out", default="masks")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # --- RNG order mirrors masked_train.main() exactly (same init as the masked runs) ---
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device("auto")
    N = args.workers
    is_lm = args.dataset == "shakespeare"
    if is_lm:
        from src.lm_task import TinyGPT, ShakespeareData
        lm = ShakespeareData("data/datasets", N, device)
        model = TinyGPT(lm.vocab_size).to(device)
        loaders = None
    else:
        train_ds, _test_ds = get_datasets(args.dataset, "data/datasets")
        loaders, _ = make_worker_loaders(train_ds, N, args.batch_size // N, not args.iid, args.alpha, args.seed)
        # kept purely to MIRROR masked_train.main()'s construction order (DataLoader
        # construction consumes no RNG today, but the mirror keeps init parity robust)
        _ = DataLoader(_test_ds, batch_size=512, shuffle=False)
        n_classes = {"cifar10": 10, "cifar100": 100}[args.dataset]
        model = build_model(args.model, n_classes).to(device)

    params = [p for _, p in model.named_parameters() if p.requires_grad]
    P = int(sum(p.numel() for p in params))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    print(f"[static] profiling {args.model}/{args.dataset} P={P:,} for {args.steps} dense steps on {device}")

    # Welford accumulators over the aggregate gradient
    mean = torch.zeros(P, device=device)
    m2 = torch.zeros(P, device=device)
    iters = [iter(l) for l in loaders] if loaders else None
    for step in range(args.steps):
        agg = torch.zeros(P, device=device)
        for w in range(N):
            optimizer.zero_grad(set_to_none=True)
            if is_lm:
                x, y = lm.get_batch(w, args.batch_size // N)
                out = model(x)
                loss = F.cross_entropy(out.view(-1, out.size(-1)), y.view(-1))
            else:
                try:
                    x, y = next(iters[w])
                except StopIteration:
                    iters[w] = iter(loaders[w])
                    x, y = next(iters[w])
                loss = F.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            agg += flat_grad(params)
        agg /= N
        # Welford update
        delta = agg - mean
        mean += delta / (step + 1)
        m2 += delta * (agg - mean)
        # dense optimizer step (profiling run trains normally)
        offs = 0
        for p in params:
            n = p.numel()
            p.grad = agg[offs:offs + n].view_as(p)
            offs += n
        optimizer.step()
        if (step + 1) % 200 == 0:
            print(f"[static] step {step + 1}/{args.steps}", flush=True)

    activity = (m2 / max(args.steps - 1, 1)).clamp_min(0).sqrt().cpu()
    k = max(int(args.frac * P), 1)
    order = torch.argsort(activity)                 # ascending: dormant first
    tag = f"q{int(args.frac * 100)}"
    qs = np.quantile(activity.numpy(), [0.0, 0.25, 0.5, 0.75, 1.0])

    def save(name, idx):
        mask = np.zeros(P, dtype=bool)
        mask[idx.numpy()] = True
        path = os.path.join(args.out, f"static_{name}_{tag}.npz")
        np.savez(path, mask=mask, frac=args.frac, activity_quantiles=qs,
                 model=args.model, dataset=args.dataset, seed=args.seed,
                 profile_steps=args.steps, P=P)   # provenance: asserted at load time
        print(f"[static] wrote {path} ({mask.sum():,} coords)")

    save("dormant", order[:k])
    save("active", order[-k:])
    save("random", torch.randperm(P)[:k])
    print(f"[static] activity quantiles (0/25/50/75/100%): {np.array2string(qs, precision=3)}")


if __name__ == "__main__":
    main()
