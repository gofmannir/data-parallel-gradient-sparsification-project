"""Loss landscape -- "see the field" (instructor EDA ask #1b, Li et al. 2018).

A gradient is the slope of the loss surface; this draws that surface. We can't see
loss over millions of weights, so we pick 2 directions in weight space, sweep them,
and plot loss as a 2D contour + 3D surface. Two views (both from Li et al. 2018):

  (A) Filter-normalized RANDOM directions around the trained minimum -- the canonical
      "loss landscape". Filter normalization removes the scale-invariance artifact that
      makes naive random-direction plots misleadingly flat.
  (B) PCA-of-trajectory directions with the TRAINING PATH overlaid -- the optimizer
      descending the field (the 2 directions that capture most of the checkpoint motion).

Needs trained weights, which the gradient collector never saved -> this trains a fresh
model with periodic checkpoints, then computes both surfaces. Self-contained, CPU/MPS/CUDA.

    python -m src.loss_landscape --model resnet18 --dataset cifar10 --steps 4000
"""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.donor_collect import build_model, get_datasets, pick_device

N_CLASSES = {"cifar10": 10, "cifar100": 100, "fashionmnist": 10}


# --------------------------------------------------------------------------- #
# Train with periodic checkpoints
# --------------------------------------------------------------------------- #
def train_with_checkpoints(model, train_ds, device, steps, batch_size, lr, ckpt_every):
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    model.train()
    ckpts, loss_curve = [], []
    ema = None
    it = iter(loader)
    for step in range(steps + 1):
        if step % ckpt_every == 0:
            ckpts.append(torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu().float())
        if step == steps:
            break
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader); x, y = next(it)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward(); opt.step()
        lv = float(loss.item())
        ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        loss_curve.append(ema)
        if step % 200 == 0:
            print(f"  step {step:5d}  loss {lv:.3f}  ema {ema:.3f}", flush=True)
    return ckpts, loss_curve


# --------------------------------------------------------------------------- #
# Direction construction
# --------------------------------------------------------------------------- #
def filter_normalized_dir(params):
    """Random direction, filter-normalized per output unit (Li et al. 2018).
    Weight tensors (dim>=2): ||d_filter|| := ||theta_filter||. Biases/BN (dim<2): zeroed."""
    dirs = []
    for p in params:
        d = torch.randn_like(p)
        if p.dim() >= 2:
            pn = p.detach().flatten(1).norm(dim=1)
            dn = d.flatten(1).norm(dim=1)
            scale = (pn / (dn + 1e-10)).view(-1, *([1] * (p.dim() - 1)))
            d = d * scale
        else:
            d.zero_()
        dirs.append(d.detach())
    return dirs


def trajectory_dirs(ckpts, params):
    """Top-2 PCA directions of the checkpoint trajectory + projected path coords.
    Gram-matrix trick avoids SVD over the full parameter dimension."""
    W = torch.stack(ckpts, 0)               # [T, P] cpu float32
    wT = W[-1]
    D = W - wT                              # deltas to the final point
    G = D @ D.t()                           # [T, T]
    evals, evecs = torch.linalg.eigh(G)     # ascending
    raw = []
    for k in (-1, -2):
        v = evecs[:, k]
        dir_flat = D.t() @ v
        dir_flat = dir_flat / (dir_flat.norm() + 1e-12)
        raw.append(dir_flat)
    coords = torch.stack([D @ raw[0], D @ raw[1]], 1).numpy()   # [T, 2] path in the plane
    var_explained = (evals[-2:].flip(0) / evals.clamp(min=0).sum()).numpy()
    # reshape flat directions into the per-parameter structure
    shapes = [p.shape for p in params]
    numels = [p.numel() for p in params]
    def unflatten(flat):
        out, off = [], 0
        for sh, n in zip(shapes, numels):
            out.append(flat[off:off + n].view(sh).clone()); off += n
        return out
    return unflatten(raw[0]), unflatten(raw[1]), coords, var_explained


# --------------------------------------------------------------------------- #
# Loss surface evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def make_eval_batch(train_ds, n_images, device):
    idx = np.linspace(0, len(train_ds) - 1, n_images).astype(int)
    xs = torch.stack([train_ds[i][0] for i in idx]).to(device)
    ys = torch.tensor([train_ds[i][1] for i in idx], device=device)
    return xs, ys


@torch.no_grad()
def grid_losses(model, params, theta0, d1, d2, xs, ys, axis1, axis2, eval_bs):
    """Loss at theta0 + a*d1 + b*d2 over the (axis1 x axis2) grid. d1/d2 device tensors."""
    Z = np.empty((len(axis2), len(axis1)), np.float32)
    model.eval()
    for j, b in enumerate(axis2):
        for i, a in enumerate(axis1):
            for p, t0, e1, e2 in zip(params, theta0, d1, d2):
                p.copy_(t0 + float(a) * e1 + float(b) * e2)
            tot = nb = 0.0
            for s in range(0, len(xs), eval_bs):
                lo = F.cross_entropy(model(xs[s:s + eval_bs]), ys[s:s + eval_bs])
                tot += float(lo.item()); nb += 1
            Z[j, i] = tot / nb
    return Z


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def build_report(out, tag, A1, ZA, traj_axes, ZB, path_xy, var_exp, loss_curve, meta):
    os.makedirs(os.path.join(out, "landscape"), exist_ok=True)
    pdf_path = os.path.join(out, "loss_landscape_report.pdf")
    A1g, A2g = np.meshgrid(A1, A1)
    B1, B2 = traj_axes
    B1g, B2g = np.meshgrid(B1, B2)

    def savef(fig, name):
        fig.savefig(os.path.join(out, "landscape", name + ".png"), dpi=130, bbox_inches="tight")

    with PdfPages(pdf_path) as pdf:
        # intro
        fig = plt.figure(figsize=(11, 8.5)); plt.axis("off")
        fig.text(0.5, 0.80, "Loss landscape -- \"see the field\"", fontsize=22, fontweight="bold", ha="center")
        fig.text(0.06, 0.66, (
            f"Model: {meta['model']} / {meta['dataset']}   |   trained {meta['steps']} steps (Adam lr {meta['lr']})\n"
            f"final train-loss ~{loss_curve[-1]:.3f}   |   {meta['nparams']:,} parameters   |   {meta['ckpts']} checkpoints\n\n"
            "WHY THIS PLOT (instructor ask #1b, Li et al. 2018 'Visualizing the Loss Landscape'):\n"
            "  The loss is a surface over millions of weights -- we cannot see it directly. We pick 2\n"
            "  directions in weight space, sweep along them, and plot the loss -> a 2D contour / 3D\n"
            "  surface (hills and valleys). A GRADIENT IS THE SLOPE OF THIS SURFACE (negative gradient\n"
            "  = steepest downhill), so this is the geometry every gradient in our dataset lives on.\n\n"
            "TWO VIEWS:\n"
            "  (A) Filter-normalized RANDOM directions around the trained model -> the canonical\n"
            "      landscape. Filter normalization rescales each direction per-filter to the weight's\n"
            "      own norm, removing the scale-invariance that otherwise makes the surface look flat.\n"
            "  (B) PCA-of-trajectory directions -> the 2 directions capturing most of the optimizer's\n"
            "      motion; the TRAINING PATH is overlaid, showing it descend into the basin."),
            fontsize=10.5, va="top", family="monospace")
        pdf.savefig(fig); plt.close(fig)

        # (A) 3D surface + 2D contour
        fig = plt.figure(figsize=(13, 5.2)); fig.suptitle("(A) Loss landscape around the trained minimum -- filter-normalized random directions", fontsize=12, fontweight="bold")
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        ax.plot_surface(A1g, A2g, ZA, cmap="viridis", linewidth=0, antialiased=True, alpha=0.95)
        ax.scatter([0], [0], [ZA[len(A1) // 2, len(A1) // 2]], color="red", s=40)
        ax.set_xlabel("direction 1"); ax.set_ylabel("direction 2"); ax.set_zlabel("loss"); ax.set_title("3D surface (red = trained model)")
        ax2 = fig.add_subplot(1, 2, 2)
        cf = ax2.contourf(A1g, A2g, ZA, levels=30, cmap="viridis")
        ax2.contour(A1g, A2g, ZA, levels=15, colors="k", linewidths=0.3, alpha=0.5)
        ax2.plot(0, 0, "r*", ms=15); fig.colorbar(cf, ax=ax2, label="loss")
        ax2.set_xlabel("direction 1"); ax2.set_ylabel("direction 2"); ax2.set_title("2D contour (red star = trained model)")
        fig.tight_layout(rect=[0, 0, 1, 0.94]); savef(fig, "A_random_surface"); pdf.savefig(fig); plt.close(fig)

        # (B) trajectory
        fig = plt.figure(figsize=(13, 5.2)); fig.suptitle("(B) Training path on the loss surface -- PCA-of-trajectory directions", fontsize=12, fontweight="bold")
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        ax.plot_surface(B1g, B2g, ZB, cmap="cividis", linewidth=0, antialiased=True, alpha=0.9)
        ax.set_xlabel("PC1 of path"); ax.set_ylabel("PC2 of path"); ax.set_zlabel("loss"); ax.set_title("3D surface in the trajectory plane")
        ax2 = fig.add_subplot(1, 2, 2)
        cf = ax2.contourf(B1g, B2g, ZB, levels=30, cmap="cividis")
        ax2.contour(B1g, B2g, ZB, levels=15, colors="k", linewidths=0.3, alpha=0.4)
        ax2.plot(path_xy[:, 0], path_xy[:, 1], "-o", color="red", ms=3, lw=1.3, label="training path")
        ax2.plot(path_xy[0, 0], path_xy[0, 1], "ws", ms=9, mec="red", label="start")
        ax2.plot(path_xy[-1, 0], path_xy[-1, 1], "r*", ms=15, label="end (trained)")
        fig.colorbar(cf, ax=ax2, label="loss"); ax2.legend(fontsize=8, loc="best")
        ax2.set_xlabel(f"PC1 of path ({var_exp[0]*100:.0f}% of motion)")
        ax2.set_ylabel(f"PC2 of path ({var_exp[1]*100:.0f}% of motion)")
        ax2.set_title("contour + training path (start -> end)")
        fig.tight_layout(rect=[0, 0, 1, 0.94]); savef(fig, "B_trajectory"); pdf.savefig(fig); plt.close(fig)

        # loss curve
        fig = plt.figure(figsize=(9, 4.2)); ax = fig.add_subplot(1, 1, 1)
        ax.plot(loss_curve, color="tab:blue"); ax.set_yscale("log")
        ax.set_xlabel("step"); ax.set_ylabel("train loss (EMA)"); ax.set_title("Training loss curve (the descent drawn on the field above)")
        ax.grid(alpha=0.3); fig.tight_layout(); savef(fig, "loss_curve"); pdf.savefig(fig); plt.close(fig)

    print("wrote", pdf_path)
    return pdf_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--data-dir", default="data/datasets")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grid", type=int, default=25)
    ap.add_argument("--span", type=float, default=1.0)
    ap.add_argument("--eval-images", type=int, default=2048)
    ap.add_argument("--eval-bs", type=int, default=512)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = pick_device(args.device)
    nc = N_CLASSES[args.dataset]
    print(f"device={device}  model={args.model}  dataset={args.dataset}")
    train_ds, _ = get_datasets(args.dataset, args.data_dir)
    model = build_model(args.model, nc).to(device)

    print("training with checkpoints ...")
    ckpts, loss_curve = train_with_checkpoints(model, train_ds, device, args.steps, args.batch_size, args.lr, args.ckpt_every)
    params = [p for p in model.parameters() if p.requires_grad]
    theta0 = [p.detach().clone() for p in params]
    nparams = int(sum(p.numel() for p in params))

    print("building eval batch + directions ...")
    xs, ys = make_eval_batch(train_ds, args.eval_images, device)
    d1 = filter_normalized_dir(params); d2 = filter_normalized_dir(params)
    axisA = np.linspace(-args.span, args.span, args.grid)

    print(f"sweeping (A) random-direction grid {args.grid}x{args.grid} ...")
    ZA = grid_losses(model, params, theta0, d1, d2, xs, ys, axisA, axisA, args.eval_bs)

    print("computing trajectory directions ...")
    td1, td2, path_xy, var_exp = trajectory_dirs(ckpts, params)
    td1 = [t.to(device) for t in td1]; td2 = [t.to(device) for t in td2]
    m1 = float(np.abs(path_xy[:, 0]).max()) * 1.3 + 1e-6
    m2 = float(np.abs(path_xy[:, 1]).max()) * 1.3 + 1e-6
    axB1 = np.linspace(-m1, m1, args.grid); axB2 = np.linspace(-m2, m2, args.grid)

    print(f"sweeping (B) trajectory-plane grid {args.grid}x{args.grid} ...")
    ZB = grid_losses(model, params, theta0, td1, td2, xs, ys, axB1, axB2, args.eval_bs)
    # restore trained weights (we perturbed them in-place during sweeps)
    with torch.no_grad():
        for p, t0 in zip(params, theta0):
            p.copy_(t0)

    meta = {"model": args.model, "dataset": args.dataset, "steps": args.steps,
            "lr": args.lr, "nparams": nparams, "ckpts": len(ckpts)}
    build_report(args.out, args.model, axisA, ZA, (axB1, axB2), ZB, path_xy, var_exp, loss_curve, meta)


if __name__ == "__main__":
    main()
