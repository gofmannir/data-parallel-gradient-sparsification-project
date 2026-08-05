"""Enhanced approach-(A/B) donor data collection.

Simulates N data-parallel workers on one device with REAL per-worker data shards
(IID or non-IID Dirichlet), and logs, in deployment-faithful LONG format
(one row per step x sampled-coord x worker):

  deploy-eligible, WORKER-LOCAL (timing-fixed, pre-step moments):
    g_local, abs_g, m, v, sqrt_v, snr, ewma_snr, mag_rank, layer_id, depth_frac
  label source (shared across workers):
    g_agg              -- the aggregated gradient (true update direction)
  teacher signals (shared; LABEL-ONLY, never deploy inputs):
    w_var, w_signagree -- cross-worker disagreement (per-worker noise)
    g_bar, fisher_jj, snr_persample -- per-sample empirical-Fisher SNR (approach A)

See docs/DESIGN_CONSTRAINTS.md. Labels are computed by src/labels.py.

Usage:
    python -m src.donor_collect --config configs/enhanced_fashionmnist.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

# --------------------------------------------------------------------------- #
# Models & data
# --------------------------------------------------------------------------- #


class MLP(nn.Module):
    def __init__(self, in_dim=784, hidden=(256, 128), n_classes=10):
        super().__init__()
        dims = [in_dim, *hidden]
        layers: List[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers += [nn.Linear(dims[-1], n_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


class SmallCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_resnet18_cifar(n_classes=10) -> nn.Module:
    from torchvision.models import resnet18
    m = resnet18(num_classes=n_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def build_vgg11_cifar(n_classes=10) -> nn.Module:
    """VGG-11 + BatchNorm adapted for 32x32 CIFAR. BN is kept so the ONLY architectural
    difference from build_resnet18_cifar is the absence of skip connections — this
    isolates skip-connections as the variable for the landscape/gradient comparison."""
    cfg = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
    layers = []
    in_ch = 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(2))
        else:
            layers += [nn.Conv2d(in_ch, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            in_ch = v
    features = nn.Sequential(*layers)                      # 32x32 -> five 2x2 pools -> 1x1x512
    classifier = nn.Sequential(nn.Flatten(), nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, n_classes))
    return nn.Sequential(features, classifier)


def build_model(name: str, n_classes: int = 10) -> nn.Module:
    if name == "mlp":
        return MLP(n_classes=n_classes)
    if name == "resnet18":
        return build_resnet18_cifar(n_classes)
    if name == "smallcnn":
        return SmallCNN(n_classes)
    if name == "vgg11":
        return build_vgg11_cifar(n_classes)
    raise ValueError(f"unknown model: {name}")


def get_datasets(dataset: str, data_dir: str):
    from torchvision import datasets, transforms
    os.makedirs(data_dir, exist_ok=True)
    if dataset == "fashionmnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
        tr = datasets.FashionMNIST(data_dir, train=True, download=True, transform=tf)
        te = datasets.FashionMNIST(data_dir, train=False, download=True, transform=tf)
    elif dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        tf_tr = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                    transforms.ToTensor(), transforms.Normalize(mean, std)])
        tf_te = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        tr = datasets.CIFAR10(data_dir, train=True, download=True, transform=tf_tr)
        te = datasets.CIFAR10(data_dir, train=False, download=True, transform=tf_te)
    elif dataset == "cifar100":
        mean, std = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
        tf_tr = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                    transforms.ToTensor(), transforms.Normalize(mean, std)])
        tf_te = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        tr = datasets.CIFAR100(data_dir, train=True, download=True, transform=tf_tr)
        te = datasets.CIFAR100(data_dir, train=False, download=True, transform=tf_te)
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    return tr, te


def partition_indices(targets: np.ndarray, n_workers: int, noniid: bool, alpha: float, seed: int):
    """IID = random equal split. Non-IID = per-class Dirichlet(alpha) allocation."""
    rng = np.random.default_rng(seed)
    if not noniid:
        return np.array_split(rng.permutation(len(targets)), n_workers)
    n_classes = int(targets.max()) + 1
    parts: List[List[int]] = [[] for _ in range(n_workers)]
    for c in range(n_classes):
        idx_c = np.where(targets == c)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet([alpha] * n_workers)
        cuts = (np.cumsum(props)[:-1] * len(idx_c)).astype(int)
        for w, chunk in enumerate(np.split(idx_c, cuts)):
            parts[w].extend(chunk.tolist())
    return [np.array(p) for p in parts]


def make_worker_loaders(train_ds, n_workers, micro_bs, noniid, alpha, seed):
    targets = np.asarray(train_ds.targets)
    parts = partition_indices(targets, n_workers, noniid, alpha, seed)
    loaders = [DataLoader(Subset(train_ds, idx), batch_size=micro_bs, shuffle=True, drop_last=True) for idx in parts]
    sizes = [len(p) for p in parts]
    return loaders, sizes


# --------------------------------------------------------------------------- #
# Coordinate sampling + per-worker local moments
# --------------------------------------------------------------------------- #


@dataclass
class CoordinateSampler:
    coord_id: np.ndarray
    layer_id: np.ndarray
    depth_frac: np.ndarray
    per_param: Dict[str, Tuple[torch.Tensor, np.ndarray]]

    @staticmethod
    def build(model, sample_size, seed, device) -> "CoordinateSampler":
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        sizes = [p.numel() for _, p in params]
        total = int(sum(sizes))
        rng = np.random.default_rng(seed)
        S = total if (sample_size in (0, None, "all")) else min(int(sample_size), total)
        flat = np.sort(rng.choice(total, size=S, replace=False)) if S < total else np.arange(total)
        offsets = np.cumsum([0, *sizes])
        layer_of = np.searchsorted(offsets, flat, side="right") - 1
        within = flat - offsets[layer_of]
        per_param: Dict[str, Tuple[torch.Tensor, np.ndarray]] = {}
        layer_id = np.empty(S, np.int16)
        depth_frac = np.empty(S, np.float32)
        denom = max(len(params) - 1, 1)
        for li, (name, _) in enumerate(params):
            mask = layer_of == li
            if not mask.any():
                continue
            dest = np.nonzero(mask)[0].astype(np.int64)
            per_param[name] = (torch.as_tensor(within[mask], dtype=torch.long, device=device), dest)
            layer_id[dest] = li
            depth_frac[dest] = li / denom
        return CoordinateSampler(np.arange(S, dtype=np.int32), layer_id, depth_frac, per_param)

    def __len__(self):
        return len(self.coord_id)


@dataclass
class LocalMoments:
    """Per-worker, DGC-style local Adam moments (each worker, its own grad stream)."""
    b1: float
    b2: float
    m: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    v: List[Dict[str, torch.Tensor]] = field(default_factory=list)

    @staticmethod
    def build(n_workers, named, b1, b2):
        m = [{n: torch.zeros_like(p) for n, p in named.items()} for _ in range(n_workers)]
        v = [{n: torch.zeros_like(p) for n, p in named.items()} for _ in range(n_workers)]
        return LocalMoments(b1, b2, m, v)

    def update(self, worker_grads):
        for w, wg in enumerate(worker_grads):
            for n, g in wg.items():
                self.m[w][n].mul_(self.b1).add_(g, alpha=1 - self.b1)
                self.v[w][n].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)


# --------------------------------------------------------------------------- #
# Per-sample empirical-Fisher SNR teacher (approach A)
# --------------------------------------------------------------------------- #


def per_sample_fisher(model, X, Y, sampler, eps):
    from torch.func import functional_call, grad, vmap
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def lf(p, b, x, y):
        out = functional_call(model, (p, b), (x.unsqueeze(0),))
        return F.cross_entropy(out, y.unsqueeze(0))

    ps = vmap(grad(lf), in_dims=(None, None, 0, 0))(params, buffers, X, Y)
    S = len(sampler)
    g_bar = np.zeros(S, np.float32)
    fisher = np.zeros(S, np.float32)
    for name, (idx, dest) in sampler.per_param.items():
        flat = ps[name].reshape(ps[name].shape[0], -1).index_select(1, idx)  # (B, n)
        g_bar[dest] = flat.mean(0).float().cpu().numpy()
        fisher[dest] = (flat ** 2).mean(0).float().cpu().numpy()
    return g_bar, fisher, (g_bar ** 2) / (fisher + eps)


# --------------------------------------------------------------------------- #
# Feature extraction (long format: N workers x S coords)
# --------------------------------------------------------------------------- #

FEATURE_COLS = [
    "step", "coord_id", "worker_id", "layer_id", "depth_frac",
    "g_local", "abs_g", "m", "v", "sqrt_v", "snr", "ewma_snr", "mag_rank",  # worker-local deploy
    "g_agg",                                                                # label source (shared)
    "w_var", "w_signagree",                                                 # cross-worker teacher
    "g_bar", "fisher_jj", "snr_persample",                                  # per-sample teacher
]


def extract_features(sampler, lm, worker_grads, agg_grads, prior_steps, eps,
                     ewma, ewma_beta, persample):
    N, S = len(worker_grads), len(sampler)
    b1, b2 = lm.b1, lm.b2
    bc1 = 1.0 - b1 ** prior_steps if prior_steps > 0 else 1.0
    bc2 = 1.0 - b2 ** prior_steps if prior_steps > 0 else 1.0
    cols = {c: np.zeros(N * S, np.float32) for c in
            ("g_local", "abs_g", "m", "v", "sqrt_v", "snr", "ewma_snr", "mag_rank",
             "g_agg", "w_var", "w_signagree", "g_bar", "fisher_jj", "snr_persample")}
    worker_id = np.zeros(N * S, np.float32)
    coord_id = np.zeros(N * S, np.float32)
    layer_id = np.zeros(N * S, np.float32)
    depth = np.zeros(N * S, np.float32)

    # shared (per-coord) arrays
    g_agg_s = np.zeros(S, np.float32)
    w_var_s = np.zeros(S, np.float32)
    w_sign_s = np.zeros(S, np.float32)
    for name, (idx, dest) in sampler.per_param.items():
        g_agg_s[dest] = agg_grads[name].reshape(-1).index_select(0, idx).float().cpu().numpy()
        ws = np.stack([wg[name].reshape(-1).index_select(0, idx).float().cpu().numpy() for wg in worker_grads])
        w_var_s[dest] = ws.var(axis=0)
        w_sign_s[dest] = np.abs(np.sign(ws).mean(axis=0))
    gbar_s, fish_s, snrps_s = persample if persample is not None else (
        np.full(S, np.nan, np.float32), np.full(S, np.nan, np.float32), np.full(S, np.nan, np.float32))

    for w in range(N):
        sl = slice(w * S, (w + 1) * S)
        worker_id[sl] = w
        coord_id[sl] = sampler.coord_id
        layer_id[sl] = sampler.layer_id
        depth[sl] = sampler.depth_frac
        gl = np.zeros(S, np.float32)
        m_s = np.zeros(S, np.float32)
        v_s = np.zeros(S, np.float32)
        rank_s = np.zeros(S, np.float32)
        for name, (idx, dest) in sampler.per_param.items():
            gl[dest] = worker_grads[w][name].reshape(-1).index_select(0, idx).float().cpu().numpy()
            m_s[dest] = lm.m[w][name].reshape(-1).index_select(0, idx).float().cpu().numpy() / bc1
            v_s[dest] = lm.v[w][name].reshape(-1).index_select(0, idx).float().cpu().numpy() / bc2
            ag = np.abs(gl[dest])
            rank_s[dest] = np.argsort(np.argsort(ag)).astype(np.float32) / max(len(ag) - 1, 1)
        sqrt_v = np.sqrt(np.maximum(v_s, 0.0))
        snr = np.abs(m_s) / (sqrt_v + eps)
        ewma[w] = ewma_beta * ewma[w] + (1 - ewma_beta) * snr
        cols["g_local"][sl] = gl
        cols["abs_g"][sl] = np.abs(gl)
        cols["m"][sl] = m_s
        cols["v"][sl] = v_s
        cols["sqrt_v"][sl] = sqrt_v
        cols["snr"][sl] = snr
        cols["ewma_snr"][sl] = ewma[w]
        cols["mag_rank"][sl] = rank_s
        cols["g_agg"][sl] = g_agg_s
        cols["w_var"][sl] = w_var_s
        cols["w_signagree"][sl] = w_sign_s
        cols["g_bar"][sl] = gbar_s
        cols["fisher_jj"][sl] = fish_s
        cols["snr_persample"][sl] = snrps_s

    cols["coord_id"] = coord_id
    cols["worker_id"] = worker_id
    cols["layer_id"] = layer_id
    cols["depth_frac"] = depth
    return cols


# --------------------------------------------------------------------------- #
# Logger / utils
# --------------------------------------------------------------------------- #


class ShardLogger:
    def __init__(self, out_dir, shard_rows):
        self.out_dir, self.shard_rows = out_dir, shard_rows
        os.makedirs(out_dir, exist_ok=True)
        self._buf, self._n, self._shard = [], 0, 0

    def add(self, step, arrays):
        n = len(arrays["g_local"])
        rec = dict(arrays)
        rec["step"] = np.full(n, step, np.float32)
        self._buf.append(rec)
        self._n += n
        if self._n >= self.shard_rows:
            self.flush()

    def flush(self):
        if not self._buf:
            return
        cols = {c: np.concatenate([b[c] for b in self._buf]) for c in FEATURE_COLS}
        pq.write_table(pa.table({c: pa.array(cols[c]) for c in FEATURE_COLS}),
                       os.path.join(self.out_dir, f"shard_{self._shard:05d}.parquet"), compression="zstd")
        self._buf, self._n = [], 0
        self._shard += 1

    def close(self):
        self.flush()


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    c = t = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        c += (model(x).argmax(1) == y).sum().item()
        t += y.numel()
    model.train()
    return c / max(t, 1)


def run(cfg):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = pick_device(cfg["device"])
    N = cfg["num_workers_sim"]
    noniid = cfg.get("noniid", {}).get("enabled", False)
    alpha = cfg.get("noniid", {}).get("alpha", 0.5)
    ps_cfg = cfg.get("per_sample", {})
    ps_enabled = ps_cfg.get("enabled", False)
    ps_every = ps_cfg.get("every", 25)
    print(f"[donor] device={device}  workers={N}  noniid={noniid}(alpha={alpha})  per_sample={ps_enabled}")

    n_classes = 100 if cfg["dataset"] == "cifar100" else 10
    model = build_model(cfg["model"], n_classes).to(device)
    train_ds, test_ds = get_datasets(cfg["dataset"], cfg["data_dir"])
    micro_bs = cfg["batch_size"] // N
    worker_loaders, sizes = make_worker_loaders(train_ds, N, micro_bs, noniid, alpha, cfg["seed"])
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    print(f"[donor] worker shard sizes: {sizes}")

    oc = cfg["optimizer"]
    optimizer = torch.optim.Adam(model.parameters(), lr=oc["lr"], betas=tuple(oc["betas"]), eps=float(oc["eps"]))
    b1, b2 = oc["betas"]
    eps = float(oc["eps"])
    named = dict(model.named_parameters())

    sampler = CoordinateSampler.build(model, cfg["coords"]["sample_size"], cfg["coords"]["sample_seed"], device)
    lm = LocalMoments.build(N, named, b1, b2)
    ewma = np.zeros((N, len(sampler)), np.float32)
    print(f"[donor] sampled {len(sampler)} coords across {len(sampler.per_param)} params -> long rows/step = {N*len(sampler)}")

    logger = ShardLogger(cfg["logging"]["out_dir"], cfg["logging"]["shard_rows"])
    log_every = cfg["log_every"]
    ewma_beta = cfg["features"]["ewma_beta"]
    steps_per_epoch = min(len(l) for l in worker_loaders)
    max_steps = cfg.get("max_steps") or cfg["epochs"] * steps_per_epoch

    iters = [iter(l) for l in worker_loaders]
    ps_ok = ps_enabled
    gstep = 0
    loss_records = []
    model.train()
    while gstep < max_steps:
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
        worker_losses = []
        for w in range(N):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xs[w]), ys[w])
            loss.backward()
            worker_losses.append(float(loss.item()))
            worker_grads.append({n: p.grad.detach().clone() for n, p in named.items() if p.grad is not None})
        agg = {n: torch.stack([wg[n] for wg in worker_grads], 0).mean(0) for n in worker_grads[0]}

        do_log = (gstep + 1) % log_every == 0
        feats = None
        if do_log:
            persample = None
            if ps_ok and gstep % ps_every == 0:
                try:
                    persample = per_sample_fisher(model, torch.cat(xs), torch.cat(ys), sampler, eps)
                except Exception as e:  # MPS/vmap may not support it; degrade gracefully
                    print(f"[donor] WARN per-sample disabled ({type(e).__name__}: {e})")
                    ps_ok = False
            feats = extract_features(sampler, lm, worker_grads, agg, gstep, eps, ewma, ewma_beta, persample)

        lm.update(worker_grads)            # update LOCAL moments AFTER reading them (causal)
        for n, p in named.items():
            p.grad = agg[n]
        optimizer.step()
        gstep += 1

        rec = {"step": gstep, "train_loss": float(np.mean(worker_losses)), "test_acc": float("nan")}
        for w, lv in enumerate(worker_losses):
            rec[f"loss_w{w}"] = lv
        if gstep % cfg["eval_every"] == 0:
            acc = evaluate(model, test_loader, device)
            rec["test_acc"] = acc
            print(f"[donor] step {gstep:6d}  train_loss {rec['train_loss']:.4f}  test_acc {acc:.4f}")
        loss_records.append(rec)

        if feats is not None:
            logger.add(gstep, feats)

    logger.close()
    lcols = ["step", "train_loss", "test_acc"] + [f"loss_w{w}" for w in range(N)]
    ltab = {c: np.array([r.get(c, float("nan")) for r in loss_records],
                        dtype=(np.int32 if c == "step" else np.float32)) for c in lcols}
    pq.write_table(pa.table(ltab), os.path.join(cfg["logging"]["out_dir"], "losses.parquet"), compression="zstd")
    manifest = {
        "model": cfg["model"], "dataset": cfg["dataset"], "n_classes": n_classes,
        "n_workers": N, "noniid": noniid, "alpha": alpha,
        "steps": gstep, "log_every": log_every, "coord_sample_size": len(sampler),
        "logged_steps": gstep // log_every, "rows": (gstep // log_every) * len(sampler) * N,
        "feature_cols": FEATURE_COLS, "shard_rows": cfg["logging"]["shard_rows"],
    }
    with open(os.path.join(cfg["logging"]["out_dir"], "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[donor] done: {gstep} steps, manifest written -> {cfg['logging']['out_dir']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run(cfg)


if __name__ == "__main__":
    main()
