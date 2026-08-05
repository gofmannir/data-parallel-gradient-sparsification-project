"""Builds notebooks/collection_demo.ipynb (self-contained, Colab-ready).

Run: python scripts/build_collection_notebook.py
Then optionally execute with nbconvert to embed outputs.
"""
import json, os

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md(r'''# Gradient-Collection Demo — what the donor run logs

This notebook demonstrates the **data-collection** stage of our communication-efficient
data-parallel project. We train a real model and, while it trains, log the per-coordinate
gradient "characteristics" that will later be used to train a meta-model (the *judge*) that
decides which gradients to send during all-reduce.

**Focus of this notebook:** *what* is collected, *how the worker simulation works*, and the
*knobs that control the collection rate*. It is self-contained — run it top-to-bottom in Colab.

### Real vs simulated (important for interpreting everything below)
- **Real:** a genuine model + dataset + Adam optimizer + real gradients training run.
- **Simulated on one machine:** the *data-parallelism* — `N` workers = the batch split `N` ways,
  and "all-reduce" = an in-memory mean. Non-IID heterogeneity is simulated by giving each
  worker a class-skewed slice. No real network/cluster; we study *which* coordinates would be
  sent at a matched budget, not wall-clock network time.''')

md(r'''## 0. Setup
Colab already has `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`. If running elsewhere,
uncomment the install line.''')
code(r'''# !pip install -q torch torchvision pandas matplotlib numpy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
print("torch", torch.__version__)''')

md(r'''## 1. Configuration — the knobs that control the collection

These are the parameters you tune to control **how much** is collected and **what** is collected.
The three that drive the data *rate* are `log_every`, `coord_sample_size`, and `n_workers`.''')
code(r'''CONFIG = dict(
    seed=0,
    # ---- worker simulation ----
    n_workers=4,          # # simulated data-parallel workers (batch split this many ways)
    noniid=True,          # True = each worker sees a class-skewed slice; False = IID
    alpha=0.3,            # Dirichlet concentration: LOWER = more non-IID (more skew)
    batch_size=128,       # global batch; each worker gets batch_size // n_workers
    # ---- collection RATE knobs ----
    max_steps=400,        # how many optimizer steps to train + log (demo size)
    log_every=5,          # COLLECTION CADENCE: log every N steps (higher = LESS data)
    coord_sample_size=500,# how many weights to track (higher = MORE data / finer coverage)
    # ---- features / labels ----
    ewma_beta=0.9,        # smoothing for the EWMA-SNR feature
    per_sample_every=20,  # approach-A Fisher teacher every N logged steps (0 = OFF; expensive)
    label_window=20,      # forward window W for the redundancy label
    lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
)

logged_steps = CONFIG["max_steps"] // CONFIG["log_every"]
rows_est = logged_steps * CONFIG["coord_sample_size"] * CONFIG["n_workers"]
print(f"collection cadence: log every {CONFIG['log_every']} steps -> {logged_steps} logged steps")
print(f"estimated rows = {logged_steps} logged-steps x {CONFIG['coord_sample_size']} coords "
      f"x {CONFIG['n_workers']} workers = {rows_est:,}")
print("--> raise coord_sample_size or lower log_every to collect MORE; do the opposite for LESS.")

torch.manual_seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"])
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)''')

md(r'''## 2. Model & dataset (the real training)
A small MLP on FashionMNIST — fast enough to run live in Colab. (The full project also uses
ResNet-18/CIFAR-10; the collection code is identical, only bigger.)''')
code(r'''class MLP(nn.Module):
    def __init__(self, in_dim=784, hidden=(256, 128), n_classes=10):
        super().__init__()
        dims = [in_dim, *hidden]; layers = []
        for a, b in zip(dims[:-1], dims[1:]): layers += [nn.Linear(a, b), nn.ReLU()]
        layers += [nn.Linear(dims[-1], n_classes)]; self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x.flatten(1))

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
train_ds = datasets.FashionMNIST("./data", train=True,  download=True, transform=tf)
test_ds  = datasets.FashionMNIST("./data", train=False, download=True, transform=tf)
test_loader = DataLoader(test_ds, batch_size=512)
model = MLP().to(device)
print(f"model params: {sum(p.numel() for p in model.parameters()):,}")''')

md(r'''## 3. The worker simulation (non-IID data-parallel on one device)
We split the dataset across `n_workers` virtual workers. With `noniid=True`, each worker gets a
**class-skewed** slice via a Dirichlet(`alpha`) split — this mimics real federated/heterogeneous
data. The bar chart shows how skewed each worker's data is.''')
code(r'''def partition_indices(targets, n_workers, noniid, alpha, seed):
    rng = np.random.default_rng(seed); targets = np.asarray(targets)
    if not noniid:
        return np.array_split(rng.permutation(len(targets)), n_workers)
    n_classes = int(targets.max()) + 1; parts = [[] for _ in range(n_workers)]
    for c in range(n_classes):
        idx = np.where(targets == c)[0]; rng.shuffle(idx)
        props = rng.dirichlet([alpha] * n_workers)
        cuts = (np.cumsum(props)[:-1] * len(idx)).astype(int)
        for w, ch in enumerate(np.split(idx, cuts)): parts[w] += ch.tolist()
    return [np.array(p) for p in parts]

micro_bs = CONFIG["batch_size"] // CONFIG["n_workers"]
parts = partition_indices(train_ds.targets, CONFIG["n_workers"], CONFIG["noniid"], CONFIG["alpha"], CONFIG["seed"])
worker_loaders = [DataLoader(Subset(train_ds, idx), batch_size=micro_bs, shuffle=True, drop_last=True) for idx in parts]
print("worker shard sizes:", [len(p) for p in parts])

t = np.asarray(train_ds.targets); counts = np.zeros((CONFIG["n_workers"], 10))
for w, idx in enumerate(parts):
    for c in range(10): counts[w, c] = (t[idx] == c).sum()
plt.figure(figsize=(7, 3)); bottom = np.zeros(CONFIG["n_workers"])
for c in range(10):
    plt.bar(range(CONFIG["n_workers"]), counts[:, c], bottom=bottom, label=str(c)); bottom += counts[:, c]
plt.xlabel("worker"); plt.ylabel("# samples"); plt.title("Class distribution per worker (non-IID skew)")
plt.legend(ncol=10, fontsize=6, title="class", bbox_to_anchor=(1, 1)); plt.tight_layout(); plt.show()''')

md(r'''## 4. Coordinate sampling
A real model has millions of weights — logging *every* one each step is terabytes. So we track a
fixed random **sample** of weights (`coord_sample_size`). Each tracked weight keeps a stable
`coord_id` so we can follow its trajectory over time.''')
code(r'''params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
sizes = [p.numel() for _, p in params]; total = sum(sizes); L = len(params)
rng = np.random.default_rng(CONFIG["seed"]); S = min(CONFIG["coord_sample_size"], total)
flat = np.sort(rng.choice(total, size=S, replace=False))
offsets = np.cumsum([0, *sizes]); layer_of = np.searchsorted(offsets, flat, side="right") - 1
within = flat - offsets[layer_of]
per_param = {}; layer_id = np.empty(S, int); depth = np.empty(S, np.float32)
for li, (name, _) in enumerate(params):
    mask = layer_of == li
    if not mask.any(): continue
    dest = np.nonzero(mask)[0]
    per_param[name] = (torch.as_tensor(within[mask], dtype=torch.long, device=device), dest)
    layer_id[dest] = li; depth[dest] = li / max(L - 1, 1)
print(f"tracking {S} of {total:,} weights across {len(per_param)} layers")''')

md(r'''## 5. The collection loop — what happens each step

For every step:
1. each worker computes its **local** gradient on its own (non-IID) micro-batch;
2. we average them → the **aggregate** gradient (the in-memory "all-reduce");
3. **before** the optimizer updates, we read each worker's features (the *timing fix*: the
   moments reflect the **previous** step — what a worker actually holds *before* communicating);
4. (optionally) compute the per-sample Fisher teacher;
5. update the workers' local Adam moments, then take the global optimizer step.

Every `log_every` steps we append one row **per tracked weight per worker** (long format).''')
code(r'''opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], betas=CONFIG["betas"], eps=CONFIG["eps"])
b1, b2 = CONFIG["betas"]; eps = CONFIG["eps"]; ewma_beta = CONFIG["ewma_beta"]; N = CONFIG["n_workers"]
named = dict(model.named_parameters())
m_loc = [{n: torch.zeros_like(p) for n, p in named.items()} for _ in range(N)]   # per-worker LOCAL Adam moments
v_loc = [{n: torch.zeros_like(p) for n, p in named.items()} for _ in range(N)]
ewma = np.zeros((N, S), np.float32)

def per_sample_fisher(X, Y):
    from torch.func import functional_call, grad, vmap
    p_ = {k: v.detach() for k, v in model.named_parameters()}; b_ = {k: v.detach() for k, v in model.named_buffers()}
    def lf(p, b, x, y): return F.cross_entropy(functional_call(model, (p, b), (x.unsqueeze(0),)), y.unsqueeze(0))
    ps = vmap(grad(lf), in_dims=(None, None, 0, 0))(p_, b_, X, Y)
    gbar = np.zeros(S, np.float32); fish = np.zeros(S, np.float32)
    for name, (idx, dest) in per_param.items():
        fl = ps[name].reshape(ps[name].shape[0], -1).index_select(1, idx)
        gbar[dest] = fl.mean(0).float().cpu().numpy(); fish[dest] = (fl ** 2).mean(0).float().cpu().numpy()
    return gbar, fish, (gbar ** 2) / (fish + eps)

rows = []; iters = [iter(l) for l in worker_loaders]; ps_ok = CONFIG["per_sample_every"] > 0
model.train()
for step in range(CONFIG["max_steps"]):
    xs, ys = [], []
    for w in range(N):
        try: xb, yb = next(iters[w])
        except StopIteration: iters[w] = iter(worker_loaders[w]); xb, yb = next(iters[w])
        xs.append(xb.to(device)); ys.append(yb.to(device))
    wgrads = []
    for w in range(N):
        opt.zero_grad(set_to_none=True); F.cross_entropy(model(xs[w]), ys[w]).backward()
        wgrads.append({n: p.grad.detach().clone() for n, p in named.items() if p.grad is not None})
    agg = {n: torch.stack([wg[n] for wg in wgrads], 0).mean(0) for n in wgrads[0]}

    if (step + 1) % CONFIG["log_every"] == 0:
        ps = None
        if ps_ok and (step // CONFIG["log_every"]) % CONFIG["per_sample_every"] == 0:
            try: ps = per_sample_fisher(torch.cat(xs), torch.cat(ys))
            except Exception as e: print("per-sample teacher disabled:", e); ps_ok = False
        prior = step; bc1 = 1 - b1 ** prior if prior > 0 else 1.0; bc2 = 1 - b2 ** prior if prior > 0 else 1.0
        gagg = np.zeros(S, np.float32); wvar = np.zeros(S, np.float32); wsign = np.zeros(S, np.float32)
        for name, (idx, dest) in per_param.items():
            gagg[dest] = agg[name].reshape(-1).index_select(0, idx).float().cpu().numpy()
            ws = np.stack([wg[name].reshape(-1).index_select(0, idx).float().cpu().numpy() for wg in wgrads])
            wvar[dest] = ws.var(0); wsign[dest] = np.abs(np.sign(ws).mean(0))
        gbar, fish, snrps = ps if ps is not None else (np.full(S, np.nan, np.float32),) * 3
        for w in range(N):
            gl = np.zeros(S, np.float32); mm = np.zeros(S, np.float32); vv = np.zeros(S, np.float32); rk = np.zeros(S, np.float32)
            for name, (idx, dest) in per_param.items():
                gl[dest] = wgrads[w][name].reshape(-1).index_select(0, idx).float().cpu().numpy()
                mm[dest] = m_loc[w][name].reshape(-1).index_select(0, idx).float().cpu().numpy() / bc1
                vv[dest] = v_loc[w][name].reshape(-1).index_select(0, idx).float().cpu().numpy() / bc2
                ag = np.abs(gl[dest]); rk[dest] = np.argsort(np.argsort(ag)) / max(len(ag) - 1, 1)
            sv = np.sqrt(np.maximum(vv, 0)); snr = np.abs(mm) / (sv + eps)
            ewma[w] = ewma_beta * ewma[w] + (1 - ewma_beta) * snr
            for j in range(S):
                rows.append(dict(step=step + 1, coord_id=j, worker_id=w, layer_id=int(layer_id[j]),
                    depth_frac=float(depth[j]), g_local=float(gl[j]), abs_g=float(abs(gl[j])),
                    m=float(mm[j]), v=float(vv[j]), sqrt_v=float(sv[j]), snr=float(snr[j]),
                    ewma_snr=float(ewma[w][j]), mag_rank=float(rk[j]), g_agg=float(gagg[j]),
                    w_var=float(wvar[j]), w_signagree=float(wsign[j]),
                    g_bar=float(gbar[j]), fisher_jj=float(fish[j]), snr_persample=float(snrps[j])))
    for w in range(N):
        for n, g in wgrads[w].items():
            m_loc[w][n].mul_(b1).add_(g, alpha=1 - b1); v_loc[w][n].mul_(b2).addcmul_(g, g, value=1 - b2)
    for n, p in named.items(): p.grad = agg[n]
    opt.step()
    if (step + 1) % 100 == 0:
        model.eval(); cc = tt = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device); cc += (model(x).argmax(1) == y).sum().item(); tt += y.numel()
        model.train(); print(f"step {step+1:4d}  test_acc {cc/tt:.4f}  rows so far {len(rows):,}")

df = pd.DataFrame(rows)
print("\ncollected dataframe shape:", df.shape)''')

md(r'''## 6. What was collected — every column explained

Each row = **one tracked weight, at one step, as seen by one worker**.

| column | group | meaning |
|---|---|---|
| `step`, `coord_id`, `worker_id` | identity | which step / weight / worker |
| `layer_id`, `depth_frac` | identity | which layer (and how deep, 0=first…1=last) |
| `g_local` | **deploy feature** | this worker's local gradient (signed) |
| `abs_g` | **deploy feature** | its magnitude |
| `m`, `v`, `sqrt_v` | **deploy feature** | this worker's local Adam moments (bias-corrected, *pre-step*) |
| `snr` = \|m\|/√v | **deploy feature** | the Adam signal-to-noise ratio |
| `ewma_snr` | **deploy feature** | smoothed SNR over steps |
| `mag_rank` | **deploy feature** | within-layer percentile rank of \|g_local\| |
| `g_agg` | **label source** | the aggregated (all-reduced) gradient — true update direction |
| `w_var`, `w_signagree` | **teacher** | cross-worker disagreement / sign-agreement |
| `g_bar`, `fisher_jj`, `snr_persample` | **teacher** | per-sample Fisher SNR (approach A); NaN when not computed |

**Deploy features** are the only things a worker can compute *locally, before all-reduce* — the
only legal inputs for the judge at decision time. **Label/teacher** columns use the aggregate /
other workers / per-sample info and are used *only offline* to build training targets.''')
code(r'''DEPLOY = ["g_local","abs_g","m","v","sqrt_v","snr","ewma_snr","mag_rank"]
TEACHER = ["g_agg","w_var","w_signagree","g_bar","fisher_jj","snr_persample"]
print("columns:", list(df.columns)); print("\nfirst rows:")
display(df.head(6))
print("per-sample teacher populated on", int(df['snr_persample'].notna().sum()), "of", len(df), "rows")
print("\ndeploy-feature summary:"); display(df[DEPLOY].describe().T[["mean","std","min","max"]])''')

md(r'''## 7. Labels (forward-looking, computed offline)

A weight's label is computed from the **next** `label_window` steps of the *aggregate* gradient:
- `label_drift = |Σ g| / Σ|g|` — sign-consistency (magnitude-blind),
- `label_netrank` — per-step percentile rank of future net movement `|Σ g|` (magnitude-aware).

High = "this weight carries a real, lasting update soon → keep it". The judge learns to predict
this from the *deploy features* (which never peek at the future).''')
code(r'''def compute_labels(df, window):
    base = df[["coord_id","step","g_agg"]].drop_duplicates(["coord_id","step"]).sort_values(["coord_id","step"])
    out = []
    for cid, grp in base.groupby("coord_id"):
        g = grp["g_agg"].to_numpy(float); Ln = len(g)
        if Ln <= window: continue
        P = np.concatenate([[0], np.cumsum(g)]); A = np.concatenate([[0], np.cumsum(np.abs(g))])
        i = np.arange(Ln - window); lo, hi = i + 1, i + 1 + window
        net = np.abs(P[hi] - P[lo]); absnet = A[hi] - A[lo]
        k = grp.iloc[i][["coord_id","step"]].copy()
        k["label_drift"] = net / (absnet + 1e-12); k["future_netmove"] = net
        out.append(k)
    lab = pd.concat(out, ignore_index=True)
    lab["label_netrank"] = lab.groupby("step")["future_netmove"].rank(pct=True)
    return df.merge(lab, on=["coord_id","step"], how="inner")

labeled = compute_labels(df, CONFIG["label_window"])
print("labeled shape:", labeled.shape)
display(labeled[["step","coord_id","worker_id","abs_g","snr","label_drift","label_netrank"]].head(6))''')

md(r'''## 8. Visualize the collection

Four panels:
- **(a)** one *signal* weight — gradient `g_agg` (left axis, ~1e-3) and `snr` (right axis, 0–1) on
  **twin axes** so both are visible (a shared axis crushes the tiny gradient to the zero line).
- **(b)** **cumulative movement** `Σ g_agg` for a *signal* weight (high label) vs a *noise* weight
  (low label): the signal weight **drifts away from 0**, the noise weight **cancels out near 0** —
  this is exactly what the label measures.
- **(c)** cross-worker **sign-agreement** (1 = all workers agree) — the non-IID disagreement.
- **(d)** how well each cheap feature **predicts the label** on its own.''')
code(r'''# choose a "signal" weight (high mean label) and a "noise" weight (low mean label)
rank_by_coord = labeled.groupby("coord_id")["label_netrank"].mean()
c_sig = int(rank_by_coord.idxmax()); c_noise = int(rank_by_coord.idxmin())
def series(cid):
    s = df[(df.coord_id == cid) & (df.worker_id == 0)].sort_values("step")
    return s.step.to_numpy(), s.g_agg.to_numpy(), s.snr.to_numpy()
st_s, g_s, snr_s = series(c_sig); st_n, g_n, snr_n = series(c_noise)

fig, ax = plt.subplots(2, 2, figsize=(13, 8))

# (a) signal weight: gradient (left) + SNR (right), twin axes
a = ax[0, 0]; a2 = a.twinx()
l1, = a.plot(st_s, g_s, color="tab:blue", label="g_agg (left)")
a.axhline(0, color="k", lw=0.5)
l2, = a2.plot(st_s, snr_s, color="tab:orange", alpha=0.85, label="snr (right)")
a.set_title(f"(a) signal weight #{c_sig}: gradient vs SNR"); a.set_xlabel("step")
a.set_ylabel("g_agg", color="tab:blue"); a2.set_ylabel("snr", color="tab:orange")
a.tick_params(axis="y", colors="tab:blue"); a2.tick_params(axis="y", colors="tab:orange")
a.legend(handles=[l1, l2], loc="upper right", fontsize=8)

# (b) cumulative movement: signal drifts, noise cancels -> this IS the label
b = ax[0, 1]
b.plot(st_s, np.cumsum(g_s), label=f"#{c_sig}  high label = SIGNAL")
b.plot(st_n, np.cumsum(g_n), label=f"#{c_noise}  low label = NOISE")
b.axhline(0, color="k", lw=0.5)
b.set_title("(b) cumulative gradient  Σ g_agg  (what the label captures)")
b.set_xlabel("step"); b.set_ylabel("cumulative movement"); b.legend(fontsize=8)

# (c) cross-worker sign-agreement (discrete for N workers)
c = ax[1, 0]
vals, cnts = np.unique(np.round(df["w_signagree"].to_numpy(), 3), return_counts=True)
c.bar([str(v) for v in vals], cnts, color="tab:purple")
c.set_title("(c) cross-worker sign-agreement (1 = unanimous)")
c.set_xlabel("w_signagree"); c.set_ylabel("# rows")

# (d) per-feature predictiveness of the magnitude-aware label
d = ax[1, 1]
feats = ["abs_g", "snr", "ewma_snr", "mag_rank", "w_signagree", "snr_persample"]
cor = []
for f in feats:
    sub = labeled[[f, "label_netrank"]].dropna()
    cor.append(np.corrcoef(sub[f], sub["label_netrank"])[0, 1] if len(sub) > 1 else 0.0)
d.barh(feats, cor, color="tab:green"); d.axvline(0, color="k", lw=0.5)
d.set_title("(d) corr(feature, label_netrank)"); d.set_xlabel("correlation")

plt.tight_layout(); plt.show()
print(f"signal #{c_sig}: mean label_netrank = {rank_by_coord[c_sig]:.2f}   |   "
      f"noise #{c_noise}: mean label_netrank = {rank_by_coord[c_noise]:.2f}")''')

md(r'''## 9. Summary — what this gives us, and how to scale

**Per logged row we capture:** the worker-local view (gradient, Adam moments, SNR, rank) that a
judge could use *before* all-reduce, plus offline label/teacher signals (aggregate future
movement, cross-worker disagreement, per-sample Fisher SNR).

**The collection-rate knobs:** `log_every` (cadence), `coord_sample_size` (coverage),
`n_workers`, and `per_sample_every` (whether the expensive approach-A teacher runs).
`rows ≈ (max_steps / log_every) × coord_sample_size × n_workers`.

**Scaling to a real run:** swap the MLP/FashionMNIST for ResNet-18/CIFAR-10 (same code), keep
`coord_sample_size` to a few thousand, write the rows to Parquet shards, and sync to cloud
storage (we used a GCS bucket on a single GPU VM). A 4000-step CIFAR run produced ~12.5M labeled
rows / ~1 GB.

**Fidelity rule (why the feature split matters):** the deployed judge may use **only** the
worker-local, pre-all-reduce features. The aggregate/cross-worker/per-sample signals are *teacher*
signals for building labels offline — never inputs at decision time.''')

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs("notebooks", exist_ok=True)
out = "notebooks/collection_demo.ipynb"
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "with", len(cells), "cells")
