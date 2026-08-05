"""Shared group-drop masks (GROUP_ABLATION_PLAN.md, Appendix A).

One drop-mask per step, IDENTICAL on all workers, derived from state every worker
already shares after all-reduce (the previous step's aggregate + a moment stream over
it). A dropped coordinate is therefore truly silenced -- no cross-worker covering.

Reference-state semantics ("ratchet", documented honestly):
  We maintain `ref` = the LAST OBSERVED aggregate value per coordinate. Kept
  coordinates refresh `ref` each step; dropped coordinates retain their last-seen
  value (their aggregate is exactly 0 by construction, which carries no information).
  Without this, a silenced coordinate's features collapse to log(0) in one step, it
  reclassifies into the quiet cluster, gets released, and oscillates -- turning
  "silencing" into ~50% attenuation. With it, membership is dynamic on the way IN
  (new coordinates can enter the dropped group) and frozen on the way OUT (a dropped
  coordinate keeps its last-seen features). This is deployment-legal (caching what
  was last aggregated) and gives the causal experiments their intended semantics.
  Realized drop fractions are logged per step by the caller (drop_w columns).

Kinds:
  cluster  -- classify `ref` with the frozen k-means prior (7 worker-local-style
              features over the aggregate stream; reuses cluster_scores); drop the
              coordinates assigned to --group. NOTE (stated approximation): the
              centroids were fit on PER-WORKER gradient features; classifying the
              aggregate shifts the feature distribution, so realized group sizes may
              differ from the 26/37/19/18% population shares -- report them.
  quantile -- rank |ref|; --q-action drop_top / keep_top / keep_band with --q-frac
              and --q-skip (band = ranks (skip*P, (skip+frac)*P] from the top).
  static   -- fixed boolean mask from --mask-file (.npz key 'mask'); --rotate-every T
              re-draws a random same-size mask every T steps (E4 capability).
  random   -- fresh shared random mask at --q-frac every step (count-matched control).

Warmup: steps [0, --mask-warmup) run dense FOR ALL KINDS (uniform across arms and
controls, so budgets stay matched; default 100) while `ref`/moments accumulate.

Why a separate moment stream over `ref` instead of reading the optimizer's
exp_avg/exp_avg_sq (design-review B2, declined): the optimizer's moments track the
MASKED aggregate, so a silenced coordinate's m,v decay geometrically to zero and its
features collapse -- re-introducing the oscillation this module exists to prevent.
The stream over `ref` (last-seen values) keeps dropped coordinates' features frozen
at their last honest estimate. The 3xP memory cost (~130MB) is load-bearing.

Diagnostics (verification that silencing is not rotation): `last_stats` exposes the
realized drop fraction, Jaccard overlap with the previous step's mask, cumulative
ever-silenced fraction, and (cluster kind) the 4-way assignment shares.

Staleness accounting (state in any writeup): ref/moments are 1-step stale; the
ewma_snr feature is effectively 2-step stale (cluster_scores updates it during
mask(t) from moments reflecting through step t-1). Cluster assignments are therefore
slightly more sluggish than the per-worker c1/cluster modes -- an approximation, not
a bug.
"""
from __future__ import annotations

import numpy as np
import torch

EPS = 1e-8


class GroupMasker:
    def __init__(self, args, P: int, depth: torch.Tensor, offsets, device):
        self.kind = args.group_kind
        self.P = P
        self.device = device
        self.warmup = max(int(args.mask_warmup), 0)
        self.q_frac = float(args.q_frac)
        self.q_skip = float(args.q_skip)
        self.q_action = args.q_action
        self.rotate_every = int(args.rotate_every)
        self.ref = None                      # last-seen aggregate (P,)
        self.t = 0                           # completed observe() updates

        if self.kind == "cluster":
            from src.masked_train import WorkerFeatureState  # lazy: avoid circular import
            pr = np.load(args.prior)
            self.mean7 = torch.tensor(pr["scaler_mean"][:7], dtype=torch.float32, device=device)
            self.scale7 = torch.tensor(pr["scaler_scale"][:7], dtype=torch.float32, device=device)
            self.cent7 = torch.tensor(pr["centroids_std"][:, :7], dtype=torch.float32, device=device)
            self.half_norm = 0.5 * (self.cent7 ** 2).sum(1)
            self.group = int(args.group)
            if not 0 <= self.group < self.cent7.shape[0]:
                raise SystemExit(f"--group must be in [0,{self.cent7.shape[0] - 1}]")
            self.st = WorkerFeatureState(1, P, device)   # moment stream over the aggregate
            self.depth = depth
            self.offsets = offsets
        elif self.kind == "static":
            if not args.mask_file:
                raise SystemExit("--mask-file required for --group-kind static")
            z = np.load(args.mask_file, allow_pickle=False)
            m = z["mask"]
            if m.shape[0] != P:
                raise SystemExit(f"mask file has {m.shape[0]} coords, model has {P}")
            for stamp, want in (("model", getattr(args, "model", None)),
                                ("dataset", getattr(args, "dataset", None))):
                if stamp in z.files and want is not None and str(z[stamp]) != str(want):
                    raise SystemExit(f"mask file was built for {stamp}={z[stamp]}, "
                                     f"this run uses {want} (masks are model/dataset-specific)")
            self.static = torch.tensor(m.astype(bool), device=device)
            self.static_k = int(self.static.sum().item())
        elif self.kind in ("quantile", "random"):
            if not (0.0 < self.q_frac < 1.0):
                raise SystemExit("--q-frac must be in (0,1)")
            if self.kind == "quantile" and self.q_action == "keep_band" \
                    and self.q_skip + self.q_frac > 1.0:
                raise SystemExit("keep_band: q_skip + q_frac must be <= 1")
        else:
            raise SystemExit(f"unknown --group-kind {self.kind}")
        # diagnostics state (verifies silencing vs rotation)
        self.prev_mask = None
        self.ever = torch.zeros(P, dtype=torch.bool, device=device)
        self.last_stats = {}

    # ------------------------------------------------------------------ #
    def observe(self, agg: torch.Tensor, drop_used: torch.Tensor | None):
        """Call ONCE per step, after aggregation. Refresh `ref` on kept coords only."""
        if self.kind in ("static", "random"):
            return                                          # no reference state needed
        if self.ref is None:
            if drop_used is not None:
                raise RuntimeError("first observed aggregate must be dense (warmup)")
            self.ref = agg.detach().clone()
        elif drop_used is None:
            self.ref.copy_(agg)
        else:
            kept = ~drop_used
            self.ref[kept] = agg[kept]
        if self.kind == "cluster":
            self.st.update(0, self.ref)
            self.t += 1

    # ------------------------------------------------------------------ #
    def _emit(self, drop: torch.Tensor | None, shares=None) -> torch.Tensor | None:
        """Record diagnostics and return the mask."""
        if drop is None:
            self.last_stats = {"drop_frac": 0.0, "jaccard_prev": float("nan"),
                               "ever_silenced": float(self.ever.float().mean().item())}
            self.prev_mask = None
            return None
        # fail-loud guard: a corrupted mask must abort the run, never produce silent
        # wrong science (this exact guard caught an MPS argmax corruption in testing)
        df = float(drop.float().mean().item())
        if drop.dtype != torch.bool or not (0.0 <= df <= 1.0):
            raise RuntimeError(f"corrupted drop mask: dtype={drop.dtype} mean={df}")
        self.ever |= drop
        if self.prev_mask is not None:
            inter = (drop & self.prev_mask).sum()
            union = (drop | self.prev_mask).sum().clamp(min=1)
            jac = float((inter / union).item())
        else:
            jac = float("nan")
        self.last_stats = {"drop_frac": df,
                           "jaccard_prev": jac,
                           "ever_silenced": float(self.ever.float().mean().item())}
        if shares is not None:
            for k, s in enumerate(shares):
                self.last_stats[f"share_c{k}"] = float(s)
        self.prev_mask = drop
        return drop

    def mask(self, step: int) -> torch.Tensor | None:
        """Return the shared drop-mask for this step (None = dense).

        Warmup applies UNIFORMLY to every kind so all arms and controls mask the
        same number of steps (matched budgets)."""
        if step < self.warmup:
            return self._emit(None)
        if self.kind == "static":
            if self.rotate_every and step > 0 and step % self.rotate_every == 0:
                idx = torch.randperm(self.P, device=self.device)[: self.static_k]
                self.static = torch.zeros(self.P, dtype=torch.bool, device=self.device)
                self.static[idx] = True
            return self._emit(self.static)
        if self.kind == "random":
            return self._emit(torch.rand(self.P, device=self.device) < self.q_frac)
        if self.ref is None:
            return self._emit(None)
        if self.kind == "cluster":
            from src.masked_train import cluster_scores      # lazy: avoid circular import
            sc = cluster_scores(self.ref, 0, self.st, self.t, self.depth, self.offsets,
                                self.mean7, self.scale7, self.cent7, self.half_norm)
            # NOTE: implemented via max+eq instead of argmax(1)+bincount -- large-tensor
            # argmax/bincount on the MPS backend intermittently corrupts the result
            # (observed: bool masks with float-mean > 1 at P=11.17M). max/eq/mean are
            # backend-safe and equivalent (float score ties are measure-zero).
            best = sc.max(dim=1, keepdim=True).values
            is_max = sc >= best                              # (P, K) bool, True at the argmax
            shares = is_max.float().mean(dim=0)
            return self._emit(is_max[:, self.group].clone(), shares=shares.tolist())
        # quantile -- INDEX-based selection: exact counts by construction (no tie drift)
        absr = self.ref.abs()
        order = torch.argsort(absr, descending=True)
        kx = max(int(self.q_frac * self.P), 1)               # drop_top / keep_top size
        drop = torch.zeros(self.P, dtype=torch.bool, device=self.device)
        if self.q_action == "drop_top":
            drop[order[:kx]] = True
        elif self.q_action == "keep_top":
            drop[order[kx:]] = True
        elif self.q_action == "keep_band":
            k1 = int(self.q_skip * self.P)
            k2 = min(k1 + max(int(self.q_frac * self.P), 1), self.P)
            drop[order[:k1]] = True
            drop[order[k2:]] = True
        else:
            raise SystemExit(f"unknown --q-action {self.q_action}")
        return self._emit(drop)
