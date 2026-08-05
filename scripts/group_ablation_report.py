"""Group-ablation report: group-value bars, curves, E6 per-class analysis, E5' panel.

Reads results/<arm>/ (meta.json, losses.parquet, optional perclass.parquet) for the
arms in configs/group_ablation_arms.yaml and builds
reports/group_ablation_report.pdf + reports/group_ablation/*.png. Tolerates missing
arms (partial batches render whatever exists).

    python scripts/group_ablation_report.py --results results --out reports
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

CLUSTER_ARMS = ["gd_c0", "gd_c1", "gd_c2", "gd_c3"]
RAND_ARMS = ["rand1", "rand20", "rand25", "rand37", "rand75"]
QUANT_ARMS = ["q_droptop1", "q_droptop25", "q_keeptop25", "q_keepband_skip01", "q_keepband_skip25"]
STATIC_ARMS = ["st_dormant25", "st_active25", "st_random25"]
B2 = {"vgg (CIFAR-10)": ["vgg_base", "vgg_keeptop25", "vgg_keepband25"],
      "resnet18 (CIFAR-100)": ["c100_base", "c100_keeptop25", "c100_keepband25"],
      "tinygpt (Shakespeare, val loss)": ["lm_base", "lm_keeptop25", "lm_keepband25"]}


def load(results, arm):
    d = os.path.join(results, arm)
    mp, lp = os.path.join(d, "meta.json"), os.path.join(d, "losses.parquet")
    if not (os.path.exists(mp) and os.path.exists(lp)):
        return None
    meta = json.load(open(mp))
    df = pd.read_parquet(lp)
    pc = None
    pcp = os.path.join(d, "perclass.parquet")
    if os.path.exists(pcp):
        pc = pd.read_parquet(pcp)
    return {"meta": meta, "df": df, "pc": pc}


def control_for(arm, A):
    """Count-matched shared-random control for a group arm (by measured avg_drop)."""
    if arm.startswith("st_"):
        return "st_random25"
    if arm == "q_droptop1":
        return "rand1" if "rand1" in A else "base"
    if arm == "q_droptop25":
        return "rand25"
    if arm.startswith("q_keep"):
        return "rand75"
    if arm.startswith("gd_"):
        drop = A[arm]["meta"].get("avg_drop", 0.0)
        cands = [r for r in RAND_ARMS if r in A]
        if not cands:
            return "base"
        return min(cands, key=lambda r: abs(A[r]["meta"].get("avg_drop", 0.0) - drop))
    return "base"


def final_acc(A, arm):
    m = A[arm]["meta"]
    return m.get("final_test_acc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    figdir = os.path.join(args.out, "group_ablation")
    os.makedirs(figdir, exist_ok=True)

    all_arms = (["base"] + CLUSTER_ARMS + RAND_ARMS + QUANT_ARMS + STATIC_ARMS +
                [a for arms in B2.values() for a in arms])
    A = {}
    for arm in all_arms:
        r = load(args.results, arm)
        if r is not None:
            A[arm] = r
    print(f"[report] loaded arms: {sorted(A)}")

    def savef(pdf, fig, name):
        fig.savefig(os.path.join(figdir, name + ".png"), dpi=130, bbox_inches="tight")
        pdf.savefig(fig)
        plt.close(fig)

    def textpage(pdf, title, body):
        fig = plt.figure(figsize=(11, 8.5))
        plt.axis("off")
        fig.text(0.06, 0.93, title, fontsize=17, fontweight="bold", va="top")
        fig.text(0.06, 0.85, body, fontsize=10, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

    pdf_path = os.path.join(args.out, "group_ablation_report.pdf")
    with PdfPages(pdf_path) as pdf:
        textpage(pdf, "Group ablation -- which gradients does convergence need?", (
            "All masks are SHARED across workers (a dropped coordinate is truly silenced --\n"
            "no cross-worker covering). Masks derive from the PREVIOUS step's aggregate\n"
            "(1-step stale, zero extra communication) or from static offline files.\n\n"
            "GROUP VALUE := final_acc(count-matched shared-random control) - final_acc(arm).\n"
            "  > +0.01  : the group carries above-random information (costly to silence)\n"
            "  ~ 0      : dispensable at that size    < -0.01 : silencing it even helped\n\n"
            "Controls: gd_* -> nearest rand{20,25,37} by measured drop; q_droptop25 -> rand25;\n"
            "q_droptop1 -> base; keep-arms (drop 75%) -> rand75; st_* -> st_random25.\n"
            "Single seed: only |value| > 0.01 is meaningful."))

        # ---- group-value bars ----
        val_arms = [a for a in CLUSTER_ARMS + ["q_droptop1", "q_droptop25", "q_keeptop25",
                                               "q_keepband_skip01", "q_keepband_skip25",
                                               "st_dormant25", "st_active25"] if a in A]
        if val_arms and "base" in A:
            names, vals, drops = [], [], []
            for a in val_arms:
                c = control_for(a, A)
                if c not in A or final_acc(A, a) is None or final_acc(A, c) is None:
                    continue
                names.append(f"{a}\n(vs {c})")
                vals.append(final_acc(A, c) - final_acc(A, a))
                drops.append(A[a]["meta"].get("avg_drop", 0.0))
            fig = plt.figure(figsize=(12, 5.5))
            ax = fig.add_subplot(1, 1, 1)
            bars = ax.bar(range(len(names)), vals,
                          color=["tab:red" if v > 0.01 else ("tab:green" if v < -0.01 else "tab:gray")
                                 for v in vals])
            for i, (b, d) in enumerate(zip(bars, drops)):
                ax.text(i, b.get_height() + 0.002, f"drop {d:.0%}", ha="center", fontsize=7)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, fontsize=7)
            ax.axhline(0, color="k", lw=0.5)
            ax.axhspan(-0.01, 0.01, color="gray", alpha=0.15, label="single-seed noise band")
            ax.set_ylabel("group value (control - arm, final acc)")
            ax.set_title("GROUP VALUE per silenced group (positive = group matters)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            savef(pdf, fig, "group_value_bars")

        # ---- curves ----
        panels = [("E1 clusters + controls", CLUSTER_ARMS + RAND_ARMS),
                  ("E2 quantile (top / replacement)", QUANT_ARMS + ["rand75"]),
                  ("E3 static offline masks", STATIC_ARMS)]
        fig = plt.figure(figsize=(14, 4.6))
        fig.suptitle("Test accuracy vs step (base dashed black)", fontsize=12, fontweight="bold")
        for i, (title, arms) in enumerate(panels):
            ax = fig.add_subplot(1, 3, i + 1)
            if "base" in A:
                ta = A["base"]["df"].dropna(subset=["test_acc"])
                ax.plot(ta.step, ta.test_acc, "k--", lw=1, label="base")
            for a in arms:
                if a in A:
                    ta = A[a]["df"].dropna(subset=["test_acc"])
                    ax.plot(ta.step, ta.test_acc, label=a, lw=1)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("step")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        savef(pdf, fig, "curves_batch1")

        # ---- E6: per-class damage vs worker ownership (gd_c2) ----
        if "gd_c2" in A and "base" in A and A["gd_c2"]["pc"] is not None and A["base"]["pc"] is not None:
            own = A["base"]["meta"].get("class_ownership")
            pcb = A["base"]["pc"]
            pca = A["gd_c2"]["pc"]
            common_step = min(pcb.step.max(), pca.step.max())   # partial runs: compare same stage
            if pcb.step.max() != pca.step.max():
                print(f"[report] WARNING: E6 arms at different final steps; comparing at {common_step}")
            last_b = pcb[pcb.step == common_step].set_index("class_id").acc
            last_a = pca[pca.step == common_step].set_index("class_id").acc
            dmg = (last_b - last_a).sort_index()
            fig = plt.figure(figsize=(12, 4.8))
            fig.suptitle("E6: silencing C2 (contested) -- per-class damage vs worker ownership",
                         fontsize=12, fontweight="bold")
            ax1 = fig.add_subplot(1, 2, 1)
            ax1.bar(dmg.index, dmg.values, color="tab:orange")
            ax1.axhline(0, color="k", lw=0.5)
            ax1.set_xlabel("class")
            ax1.set_ylabel("acc damage (base - gd_c2)")
            ax2 = fig.add_subplot(1, 2, 2)
            if own is not None:
                own = np.array(own, dtype=float)             # [workers, classes]
                share = own / own.sum(axis=0, keepdims=True).clip(min=1)
                minority = 1.0 - share.max(axis=0)           # 0 = one worker owns the class
                ax2.scatter(minority[dmg.index], dmg.values)
                if len(dmg) > 2 and np.std(minority[dmg.index]) > 0 and np.std(dmg.values) > 0:
                    r = np.corrcoef(minority[dmg.index], dmg.values)[0, 1]
                    ax2.set_title(f"damage vs class minority-index (r={r:+.2f})", fontsize=10)
                ax2.set_xlabel("minority index (1 - max worker share)")
                ax2.set_ylabel("acc damage")
            fig.tight_layout(rect=[0, 0, 1, 0.9])
            savef(pdf, fig, "e6_perclass")

        # ---- E5' cross-task panel ----
        have_b2 = any(a in A for arms in B2.values() for a in arms)
        if have_b2:
            fig = plt.figure(figsize=(14, 4.6))
            fig.suptitle("E5': generalization -- architecture / dataset / TASK", fontsize=12, fontweight="bold")
            for i, (title, arms) in enumerate(B2.items()):
                ax = fig.add_subplot(1, 3, i + 1)
                is_lm = "val loss" in title
                for a in arms:
                    if a not in A:
                        continue
                    df = A[a]["df"]
                    col = "val_loss" if is_lm else "test_acc"
                    ta = df.dropna(subset=[col])
                    ax.plot(ta.step, ta[col], label=a, lw=1)
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("step")
                if is_lm:
                    ax.set_ylabel("val loss (lower better)")
                else:
                    ax.set_ylim(0, 1)
                ax.grid(alpha=0.3)
                ax.legend(fontsize=6)
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            savef(pdf, fig, "e5_cross_task")

        # ---- results table + verdict ----
        rows = []
        for a in all_arms:
            if a not in A:
                continue
            m = A[a]["meta"]
            metric = m.get("metric", "test_acc")
            fin = m.get("final_test_acc") if metric == "test_acc" else m.get("final_val_loss")
            best = m.get("best_test_acc") if metric == "test_acc" else m.get("best_val_loss")
            rows.append([a, m.get("mode", "?"), metric,
                         f"{fin:.4f}" if fin is not None else "-",
                         f"{best:.4f}" if best is not None else "-",
                         f"{m.get('avg_drop', 0.0):.1%}"])
        if rows:
            fig = plt.figure(figsize=(11, 8.5))
            fig.suptitle("Results", fontsize=14, fontweight="bold")
            axt = fig.add_subplot(1, 1, 1)
            axt.axis("off")
            tb = axt.table(cellText=rows,
                           colLabels=["arm", "mode", "metric", "final", "best", "avg drop"],
                           loc="center", cellLoc="center")
            tb.auto_set_font_size(False)
            tb.set_fontsize(8)
            tb.scale(1, 1.3)
            savef(pdf, fig, "results_table")

        lines = []
        for a in (val_arms if "base" in A else []):
            c = control_for(a, A)
            if c in A and final_acc(A, a) is not None and final_acc(A, c) is not None:
                v = final_acc(A, c) - final_acc(A, a)
                tag = "MATTERS" if v > 0.01 else ("helped?!" if v < -0.01 else "dispensable")
                lines.append(f"  {a:<20s} vs {c:<12s} value {v:+.4f}   -> {tag}")
        textpage(pdf, "Auto-verdict (single seed; |value| <= 0.01 is noise)",
                 "\n".join(lines) if lines else "  (insufficient arms for verdicts)")

    print(f"[report] wrote {pdf_path}")


if __name__ == "__main__":
    main()
