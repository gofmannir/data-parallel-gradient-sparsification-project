"""Pick 10 random rows from the collected raw data and render them as a single-page
table PDF -> reports/random_rows_table.pdf
    python scripts/build_random_rows_table.py
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["step", "coord_id", "worker_id", "layer_id", "depth_frac", "g_local", "abs_g",
        "m", "v", "sqrt_v", "snr", "ewma_snr", "mag_rank", "g_agg", "w_var", "w_signagree",
        "g_bar", "fisher_jj", "snr_persample"]
INT_COLS = {"step", "coord_id", "worker_id", "layer_id"}
DEC3_COLS = {"depth_frac", "snr", "ewma_snr", "mag_rank", "w_signagree"}
SCI_COLS = {"g_local", "abs_g", "m", "v", "sqrt_v", "g_agg", "w_var"}
OUT = "reports/random_rows_table.pdf"


def find_files():
    fs = glob.glob("data/samples/gen_resnet18_cifar10/shard_*.parquet")
    if not fs:
        fs = glob.glob("/tmp/shard_*.parquet")
    return fs


def fmt(col, v):
    if pd.isna(v):
        return "NaN"
    if col in INT_COLS:
        return str(int(v))
    if col in DEC3_COLS:
        return f"{v:.3f}"
    if col in SCI_COLS:
        return f"{v:.2e}"
    return f"{v:.3g}"


def main():
    os.makedirs("reports", exist_ok=True)
    files = find_files()
    if not files:
        raise SystemExit("no sample parquet found (data/samples/ or /tmp/)")
    pool = []
    for f in files:
        d = pd.read_parquet(f, columns=COLS)
        pool.append(d.sample(min(5, len(d))))
    big = pd.concat(pool, ignore_index=True)
    rows = big.sample(10).reset_index(drop=True)

    cell_text = [[fmt(c, rows.loc[i, c]) for c in COLS] for i in range(len(rows))]

    fig = plt.figure(figsize=(15, 5))
    fig.suptitle("10 random rows from the collected raw data (ResNet-18 / CIFAR-10 run)",
                 fontsize=14, fontweight="bold", y=0.95)
    ax = fig.add_axes([0.01, 0.10, 0.98, 0.74])
    ax.axis("off")
    tbl = ax.table(cellText=cell_text, colLabels=COLS, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.5)
    tbl.scale(1.0, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#37474f"); cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f2f4f5")
    fig.text(0.01, 0.045,
             "Each row = one tracked weight, at one step, as seen by one worker.  "
             "Identity: step, coord_id, worker_id, layer_id, depth_frac.  "
             "Deploy features: g_local, abs_g, m, v, sqrt_v, snr, ewma_snr, mag_rank.  "
             "Label/teacher: g_agg, w_var, w_signagree, g_bar, fisher_jj, snr_persample "
             "(the last three are NaN - per-sample teacher was off).",
             fontsize=8, va="top", color="#333333")
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print("wrote", OUT, "| sampled", len(rows), "rows from", len(files), "shard(s)")


if __name__ == "__main__":
    main()
