"""Build an ANNOTATED version of the full-data report: each figure on its own page
with a plain-language explanation (what it shows / the question it answers / how to
read it). Reuses the already-rendered PNGs in reports/full/ (no re-analysis).
    python scripts/build_annotated_report.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

PNG = "reports/full"
OUT = "reports/full_analysis_annotated.pdf"

PAGES = [
    ("pca_all.png", "1. PCA + clustering (all rows)", (
        "PCA (Principal Component Analysis) finds the directions of greatest variance in the 8\n"
        "gradient features and ranks them, so the data can be compressed to a few 'components'.\n\n"
        "(top-left) Cumulative explained variance -- Q: how low-dimensional / structured is the data?\n"
        "   The value at 3 components (~74%) is the share of ALL variance captured by the first 3\n"
        "   components. A steep early rise = strong structure (the data is compressible).\n"
        "(top-right) PC1-PC2 scatter, colour = training phase -- Q: does the gradient 'state' change\n"
        "   over training? Each point is one (weight, step, worker). Colour separation = early vs\n"
        "   late gradients sit in different regions.\n"
        "(bottom-left) Same scatter, colour = whole-data k-means cluster -- Q: do points fall into\n"
        "   distinct groups? Separated colour regions = real groupings (states).\n"
        "(bottom-right) Loadings -- Q: what does each axis mean? Bar length = how much each feature\n"
        "   defines PC1 (blue) and PC2 (orange). Here PC1 is the MAGNITUDE axis (log|g|, log√v, log|m|);\n"
        "   PC2 is the DEPTH / worker-agreement axis.")),
    ("tsne_clusters_all.png", "2. t-SNE + cluster types (all rows)", (
        "t-SNE places similar points close together in 2D so clusters 'pop'. IMPORTANT: it is for\n"
        "visualisation only -- distances between blobs and blob SIZES are not meaningful.\n\n"
        "Q: are there distinct gradient 'states', and how many? Each blob is a group; colours are the\n"
        "clusters found over ALL ~1.44B rows (not just this sample). >=3 separated blobs = structure.\n\n"
        "The centroid table answers 'what IS each cluster?' -- it lists each cluster's AVERAGE feature\n"
        "values in original units (and its size %). Read the rows to NAME the types (e.g. lower- vs\n"
        "higher-magnitude, higher-SNR, etc.). t-SNE runs on a 59k representative sample because it\n"
        "cannot run on a billion points -- the colours tie it back to the whole-data clustering.")),
    ("framingB_all.png", "3. Framing B: types of weights (per-weight, all rows)", (
        "Here each point is ONE weight (coordinate), summarised over its ENTIRE 30k-step trajectory\n"
        "(mean |g|, temporal activity, mean SNR, depth, ...). So this asks about TYPES OF WEIGHTS,\n"
        "not moment-to-moment gradient states.\n\n"
        "(left) PCA, colour = run -- Q: do the three model/dataset runs have different weight-\n"
        "   populations? Colour separation = yes (e.g. the SmallCNN run, green, sits apart).\n"
        "(right) t-SNE, colour = cluster -- Q: do weights group into distinct types (e.g. persistently\n"
        "   active vs dormant)? Distinct blobs = yes. This is the 'are some weights special?' view that\n"
        "   underpins selective communication.")),
    ("temporal_all.png", "4. Temporal: gradients over training + per-weight activity (all rows)", (
        "Q (overall): how do gradients change over training, and are some weights more active than others?\n\n"
        "(top-left) mean |g| vs step -- average gradient magnitude over training, per run. It DECAYS as\n"
        "   the model converges.\n"
        "(top-right) gradient variance vs step -- spread of gradients across coordinates; also shrinks as\n"
        "   training settles (the gradient 'noise' calms down).\n"
        "(bottom-left) per-weight activity histogram -- for each weight, the std of its gradient over\n"
        "   time (how much it moves). Q: are some weights far more active than others? The TWO-HUMPED\n"
        "   shape -- a spike of near-zero 'dead' weights plus a broad active lobe -- = strong\n"
        "   heterogeneity. THIS is the structure that justifies sending only some gradients.\n"
        "(bottom-right) activity vs depth (colour = mean SNR) -- Q: does a weight's activity depend on\n"
        "   which layer it is in? The vertical bands are layers; differing heights = layer-dependent\n"
        "   behaviour, so a good selector may need to be layer-aware.")),
    ("featloss_all.png", "5. Per-coordinate feature <-> loss (all rows)", (
        "Q: does any single gradient feature predict the loss being about to DROP? Each bar = the\n"
        "correlation between a feature (snr, |g|, ...) and the FUTURE loss-decrease (smoothed loss now\n"
        "minus the loss 300 steps later). Longer bar = stronger relationship.\n\n"
        "Reading it: all correlations are weak (~0.1), led by ewma_snr and |g|. Two honest reasons:\n"
        " (1) no single cheap feature strongly predicts progress on its own -- which is exactly why a\n"
        "     LEARNED combination of features (the meta-model) could be worth it;\n"
        " (2) this is a per-coordinate view over the WHOLE run, so the long converged tail (where the\n"
        "     loss barely moves) dilutes the correlation. A step-level / regime-controlled view would\n"
        "     sharpen it.")),
]


def main():
    with PdfPages(OUT) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.5, 0.62, "Full-data report - visualization guide", fontsize=22, fontweight="bold", ha="center")
        fig.text(0.5, 0.54, "What each figure represents and the question it answers", fontsize=13, color="gray", ha="center")
        fig.text(0.5, 0.44, "All figures computed over ALL 1.44 billion collected rows (3 runs).\n"
                            "Each following page: the figure + a plain-language explanation.", fontsize=11, ha="center")
        plt.axis("off"); pdf.savefig(fig); plt.close(fig)

        for png, title, caption in PAGES:
            p = os.path.join(PNG, png)
            if not os.path.exists(p):
                continue
            fig = plt.figure(figsize=(11, 8.5))
            fig.text(0.06, 0.965, title, fontsize=14, fontweight="bold", va="top")
            ax = fig.add_axes([0.04, 0.42, 0.92, 0.50]); ax.axis("off")
            ax.imshow(mpimg.imread(p))
            fig.text(0.06, 0.37, caption, fontsize=9.0, va="top", family="monospace")
            pdf.savefig(fig); plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
