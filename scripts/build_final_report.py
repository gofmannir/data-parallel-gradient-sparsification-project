"""Consolidated FINAL report: every visualization (full-data EDA + 3D embeddings +
loss landscape) on its own page with a plain-language explanation, organized under
the instructor's four EDA asks. Reuses already-rendered PNGs (no re-analysis).
    python scripts/build_final_report.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

OUT = "reports/final_report.pdf"

# Each entry: ("text", title, body)  OR  ("fig", png_path, title, caption)
PAGES = [
    ("text", "Gradient-dataset EDA - final report", (
        "PURPOSE (what the instructor asked for):\n"
        "  Evaluate whether the collected gradient dataset has EXPLOITABLE STRUCTURE -- natural\n"
        "  groupings, a low-dimensional shape, meaningful change over time, and a sensible geometry --\n"
        "  BEFORE building any meta-model. Rich structure -> a learned gradient selector is promising.\n\n"
        "THE FOUR ASKS (each is a lens on that one question):\n"
        "  1. Visualize the coordinates in 2D/3D + the LOSS LANDSCAPE  ('see the field')\n"
        "  2. t-SNE -> at least 3 clusters                            (do weights form distinct types?)\n"
        "  3. Variance start-vs-end + which parameters change more     (does the regime shift over time?)\n"
        "  4. PCA on all the data                                      (is it low-dimensional / structured?)\n\n"
        "WHAT IS A 'DATA POINT'? (the choice that shapes every embedding)\n"
        "  (a) one ROW = one (weight, step, worker)  -> 'gradient states'\n"
        "  (b) one WEIGHT, summarised over its whole trajectory -> 'types of weights'\n"
        "  (c) one STEP = the full gradient vector  -> 'training phases'\n"
        "  This report uses all three where each is most informative.\n\n"
        "SCOPE: embeddings/PCA/t-SNE/temporal computed over ALL ~1.44 BILLION collected rows (3 runs:\n"
        "  ResNet18/CIFAR10, ResNet18/CIFAR100, SmallCNN/CIFAR10). 3D views shown on a representative\n"
        "  sample. Loss landscape from a dedicated ResNet18/CIFAR10 train-with-checkpoints run\n"
        "  (the collector saved gradient statistics, not weights, so the landscape needed its own run).")),

    # ---- Ask 1: see the field ----
    ("text", "Ask #1 -- 'See the field', part 1: 2D/3D embeddings", (
        "Q: when we squash each gradient/weight down to 2 or 3 dimensions and plot it, do the points\n"
        "spread out as featureless noise, or fall into visible structure?\n\n"
        "The 'how' is PCA / t-SNE (so this overlaps asks 2 & 4). The next three pages show the data\n"
        "embedded under the three 'data point' framings -- per weight (types), per row in 3D (states),\n"
        "and per step (the training trajectory).")),
    ("fig", "reports/full/framingB_all.png", "Ask #1a -- per-WEIGHT embedding (framing b), all rows", (
        "Each point = ONE weight, summarised over its entire 30k-step trajectory. So this asks about\n"
        "TYPES OF WEIGHTS, not moment-to-moment states.\n"
        " (left)  PCA, colour = run -- Q: do the 3 model/dataset runs have different weight-populations?\n"
        "         Colour separation = yes (the SmallCNN run sits apart).\n"
        " (right) t-SNE, colour = cluster -- Q: do weights group into distinct types (active vs dormant)?\n"
        "         Distinct blobs = yes. Takeaway: weights are NOT interchangeable -> selective\n"
        "         communication has something to exploit.")),
    ("fig", "reports/eda/A_pca.png", "Ask #1a -- per-ROW embedding incl. 3D (framing a)", (
        "Each point = one (weight, step, worker) row in feature space. THE 3D PANEL (bottom-right) is\n"
        "the instructor's explicit '3D' view.\n"
        " (top-left)  cumulative explained variance -- how much structure 2-3 components capture.\n"
        " (top-right) PC1-PC2, colour = training phase -- do early vs late gradients separate?\n"
        " (bottom-left) loadings -- what each axis means (PC1 = magnitude, PC2 = depth/agreement).\n"
        " (bottom-right) PCA 3D (PC1-PC2-PC3), colour = phase -- Q: in 3D, do the gradient states pull\n"
        "         apart by training phase? Shown on a representative sample (the full-data run confirms\n"
        "         the same split in 2D over all 1.44B rows).")),
    ("fig", "reports/eda/C_steps.png", "Ask #1a -- per-STEP embedding (framing c): the training trajectory", (
        "Each point = ONE step = the whole gradient vector over all sampled weights; colour = step.\n"
        "Q: does training trace a smooth, ordered PATH through gradient space, or jump around at random?\n"
        " (left) PCA, (right) t-SNE. An ordered early->late path = the gradient DISTRIBUTION drifts\n"
        " systematically as training proceeds (the 'phases' are real). This is the data-space echo of\n"
        " the loss-landscape trajectory on the next pages.")),
    ("text", "Ask #1 -- 'See the field', part 2: the LOSS LANDSCAPE", (
        "Q: what does the loss surface that our gradients live on actually look like?\n\n"
        "The loss is a surface over millions of weights -- we can't see it directly. Following Li et al.\n"
        "2018, we pick 2 directions in weight space, sweep along them, and plot the loss -> a 2D contour\n"
        "/ 3D surface of hills and valleys. KEY LINK: a GRADIENT IS THE SLOPE OF THIS SURFACE (negative\n"
        "gradient = steepest downhill), so this is the exact geometry every gradient in our dataset\n"
        "is sampled from. (This required a fresh train-with-checkpoints run -- see title page.)")),
    ("fig", "reports/landscape/A_random_surface.png", "Ask #1b -- loss landscape around the trained model", (
        "FILTER-NORMALIZED RANDOM directions around the trained minimum (red = the trained model).\n"
        " (left) 3D surface, (right) 2D contour. Q: what is the basin around the solution like -- a wide\n"
        " flat valley (good, generalises) or a sharp pit? Why 'filter-normalized': each random direction\n"
        " is rescaled per-filter to the weight's own norm; without this, weight-scale invariance makes\n"
        " the surface look deceptively flat and plots are not comparable. Read it: concentric smooth\n"
        " contours around the centre = a well-behaved minimum.")),
    ("fig", "reports/landscape/B_trajectory.png", "Ask #1b -- the TRAINING PATH on the loss surface", (
        "Directions = the top-2 PCA components of the optimizer's CHECKPOINT trajectory (the plane the\n"
        "training actually moved in). The red path is the projected training trajectory.\n"
        " Q: how did the optimizer reach the minimum -- does it slide down a coherent valley?\n"
        " Read it: white square = start (high loss, outer contour), red star = end (trained, in the\n"
        " basin). The % on each axis = how much of the total checkpoint motion that direction captures.\n"
        " This is the instructor's 'overlay the training path on the field'.")),
    ("fig", "reports/landscape/loss_curve.png", "Ask #1b -- the training loss curve", (
        "Train loss (EMA) vs step, log-scale. Q: did the model actually converge to the minimum the\n"
        "landscape is drawn around? The smooth monotone drop = yes. This curve is the 1D story; the\n"
        "path-on-the-field plot above is the same descent shown in 2D on the actual surface.")),

    # ---- Ask 2: t-SNE clusters ----
    ("text", "Ask #2 -- t-SNE -> at least 3 clusters", (
        "Q: do gradient coordinates fall into >=3 distinct TYPES, and what defines each? t-SNE lays\n"
        "similar points near each other so groups 'pop'; it is visualisation only -- distances between\n"
        "blobs and blob SIZES are not meaningful (count blobs, don't measure them).")),
    ("fig", "reports/full/tsne_clusters_all.png", "Ask #2 -- t-SNE coloured by whole-data clusters + centroids", (
        "Blobs = groups; COLOURS are k-means clusters learned over ALL ~1.44B rows, then painted onto a\n"
        "59k-point t-SNE layout (t-SNE can't run on a billion points; the colours bridge the sample\n"
        "back to the whole-data clustering -- two independent methods agreeing = real structure).\n"
        " >=3 separated blobs = the instructor's bar is met. The CENTROID TABLE lists each cluster's\n"
        " average feature values in original units (+ size %) so you can NAME the types (e.g. low- vs\n"
        " higher-magnitude, higher-SNR). That naming is what turns the picture into something usable.")),

    # ---- Ask 3: temporal ----
    ("text", "Ask #3 -- variance start-vs-end + which parameters change more", (
        "Two temporal questions: (a) is the gradient NOISE REGIME different early vs late in training?\n"
        "(b) are some weights PERSISTENTLY ACTIVE while others are dormant? Strong heterogeneity is\n"
        "exactly the structure that justifies not spending bandwidth on dormant coordinates.")),
    ("fig", "reports/full/temporal_all.png", "Ask #3 -- gradients over training + per-weight activity, all rows", (
        " (top-left)  mean |g| vs step -- gradient magnitude decays as the model converges.\n"
        " (top-right) gradient variance vs step -- the cross-coordinate spread (noise) calms over time.\n"
        " (bottom-left) per-weight activity histogram (temporal std of each weight's gradient) -- Q: are\n"
        "         some weights far more active than others? The TWO-HUMPED shape (a near-zero 'dead'\n"
        "         spike + a broad active lobe) = strong heterogeneity. THIS justifies selective sending.\n"
        " (bottom-right) activity vs depth (colour = mean SNR) -- Q: is activity layer-dependent? Vertical\n"
        "         bands = layers; differing heights -> a selector may need to be layer-aware.")),
    ("fig", "reports/eda/temporal_startend.png", "Ask #3 -- explicit START vs END comparison", (
        " (left)  log|gradient| distribution, early window vs late window -- Q: are gradients bigger and\n"
        "         more spread early, smaller and settled late? A visible leftward shift = yes.\n"
        " (right) variance of the aggregate gradient over training. Together they answer the instructor's\n"
        " 'start-vs-end variance': the regime DOES change, so an early-training selector and a late-\n"
        " training selector face different noise -- a selector might need to adapt over time.")),

    # ---- Ask 4: PCA ----
    ("text", "Ask #4 -- PCA on all the data", (
        "Q: is the gradient data intrinsically LOW-DIMENSIONAL (a few directions capture most of the\n"
        "variance -> highly structured, compressible, summarisable by a model) or is variance spread\n"
        "over many dimensions (closer to noise)? On-theme: the project began from 'magnitude Top-K =\n"
        "PCA on the gradient' -- this runs PCA on the exact object that analogy is about.")),
    ("fig", "reports/full/pca_all.png", "Ask #4 -- PCA over all 1.44B rows", (
        " (top-left)  cumulative explained variance -- ~74% of ALL variance sits in just 3 components\n"
        "         => low intrinsic dimension => the data is structured and compressible (good sign).\n"
        " (top-right) PC1-PC2, colour = phase; (bottom-left) PC1-PC2, colour = whole-data cluster --\n"
        "         the quantitative, linear counterpart to the t-SNE.\n"
        " (bottom-right) loadings -- which features define each axis: PC1 = MAGNITUDE (log|g|, log√v,\n"
        "         log|m|), PC2 = DEPTH / worker-agreement. So the dominant axis of variation is sheer\n"
        "         gradient size, the second is where-in-the-net / how-much-workers-agree.")),

    # ---- Bonus: feature<->loss ----
    ("text", "Beyond the four asks -- does any feature predict progress?", (
        "A question the meta-model ultimately cares about: does any cheap gradient feature predict the\n"
        "LOSS being about to drop? (We logged the loss every step alongside the features.)")),
    ("fig", "reports/full/featloss_all.png", "Bonus -- per-coordinate feature <-> future loss-decrease", (
        "Each bar = correlation between a feature and the FUTURE loss-decrease (smoothed loss now minus\n"
        "loss 300 steps later). All weak (~0.1), led by ewma_snr and |g|. Two honest readings:\n"
        " (1) no single cheap feature strongly predicts progress alone -> a LEARNED COMBINATION of\n"
        "     features (the meta-model) is exactly where the value could be;\n"
        " (2) over a whole run the long converged tail dilutes the signal; a regime-controlled / step-\n"
        "     level view would sharpen it.")),

    ("text", "Summary -- is there exploitable structure?", (
        "YES, on every lens:\n"
        "  * PCA (#4): ~74% variance in 3 components -> low-dimensional, structured, compressible.\n"
        "  * t-SNE (#2): >=3 nameable coordinate TYPES (magnitude / SNR / depth driven).\n"
        "  * Temporal (#3): noise regime shifts early->late AND a bimodal active/dead split across\n"
        "    weights -> selective, possibly time- and layer-aware communication is motivated.\n"
        "  * Geometry (#1): training descends a coherent, smooth basin; gradients are the slope of it.\n\n"
        "HONEST CAVEATS to raise with the instructor:\n"
        "  - t-SNE distances/sizes are not metric; PCA is linear (hence both).\n"
        "  - The loss landscape used a fresh ResNet18/CIFAR10 run (5k steps); BN stats held fixed during\n"
        "    the sweep (standard practice). It illustrates geometry, not the exact 30k-step donor model.\n"
        "  - Single-feature <-> loss correlations are weak; that motivates a learned model, and a\n"
        "    regime-controlled test is the right next step before trusting any one feature.\n\n"
        "BOTTOM LINE: the dataset is structured enough across weights, types, time and geometry to\n"
        "justify moving from EDA to a learned gradient selector.")),
]


def main():
    missing = [p[1] for p in PAGES if p[0] == "fig" and not os.path.exists(p[1])]
    if missing:
        print("WARNING - missing figures (pages will be skipped):")
        for m in missing:
            print("   ", m)

    with PdfPages(OUT) as pdf:
        for entry in PAGES:
            if entry[0] == "text":
                _, title, body = entry
                fig = plt.figure(figsize=(11, 8.5)); plt.axis("off")
                fig.text(0.06, 0.93, title, fontsize=17, fontweight="bold", va="top")
                fig.text(0.06, 0.85, body, fontsize=10.5, va="top", family="monospace")
                pdf.savefig(fig); plt.close(fig)
            else:
                _, png, title, caption = entry
                if not os.path.exists(png):
                    continue
                fig = plt.figure(figsize=(11, 8.5))
                fig.text(0.06, 0.965, title, fontsize=13.5, fontweight="bold", va="top")
                ax = fig.add_axes([0.04, 0.40, 0.92, 0.52]); ax.axis("off")
                ax.imshow(mpimg.imread(png))
                fig.text(0.06, 0.35, caption, fontsize=8.8, va="top", family="monospace")
                pdf.savefig(fig); plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
