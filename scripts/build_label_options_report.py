"""Build reports/meta_model_label_options.pdf — supervised-label options for the
gradient-selection meta-model, framed for an instructor discussion.
    python scripts/build_label_options_report.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = "reports/meta_model_label_options.pdf"
FAM_COLOR = {"A": "#888888", "B": "tab:blue", "C": "tab:orange", "D": "tab:green", "E": "tab:red"}

# label: (family, headroom 0-10, feasibility/buildable-now 0-10)
LABELS = {
    "A1 topk_absg":        ("A", 1, 10),
    "A2 topk_resid(g+e)":  ("A", 1, 8),
    "B1 adam_snr |m|/Vv":  ("B", 3, 10),
    "B2 perworker_snr":    ("B", 7, 9),
    "B3 persample_fisher": ("B", 9, 4),
    "B4 multibatch_snr":   ("B", 7, 8),
    "C1 window_threshold": ("C", 7, 6),
    "C2 future_persist":   ("C", 5, 8),
    "D1 future_netmove":   ("D", 5, 9),
    "D2 future_absmove":   ("D", 4, 9),
    "D3 drift_ratio":      ("D", 2, 9),
    "E1 loss_delta(c.f.)": ("E", 10, 2),
}


def text_page(pdf, title, body, subtitle=None):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.93, title, fontsize=20, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.08, 0.885, subtitle, fontsize=11, color="gray", va="top")
    fig.text(0.08, 0.83, body, fontsize=9.7, va="top", family="monospace")
    plt.axis("off")
    pdf.savefig(fig); plt.close(fig)


def main():
    os.makedirs("reports", exist_ok=True)
    with PdfPages(OUT) as pdf:
        text_page(
            pdf, "Meta-model: label options", body=(
                "THE SETUP\n"
                "We train a small per-coordinate 'judge' that scores each gradient coordinate\n"
                "from cheap LOCAL features (|g|, Adam m/v, SNR=|m|/Vv, within-layer rank, depth).\n"
                "At deploy we keep the top-K by score and all-reduce only those, rolling the\n"
                "dropped mass into an error-feedback (EF) buffer. Baseline to beat: magnitude\n"
                "Top-K + EF, compared at a MATCHED communication budget K.\n\n"
                "Supervised training needs a LABEL: a per-(coordinate, step) target the judge\n"
                "learns to predict. This deck is the menu of label choices.\n\n"
                "THE ORGANIZING PRINCIPLE (decides everything)\n"
                "Under error feedback, the per-step optimal set to send is provably the\n"
                "largest-magnitude entries of the EF-accumulated vector g+e (Eckart-Young;\n"
                "Sahu et al. 2021). So any label that means 'which coordinates minimize THIS\n"
                "step's error' just re-derives magnitude+EF -> ZERO headroom.\n\n"
                "=> A useful label must encode one of three axes magnitude is blind to:\n"
                "   (1) NOISE / SNR        - consistent signal vs gradient noise (Tsuzuku 2018)\n"
                "   (2) TEMPORAL / total-error - smarter budget ACROSS steps (Sahu 2021)\n"
                "   (3) COUNTERFACTUAL value   - did sending it actually help convergence\n\n"
                "Labels are grouped below by which axis they target. Crucially, labels MAY use\n"
                "future / aggregate / per-sample info (computed offline); the deployed judge\n"
                "may not - it sees only local, present features."
            ),
            subtitle="Supervised target choices for the gradient-selection judge (for discussion)")

        fig = plt.figure(figsize=(8.5, 11))
        fig.suptitle("Label landscape: headroom vs. how easily we can build it", fontsize=14, fontweight="bold", y=0.95)
        ax = fig.add_axes([0.12, 0.30, 0.80, 0.55])
        ax.axhspan(7, 10.5, color="#e8f5e9", zorder=0)
        ax.axvspan(6, 10.5, color="#e3f2fd", alpha=0.4, zorder=0)
        for name, (fam, hx, fy) in LABELS.items():
            ax.scatter(hx, fy, s=90, color=FAM_COLOR[fam], zorder=3, edgecolor="white")
            ax.annotate(name, (hx, fy), fontsize=7.0, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("HEADROOM over magnitude+EF  (right = more)", fontsize=10)
        ax.set_ylabel("FEASIBILITY now  (up = buildable from current data)", fontsize=10)
        ax.set_xlim(0, 10.7); ax.set_ylim(0, 10.7); ax.grid(alpha=0.3, zorder=1)
        ax.text(8.3, 10.2, "sweet spot:\nbuild these first", fontsize=8, color="#2e7d32", ha="center", fontweight="bold")
        handles = [plt.Line2D([0], [0], marker="o", ls="", color=FAM_COLOR[f],
                   label={"A": "A magnitude (control)", "B": "B SNR / noise", "C": "C temporal",
                          "D": "D forward-looking", "E": "E counterfactual"}[f]) for f in "ABCDE"]
        ax.legend(handles=handles, fontsize=8, loc="lower left")
        fig.text(0.08, 0.22, (
            "How to read it: up-and-to-the-right = high potential AND buildable from the data we\n"
            "already collected. B2 (per-worker SNR), B4 (multi-batch SNR) and C1 (temporal\n"
            "threshold) sit there. B3 (per-sample Fisher) and E1 (counterfactual) have the highest\n"
            "potential but need a re-collection run / expensive offline rollouts. Family A are\n"
            "controls (they just reproduce magnitude). D3 (sign-only drift) is magnitude-blind."),
            fontsize=9.5, va="top", family="monospace")
        pdf.savefig(fig); plt.close(fig)

        text_page(
            pdf, "The menu (1/2)", subtitle="A: controls   B: SNR / noise-aware", body=(
                "FAMILY A - magnitude / residual (CONTROLS, ~no headroom)\n"
                "  A1 topk_absg     1 if coord in top-K of |g_agg|. Sanity: can the judge even\n"
                "                   reproduce magnitude from features? Not a win.\n"
                "  A2 topk_resid    1 if in top-K of |g+e| (EF-accumulated). = per-step optimal\n"
                "                   = magnitude+EF. Headroom ~ 0 (by the principle above).\n\n"
                "FAMILY B - SNR / noise-aware  (the main headroom)\n"
                "  B1 adam_snr      regress/rank by |m|/Vv. Already a feature -> judge can copy\n"
                "                   it; only useful if the TARGET is a richer/offline SNR.\n"
                "  B2 perworker_snr g_agg^2 / (w_var + eps), or use w_signagree directly.\n"
                "                   'Signal = agreement, noise = cross-worker disagreement.'\n"
                "                   BUILDABLE NOW (w_var/w_signagree already logged).\n"
                "  B3 persample_fisher  g_bar^2 / F_jj  (mean^2 / 2nd-moment over per-sample\n"
                "                   grads). The principled SNR/LDA teacher. NEEDS RE-COLLECTION\n"
                "                   (per-sample was off).\n"
                "  B4 multibatch_snr  estimate the 'true' gradient by averaging a window of\n"
                "                   future steps; SNR = mean^2/variance over it. Offline, cheap,\n"
                "                   BUILDABLE NOW from the g_agg series. The classic\n"
                "                   expensive-offline -> cheap-online distillation target."
            ))

        text_page(
            pdf, "The menu (2/2)", subtitle="C: temporal   D: forward   E: counterfactual", body=(
                "FAMILY C - temporal / total-error  (budget ACROSS steps)\n"
                "  C1 window_threshold  replay EF offline on the logged g_agg series, then take\n"
                "                   the globally-optimal single-threshold mask over a WINDOW of\n"
                "                   accumulated vectors (Sahu's total-error optimum). Encodes\n"
                "                   adaptive-K-across-time. BUILDABLE NOW (g_agg + offline EF).\n"
                "  C2 future_persist   how consistently the coord is in magnitude-top-K over the\n"
                "                   next W steps. 'Send the durably-important ones now.'\n\n"
                "FAMILY D - forward contribution  (self-supervised, buildable now)\n"
                "  D1 future_netmove   |sum g_agg over next W|  (magnitude-aware persistence)\n"
                "  D2 future_absmove   sum |g_agg| over next W  (total future activity)\n"
                "  D3 drift_ratio      |sum g| / sum|g|  (sign-consistency, MAGNITUDE-BLIND)\n\n"
                "FAMILY E - counterfactual value  (most aligned, most expensive)\n"
                "  E1 loss_delta    actual downstream loss-decrease over the next few steps from\n"
                "                   SENDING coord j vs dropping it. True 'did it help', but needs\n"
                "                   counterfactual rollouts -> only crude grouped versions are\n"
                "                   affordable. Aspirational.\n\n"
                "SEPARATE CHOICE - prediction FORM (any label above):\n"
                "  binary (in-K / not, BCE) | regression (predict score, MSE) |\n"
                "  LEARN-TO-RANK within (step, layer), optimize recall@K  <- best fit for top-K."
            ))

        text_page(
            pdf, "Recommendation & discipline", subtitle="What to try, in what order", body=(
                "BUILDABLE TODAY (no re-collection), each targets a real headroom axis:\n"
                "   1. B2 perworker_snr   - SNR/disagreement axis, from w_var/w_signagree\n"
                "   2. C1 window_threshold- temporal-budget axis, via offline EF replay\n"
                "   3. B4 multibatch_snr  - offline big-batch SNR teacher to distill\n"
                "Frame as LEARN-TO-RANK within (step, layer); evaluate at recall@K, then the\n"
                "closed-loop accuracy-vs-bytes Pareto against magnitude+EF.\n\n"
                "WORTH A RE-COLLECTION if the above show promise:\n"
                "   B3 persample_fisher - the principled per-sample SNR/LDA teacher.\n\n"
                "THE CROSS-CUTTING DISCIPLINE (do this BEFORE training any judge):\n"
                "   For whichever label L, first check that L's OWN top-K oracle (the label with\n"
                "   full hindsight) beats magnitude+EF at matched K on FashionMNIST.\n"
                "   * oracle beats magnitude -> there is headroom -> distill it into the cheap judge\n"
                "   * oracle cannot beat it  -> the label has no headroom -> switch labels\n"
                "   This falsification test is cheap and local, and settles go/no-go in hours\n"
                "   instead of weeks.\n\n"
                "HONEST FRAMING FOR THE DISCUSSION\n"
                "   Either outcome is a result: (a) an SNR/temporal oracle reveals headroom and we\n"
                "   distill it into a cheap, transferable selector (the win), or (b) even the best\n"
                "   oracle cannot beat magnitude+EF -> a clean, mechanism-backed 'magnitude+EF is\n"
                "   hard to beat, and here is exactly why' result.\n\n"
                "KEY REFERENCES\n"
                "   Sahu et al. 2021 (total-error sparsification, arXiv:2108.00951);\n"
                "   Tsuzuku et al. 2018 (variance-based compression, arXiv:1802.06058);\n"
                "   Karimireddy et al. 2019 (error feedback, arXiv:1901.09847)."
            ))

    print("wrote", OUT)


if __name__ == "__main__":
    main()
