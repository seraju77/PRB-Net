"""Result figures of the README from the saved predictions.

    python scripts/plot_results.py                             # writes assets/performance.png and assets/robustness.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from analyze import INTERVALS, load, performance, threshold_stability  # noqa: E402
from prbnet import metrics as M  # noqa: E402
from prbnet.config import METHOD_NAMES  # noqa: E402

RED, INK, GREY, LIGHT = "#C8102E", "#222222", "#8A94A3", "#D5DAE0"
LINES = {"prb_net": (RED, "-", 2.4), "average_pooling": (INK, "-", 1.2), "siamese": ("#5B4B9A", "--", 1.2),
         "plain_encoder": ("#1B7F8C", ":", 1.6), "fcn": ("#B7791F", "-.", 1.3), "gradient_boosting": ("#2E8B57", (0, (5, 2)), 1.3)}
FONT = next((f for f in ("Liberation Sans", "Arial") if f in {x.name for x in font_manager.fontManager.ttflist}), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 10, "axes.titlesize": 11,
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 200})


def letter(ax, text):
    ax.text(-0.02, 1.07, text, transform=ax.transAxes, fontweight="bold", fontsize=13, ha="right")


def performance_figure(test, keys, table):
    y = test.y.values
    fig, ax = plt.subplots(1, 3, figsize=(13.6, 4.3), width_ratios=[1.1, 1, 1.15], layout="constrained")
    for k in [k for k in LINES if k in keys][::-1]:
        fpr, tpr, _ = roc_curve(y, test[k])
        c, ls, lw = LINES[k]
        ax[0].plot(fpr, tpr, color=c, ls=ls, lw=lw, label=f"{METHOD_NAMES[k]} ({M.auroc(y, test[k]):.3f})")
    ax[0].set(xlim=(0, 0.5), ylim=(0.6, 1.005), xlabel="False positive rate", ylabel="True positive rate", title="ROC, official test set")
    h, l = ax[0].get_legend_handles_labels()
    ax[0].legend(h[::-1], l[::-1], loc="lower right", fontsize=8.5, title="AUROC", title_fontsize=8.5)

    t = table.sort_values("challenge_score").reset_index(drop=True)
    first = t.method == METHOD_NAMES["prb_net"]
    for a in ax[1:]:
        a.set_yticks(range(len(t)), t.method)
        a.tick_params(axis="y", length=0)
    ax[1].barh(t.index, t.challenge_score, color=np.where(first, RED, LIGHT), height=0.68)
    ax[1].errorbar(t.challenge_score, t.index, xerr=[t.challenge_score - t.score_low, t.score_high - t.challenge_score],
                   fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
    for i, r in t.iterrows():
        ax[1].text(3, i, f"{r.challenge_score:.1f}", va="center", fontsize=9, color="white" if first[i] else INK, fontweight="bold" if first[i] else None)
    ax[1].set(xlim=(0, 100), xlabel="Challenge score (95% interval)", title="Score at the development threshold")

    ax[2].barh(t.index, 100 * t.specificity, color=np.where(first, RED, LIGHT), height=0.68)
    for i, r in t.iterrows():
        ax[2].text(3, i, f"{100 * r.specificity:.1f}%", va="center", fontsize=9, color="white" if first[i] else INK, fontweight="bold" if first[i] else None)
        ax[2].text(101, i, f"{int(r.fn)} missed", va="center", fontsize=9, color=RED if first[i] else INK)
    ax[2].set(xlim=(0, 118), xlabel="False alarms removed (%)", title=f"Alarms removed, and true alarms missed of {int(y.sum())}")
    ax[2].set_xticks([0, 25, 50, 75, 100])
    for a, s in zip(ax, "abc"):
        letter(a, s)
    return fig


def robustness_figure(dev, test, keys):
    table, scores = threshold_stability(dev, test, keys)
    order = [k for k in np.argsort(-np.median(scores, 0))]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.0), width_ratios=[1, 1.9], layout="constrained")
    y, p = dev.y.values, dev["prb_net"].values
    grid = np.linspace(0.02, 0.7, 120)
    ax[0].axvspan(*table.loc[keys.index("prb_net"), ["threshold_low", "threshold_high"]], color=RED, alpha=0.13, lw=0, label="95% range of the threshold")
    ax[0].plot(grid, [M.challenge_score(y, p >= g) for g in grid], color=RED, lw=2.2, label="Development set")
    ax[0].plot(grid, [M.challenge_score(test.y.values, test["prb_net"].values >= g) for g in grid], color=INK, lw=1.4, ls="--", label="Official test set")
    ax[0].axvline(table.loc[keys.index("prb_net"), "threshold"], color=RED, lw=1, ls=":", label="Selected threshold")
    ax[0].set(ylim=(60, 95), xlabel="Decision threshold", ylabel="Challenge score", title="PRB-Net across thresholds")
    ax[0].legend(loc="lower right", fontsize=8.5)
    box = ax[1].boxplot([scores[:, k] for k in order], widths=0.6, showfliers=False, whis=(2.5, 97.5), patch_artist=True,
                        medianprops=dict(color=INK, lw=1.4))
    for b, k in zip(box["boxes"], order):
        b.set(facecolor="#F2A9B4" if keys[k] == "prb_net" else LIGHT, edgecolor=RED if keys[k] == "prb_net" else INK)
    ax[1].set_xticks(range(1, len(order) + 1), [METHOD_NAMES[keys[k]] for k in order], rotation=32, ha="right")
    ax[1].set(ylabel="Test Challenge score", title="Test score when the threshold is selected again on resampled development records")
    for a, s in zip(ax, "ab"):
        letter(a, s)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=ROOT / "results" / "predictions")
    ap.add_argument("--out", default=ROOT / "assets")
    args = ap.parse_args()
    dev, test, keys = load(args.predictions)
    decisions = {k: test[k].values >= M.select_threshold(dev.y.values, dev[k].values) for k in keys}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    performance_figure(test, keys, performance(test, keys, decisions, *INTERVALS["test"])).savefig(out / "performance.png")
    robustness_figure(dev, test, keys).savefig(out / "robustness.png")
    plt.close("all")


if __name__ == "__main__":
    main()
