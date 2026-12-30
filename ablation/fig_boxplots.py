"""Figure 2 (c-index boxplots) and Supplementary Figure 4 (paired test differences).

Reads ablation/results/*.csv and writes PDF and PNG files to ablation/figures/.
Run inside the container:

    ./run.sh "python ablation/fig_boxplots.py"
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import numpy as np
import pandas as pd
from scipy import stats

LOGS = Path(__file__).parent / "results"
OUT_DIR = Path(__file__).parent / "figures"
INK, MUTED = "#1a1a19", "#8a8980"
RAMP = {"cc": ["#9cc3dc", "#3a7ca5", "#1d4560"], "ph": ["#e6a3a5", "#c44e52", "#6e2427"]}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False})


def load(name):
    return pd.read_csv(LOGS / f"{name}.csv").sort_values(["seed", "fold"]).c_index.to_numpy()


def save(fig, name):
    OUT_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    print("saved", OUT_DIR / name)


def boxplots():
    cfg = [("CoxPH 4L\npolynomial", "ph4_k{}", "ph", False), ("CoxPH 4L\nexact", "ph4_exact_k{}", "ph", True),
           ("CoxCC 2L\npolynomial", "cc2_k{}", "cc", False), ("CoxCC 2L\nexact", "cc2_exact_k{}", "cc", True)]

    def draw(ax, pos, vals, col, hollow):
        bp = ax.boxplot(vals, positions=pos, widths=.62, patch_artist=True, showfliers=True,
                        medianprops=dict(color="white", lw=1.6), flierprops=dict(ms=3, markeredgecolor=MUTED),
                        whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        for b, m, c in zip(bp["boxes"], bp["medians"], col):
            if hollow:
                b.set(facecolor="white", edgecolor=c, lw=1.6)
                m.set(color=c)
            else:
                b.set(facecolor=c, edgecolor=c)
        for p, v in zip(pos, vals):
            ax.text(p, .775, f"{100 * np.median(v):.1f}", ha="center", va="bottom", rotation=90, fontsize=10, color=INK)

    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    draw(ax, [-2], [load("baseline")], ["#808080"], False)
    for i, (_, p, key, exact) in enumerate(cfg):
        draw(ax, [4 * i, 4 * i + 1, 4 * i + 2], [load(p.format(k)) for k in (1, 10, 50)], RAMP[key], exact)
    ax.set_xticks([-2] + [4 * i + j for i in range(len(cfg)) for j in range(3)])
    ax.set_xticklabels(["1"] + ["1", "10", "50"] * len(cfg), fontsize=10, color=INK)
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for i, c in enumerate(cfg):
        ax.text(4 * i + 1, -.17, c[0], transform=tr, ha="center", va="top", fontsize=10)
    ax.text(-2, -.17, "PiDeeL\nbaseline", transform=tr, ha="center", va="top", fontsize=10)
    ax.text(-2.9, -.05, "$K$", transform=tr, ha="right", va="top", fontsize=10, color=INK)
    ax.set_ylabel("test c-index", fontsize=12)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylim(.55, .81)
    ax.grid(axis="y", alpha=.3)
    ax.set_title("Median (%) above each box", fontsize=11)
    save(fig, "boxplot_federated")


def test_differences():
    pairs = [("CoxCC − CoxPH", "cc2_k{}", "ph4_k{}", INK),
             ("CoxCC: polynomial − exact", "cc2_k{}", "cc2_exact_k{}", RAMP["cc"][1]),
             ("CoxPH: polynomial − exact", "ph4_k{}", "ph4_exact_k{}", RAMP["ph"][1])]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.axvspan(-.01, .01, color="#ecebe6", zorder=0)
    ax.axvline(0, color=MUTED, lw=.8)
    y, ticks = 0, []
    for name, a, b, c in pairs:
        for k in (1, 10, 50):
            d = load(a.format(k)) - load(b.format(k))
            h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            ax.errorbar(d.mean(), y, xerr=h, fmt="o", color=c, ms=4, capsize=2, lw=1.2)
            ticks.append((y, f"{name}, $K$ = {k}"))
            y -= 1
        y -= .6
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.set_xlabel("paired difference in test c-index (mean and 95% CI, 15 runs)")
    ax.set_xlim(-.02, .02)
    ax.text(0, .9, "equivalence margin ±0.01", ha="center", color=MUTED, fontsize=8)
    save(fig, "supp_test_differences")


if __name__ == "__main__":
    boxplots()
    test_differences()
