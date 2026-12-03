"""The paper's figure style (from notebooks/paper_figures.ipynb), shared by every figure notebook.

    from lkv.plotting.paper_style import apply_style, SERIES, ORACLE_NAME, ORACLE_COLOR, TITLES, main_comparison
    apply_style()

Fonts: Helvetica from assets/fonts/Helvetica.ttf (licensed, not in git; set LKV_FONT to use another file). The
original notebook registered Helvetica and then overrode it with DejaVu Sans for text; here Helvetica is used for
text and math, as intended. Falls back to DejaVu Sans with a warning if the file is missing.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[3]

# Recessive axes and grid, small type sized for a two-column paper.
INK, INK2, GRID, AXIS = "#191919", "#191919", "#e7e7e7", "#191919"

# One fixed color + marker per method (group name in summary_curves.csv, legend label, color, marker). The order was
# checked for colorblind separation between neighbouring slots; markers keep lines distinguishable in grayscale.
SERIES = [
    ("head-chosen (ours)",                  "Precision allocator (ours)",      "#FF0000", "D"),
    ("KVzip",                               "KVzip",                           "#e3895f", "s"),
    ("Expected Attention",                  "Expected Attention",              "#28378e", "s"),
    ("SnapKV-full (whole-document window)", "SnapKV-full",                     "#da7cbc", "s"),
    ("KVzip + RD allocation",               "RDKV + KVzip Ranking",            "#2f7f3c", "s"),
]
# Optional extra series used by some figures (same palette as the paper notebook's commented-out entries).
EXTRA_SERIES = {
    "RDKV-style": ("RDKV-style", "#ee7fac", "D"),
    "learned ranking + one precision": ("Learned ranking + one precision", "#28378e", "o"),
    "best simple rule": ("Best simple rule", "#ec4647", "o"),
}
ORACLE_NAME, ORACLE_COLOR = "oracle (sees the questions)", "#8a8a8a"
TITLES = {"squad": "SQuAD (in distribution)", "needles": "Needles (OOD)", "hard_needles": "Hard needles (OOD)",
          "hotpotqa": "HotpotQA (multi-hop, OOD)", "musique": "MuSiQue (multi-hop, OOD)"}
BLUE_SEQ = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def font_path():
    for p in (os.environ.get("LKV_FONT"), REPO / "assets/fonts/Helvetica.ttf", Path.cwd() / "Helvetica.ttf"):
        if p and Path(p).exists():
            return str(p)
    return None


def apply_style():
    """Set matplotlib's rcParams to the paper style. Returns the text font's name."""
    fp = font_path()
    name = "DejaVu Sans"
    if fp:
        font_manager.fontManager.addfont(fp)
        name = font_manager.FontProperties(fname=fp).get_name()
    else:
        warnings.warn("Helvetica.ttf not found (assets/fonts/ or LKV_FONT): falling back to DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [name, "DejaVu Sans"], "font.size": 8,
        "mathtext.fontset": "custom", "mathtext.rm": name, "mathtext.it": f"{name}:italic",
        "mathtext.bf": f"{name}:bold", "axes.unicode_minus": False,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlecolor": INK,
        "legend.fontsize": 7, "legend.frameon": False, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts (some venues reject Type 3)
    })
    return name


def main_comparison(curves, datasets, budgets=(0.05, 0.10, 0.15), series=None, titles=None, bands=False,
                    figsize=None, ylabel="Answer preservation rate", xlabel="Memory budget (% of the fp16 cache)"):
    """Answer preservation vs memory, one panel per dataset (the paper's Figure 1 layout).
    curves: summary_curves.csv rows (dataset, group, budget, score, lo, hi)."""
    series = series or SERIES
    titles = {**TITLES, **(titles or {})}
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=figsize or (2.1 * n, 2.35), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, ds in zip(axes, datasets):
        c = curves[curves.dataset == ds]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        o = c[c.group == ORACLE_NAME].sort_values("budget")
        ax.plot(o.budget, o.score, color=ORACLE_COLOR, ls=(0, (4, 2)), lw=1.4, zorder=2)
        for name, _, col, mk in reversed(series):          # reversed so ours is drawn last, on top
            s = c[c.group == name].sort_values("budget")
            ours = name == series[0][0]
            if bands:
                ax.fill_between(s.budget, s.lo, s.hi, color=col, alpha=0.12, lw=0, zorder=1)
            ax.plot(s.budget, s.score, color=col, lw=1.8 if ours else 1.4, marker=mk, ms=5 if ours else 4,
                    mec="white", mew=0.6, zorder=4 if ours else 3, linestyle="-" if ours else "--")
        ax.set_title(titles.get(ds, ds))
        ax.set_xticks(list(budgets), [f"{b:.0%}" for b in budgets])
        pad = 0.06 * (max(budgets) - min(budgets))
        ax.set_xlim(min(budgets) - pad, max(budgets) + pad)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel(ylabel)
    if n % 2:
        axes[n // 2].set_xlabel(xlabel)
    else:                                                   # even number of panels: centre the label under all
        fig.supxlabel(xlabel, fontsize=plt.rcParams["axes.labelsize"], color=INK2, y=0.13)
    axes[0].set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    handles = [Line2D([], [], color=col, marker=mk, lw=2.4 if i == 0 else 1.4, ms=5 if i == 0 else 4,
                      mec="white", mew=0.6, label=lab) for i, (_, lab, col, mk) in enumerate(series)]
    handles.append(Line2D([], [], color=ORACLE_COLOR, ls=(0, (4, 2)), lw=1.4, label="Oracle (sees the questions)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), handlelength=2.2,
               columnspacing=1.2, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
    return fig, axes
