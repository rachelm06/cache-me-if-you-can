"""Answer preservation vs memory: baselines and ablations, as two figures with identical layout and style.

Usage: python paper/make_comparison_figures.py [--multihop hotpotqa|musique]
    ->  paper/figures/baselines.png, paper/figures/ablations.png (and .pdf)

Panels: SQuAD (in distribution), hard needles (titled "Needles"), and one multi-hop set. SQuAD and needles come from
the v4_colab run, the multi-hop set from the multihop run (runs/<name>, else the results/ snapshot). Each method is
shown with its best variant and precision at each budget, as picked by `lkv analyze` (summary_curves.csv for the
baselines and the oracle, summary_ablations.csv for the ablations).

Both figures are drawn by one function on a fixed canvas (no bbox_inches="tight"), so the panels, legend and labels
sit in exactly the same place in each.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from lkv.config import find_run
from lkv.plotting.paper_style import apply_style, ORACLE_NAME, ORACLE_COLOR, INK2, GRID

BUDGETS = [0.05, 0.10, 0.15]
TITLES = {"squad": "SQuAD (in distribution)", "hard_needles": "Needles (OOD)",
          "hotpotqa": "HotpotQA (multi-hop, OOD)", "musique": "MuSiQue (multi-hop, OOD)"}
OURS = ("head-chosen (ours)", "Precision allocator (ours)", "#FF0000", "D")

# (group in the summary CSVs, legend label, color). Every series but ours: dashed line, square marker.
BASELINES = [
    ("KVzip",                               "KVzip",                "#e3895f"),
    ("Expected Attention",                  "Expected Attention",   "#28378e"),
    ("SnapKV-full (whole-document window)", "SnapKV-full",          "#da7cbc"),
    ("KVzip + RD allocation",               "RDKV + KVzip Ranking", "#2f7f3c"),
]
ABLATIONS = [
    ("learned ranking + one precision",                 "(i) Learned ranking only",          "#28378e"),
    ("head-chosen, equal memory per layer",             r"(ii) Fixed $\mu_{l,h}$ per slot",  "#e3895f"),
    ("head's per-document layer split + one precision", "(iii) Learned budgets only",        "#2f7f3c"),
]

# Fixed geometry, shared by both figures (inches / figure fractions).
FIGSIZE = (6.3, 2.6)
ADJUST = dict(left=0.085, right=0.985, top=0.905, bottom=0.30, wspace=0.12)
LW_OURS, LW = 1.8, 1.4
MS_OURS, MS = 5, 4


def load(multihop):
    v4, mh = find_run("v4_colab"), find_run("multihop")
    curves = pd.concat([pd.read_csv(v4 / "summary_curves.csv"), pd.read_csv(mh / "summary_curves.csv")])
    abl = pd.concat([pd.read_csv(v4 / "summary_ablations.csv"), pd.read_csv(mh / "summary_ablations.csv")])
    curves = curves[curves.kind == "main"]
    abl = abl[abl.kind == "allocation ablation"]
    datasets = ["squad", "hard_needles", multihop]
    return curves, abl, datasets


def figure(data, oracle, datasets, series):
    """data: rows (dataset, group, budget, score) holding ours and every series; oracle: the oracle's rows."""
    fig, axes = plt.subplots(1, len(datasets), figsize=FIGSIZE, sharey=True)
    for ax, ds in zip(axes, datasets):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        o = oracle[oracle.dataset == ds].sort_values("budget")
        ax.plot(o.budget, o.score, color=ORACLE_COLOR, ls=(0, (4, 2)), lw=LW, zorder=2)
        c = data[data.dataset == ds]
        for name, _, col in reversed(series):
            s = c[c.group == name].sort_values("budget")
            assert len(s) == len(BUDGETS), f"{ds}: {name!r} has {len(s)} budgets"
            ax.plot(s.budget, s.score, color=col, lw=LW, ls="--", marker="s", ms=MS, mec="white", mew=0.6, zorder=3)
        s = c[c.group == OURS[0]].sort_values("budget")
        ax.plot(s.budget, s.score, color=OURS[2], lw=LW_OURS, marker=OURS[3], ms=MS_OURS, mec="white", mew=0.6,
                zorder=4)
        ax.set_title(TITLES[ds])
        ax.set_xticks(BUDGETS, [f"{b:.0%}" for b in BUDGETS])
        ax.set_xlim(0.044, 0.156)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Answer preservation rate")
    axes[0].set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    axes[len(axes) // 2].set_xlabel("Memory budget (% of the fp16 cache)")

    handles = [Line2D([], [], color=OURS[2], marker=OURS[3], lw=LW_OURS, ms=MS_OURS, mec="white", mew=0.6,
                      label=OURS[1])]
    handles += [Line2D([], [], color=col, marker="s", lw=LW, ls="--", ms=MS, mec="white", mew=0.6, label=lab)
                for _, lab, col in series]
    handles.append(Line2D([], [], color=ORACLE_COLOR, ls=(0, (4, 2)), lw=LW, label="Oracle (sees the questions)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=2.6,
               columnspacing=1.6, labelcolor=INK2)
    fig.subplots_adjust(**ADJUST)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multihop", default="hotpotqa", choices=["hotpotqa", "musique"])
    ap.add_argument("--out", default=str(ROOT / "paper" / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("font:", apply_style())
    curves, abl, datasets = load(args.multihop)
    oracle = curves[curves.group == ORACLE_NAME]
    for stem, data, series in [("baselines", curves, BASELINES), ("ablations", abl, ABLATIONS)]:
        fig = figure(data, oracle, datasets, series)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{stem}.{ext}", dpi=600 if ext == "png" else None)
        plt.close(fig)
        groups = [OURS[0]] + [s[0] for s in series]
        d = data[data.dataset.isin(datasets) & data.group.isin(groups)]
        print(f"\n{stem}:\n", (d.pivot_table(index="group", columns=["dataset", "budget"], values="score") * 100)
              .round(1).reindex(groups).to_string())
    print("\nwrote", out)


if __name__ == "__main__":
    main()
