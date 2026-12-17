"""Shared print-size styling. Color, marker and fill distinguish methods."""

import matplotlib as mpl
from matplotlib.lines import Line2D

COL = {
    "M0": "#0072B2",
    "M1": "#777777",
    "M2": "#56B4E9",
    "M3": "#AA4499",
    "M4": "#009E73",
    "M5": "#E69F00",
    "M6": "#333333",
    "FIFO": "#882255",
    "LWF": "#CC6677",
    "RESERVOIR": "#44AA99",
    "FedCLASS": "#332288",
    "ReFed": "#8C6D31",
    "ReFed_opt": "#8C6D31",
    "AFFCL": "#AA3377",
    "AFsmall": "#AA3377",
    "H": "#D55E00",
}
MARK = {
    "M0": "o",
    "M1": "v",
    "M2": "^",
    "M3": "x",
    "M4": "s",
    "M5": "D",
    "M6": "P",
    "FIFO": "<",
    "LWF": ">",
    "RESERVOIR": "h",
    "FedCLASS": "*",
    "ReFed": "d",
    "ReFed_opt": "d",
    "AFFCL": "s",
    "AFsmall": "^",
    "H": "X",
}
NAME = {
    "M0": "FedDIA (Ours)",
    "M1": "No replay (M1)",
    "M2": "Frozen + ER (M2)",
    "M3": "Frozen, no ER (M3)",
    "M4": "Plain + ER (M4)",
    "M5": "Adapted DER++ (M5)",
    "M6": "Width 128 + ER (M6)",
    "FIFO": "FIFO ER",
    "LWF": "Fed-LwF",
    "RESERVOIR": "Reservoir ER",
    "FedCLASS": "FedCLASS adapted",
    "ReFed": "Re-Fed original",
    "ReFed_opt": "Re-Fed optimized",
    "AFFCL": "AF-FCL 512",
    "AFsmall": "AF-FCL 16",
    "H": "Classifier-matched plain (H)",
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "lines.linewidth": 1.0,
    "lines.markersize": 5,
    "errorbar.capsize": 2.5,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
    "savefig.facecolor": "white",
    "savefig.pad_inches": 0.02,
}


def apply_style():
    mpl.rcParams.update(STYLE)


def method_handles(keys):
    return [
        Line2D(
            [],
            [],
            color=COL[k],
            marker=MARK[k],
            ls="None",
            ms=5,
            mfc="white" if k == "ReFed" else COL[k],
            mec=COL[k],
            mew=0.9,
            label=NAME[k],
        )
        for k in keys
    ]


def legend(fig, keys, ncol=3, y=0.01):
    return fig.legend(
        handles=method_handles(keys),
        ncol=ncol,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.4,
    )


def panel_label(ax, s):
    ax.text(
        0,
        1.035,
        s,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )


def grid(ax):
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def cap_line(ax, cap, label_y=1.015):
    ax.axvline(cap, color="#555555", lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.text(
        cap,
        label_y,
        "35.49 MiB cap",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=7,
        color="#555555",
        clip_on=False,
    )
