# -*- coding: utf-8 -*-
"""Shared figure style: single-column journal width, Times, colour-blind safe."""
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.4,
    "ytick.major.size": 3.4,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "axes.grid": False,
    "figure.dpi": 140,
    "savefig.dpi": 450,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.borderpad": 0.2,
    "legend.labelspacing": 0.35,
})

C_BLUE = "#31567E"
C_RED = "#A93B32"
C_GREEN = "#3E7A54"
C_ORANGE = "#C0762A"
C_PURPLE = "#6B5A8C"
C_GRAY = "#6E6E6E"
C_LIGHT = "#DCE3EA"
C_TEAL = "#2F7B7B"


def panel_label(ax, s, x=-0.18, y=1.05, fontsize=9):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=fontsize, fontweight="bold")


def pretty(ax, grid=True, top=False, right=False):
    ax.spines["top"].set_visible(top)
    ax.spines["right"].set_visible(right)
    if grid:
        ax.grid(True, ls=":", lw=0.5, color="#B4B4B4", alpha=0.75)
        ax.set_axisbelow(True)


def thin_cbar(cb, label=None, ticksize=6, labelsize=6.6):
    cb.ax.tick_params(labelsize=ticksize, length=2, width=0.6, pad=1.5)
    cb.outline.set_linewidth(0.6)
    if label:
        cb.set_label(label, fontsize=labelsize, labelpad=2)


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)
