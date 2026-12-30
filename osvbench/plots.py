"""Figures of the paper: Fig. 6 and 7 (meta-analysis) and Fig. 9, 10 and 11 (benchmark)."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_curve

from . import BASELINE_NAMES, BASELINES, DATASETS
from .metrics import per_writer_eer, pool

STYLE = {"B1": ("o", "-", "#444444"), "B2": ("s", "-", "#2b6cb0"),
         "B3": ("^", "--", "#c05621"), "B4": ("D", ":", "#2f855a")}


def set_style():
    matplotlib.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def short(d):
    return d.replace("BHSig260-", "BHSig260 ")


def fig_eer_vs_k(G, path):
    """Fig. 9: EER_global against the number of references, with 95% bootstrap intervals."""
    set_style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, layout="constrained")
    for i, (ax, d) in enumerate(zip(axs, DATASETS)):
        for b in BASELINES:
            s = G[(G.dataset == d) & (G.baseline == b)].sort_values("k"); m, ls, c = STYLE[b]
            ax.errorbar(s.k, s.EERg, yerr=[s.EERg - s.lo, s.hi - s.EERg], marker=m, ls=ls, color=c,
                        ms=4, lw=1, capsize=2, label=BASELINE_NAMES[b])
        ax.set_xticks([1, 5, 10]); ax.set_xlabel("Reference signatures, k"); ax.set_title(short(d))
        ax.grid(axis="y", lw=0.3, color="#ddd"); panel_letter(ax, "abc"[i]); ax.margins(x=0.08)
    axs[0].set_ylabel("EER$_{global}$, skilled (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(path); plt.close(fig)


def fig_det(scores5, path):
    """Fig. 10: DET curves (normal-deviate axes) with k = 5 and skilled forgeries as impostors."""
    set_style()
    ticks = [1, 2, 5, 10, 20, 40]; tz = norm.ppf(np.array(ticks) / 100)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True, layout="constrained")
    for i, (ax, d) in enumerate(zip(axs, DATASETS)):
        for b in BASELINES:
            S = scores5[(b, d)]; y, s = pool(S, sorted(S)); fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
            ok = (fpr > 0.002) & (fpr < 0.6) & (fnr > 0.002) & (fnr < 0.6); m, ls, c = STYLE[b]
            ax.plot(norm.ppf(fpr[ok]), norm.ppf(fnr[ok]), ls=ls, color=c, lw=1.2, label=BASELINE_NAMES[b])
        ax.plot(tz[[0, -1]], tz[[0, -1]], color="#bbb", lw=0.6)
        ax.set_xticks(tz); ax.set_xticklabels(ticks); ax.set_yticks(tz); ax.set_yticklabels(ticks)
        ax.set_xlim(tz[0], tz[-1]); ax.set_ylim(tz[0], tz[-1])
        ax.set_xlabel("FAR, skilled (%)"); ax.set_title(short(d))
        ax.grid(lw=0.3, color="#ddd"); panel_letter(ax, "abc"[i])
    axs[0].set_ylabel("FRR (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(path); plt.close(fig)


def fig_per_writer(scores5, path):
    """Fig. 11: distribution of the per-writer EER with k = 5."""
    set_style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True, layout="constrained")
    for i, (ax, d) in enumerate(zip(axs, DATASETS)):
        vals = [per_writer_eer(scores5[(b, d)]) for b in BASELINES]
        bp = ax.boxplot(vals, widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", lw=1.2))
        for p_, b in zip(bp["boxes"], BASELINES):
            p_.set_facecolor(STYLE[b][2]); p_.set_alpha(0.25)
        for j, v in enumerate(vals):
            xs = j + 1 + np.linspace(-0.22, 0.22, len(v))[np.argsort(np.argsort(v))]
            ax.scatter(xs, v, s=2.5, color=STYLE[BASELINES[j]][2], alpha=0.6, lw=0)
        ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(BASELINES)
        ax.set_title(f"{short(d)} (n = {len(vals[0])})")
        ax.grid(axis="y", lw=0.3, color="#ddd"); panel_letter(ax, "abc"[i])
    axs[0].set_ylabel("Per-writer EER (%)")
    fig.savefig(path); plt.close(fig)


def fig_reported_eer(M, path):
    """Fig. 3: reported EER against publication year; colour shows the threshold type."""
    from matplotlib.lines import Line2D
    set_style()
    matplotlib.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5})
    d = M["eer"]; d = d[d.primary == 1]; q = M["pair"]
    C = {"not stated": "#7a7a7a", "user": "#2a6ab0", "global": "#c0501a"}
    f, ax = plt.subplots(1, 4, figsize=(7.16, 2.25), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.1, 1, .75]))
    rng = np.random.default_rng(1)

    def pts(a, x):
        for (t, th), g in x.groupby(["type", "threshold"]):
            j = rng.uniform(-.25, .25, len(g))
            a.scatter(g.year + j, g.eer.clip(lower=.3), s=17, marker="o" if t == "WD" else "^",
                      facecolor=C[th] if t == "WD" else "white", edgecolor=C[th], lw=.9, zorder=3)

    for a, ds, l in zip(ax, ["GPDS", "CEDAR", "MCYT-75"], "abc"):
        x = d[d.dataset == ds]; pts(a, x); n = len(x)
        for lo, hi, sel in ((2003, 2016.5, x.year < 2017), (2016.5, 2024, x.year >= 2017)):
            a.plot([lo, hi], [x[sel].eer.median()] * 2, "--", c="k", lw=.8)
        a.axvline(2016.5, c=".75", lw=.6)
        if ds == "CEDAR":
            y = q[q.dataset == ds]; pts(a, y); n = f"{n} + {len(y)}"
        a.set_title(f"({l}) {ds} (n = {n})", loc="left"); a.set_xlim(2003, 2027)
        a.set_xticks([2005, 2010, 2015, 2020, 2025]); a.set_xlabel("Year")
    a = ax[3]; y = q[q.dataset.str.startswith("BHS")]
    for ds, off, m in (("BHSig260-B", -.12, "s"), ("BHSig260-H", .12, "D")):
        g = y[y.dataset == ds]
        a.scatter(g.year + off, g.eer, s=15, marker=m, facecolor="white" if m == "D" else C["global"],
                  edgecolor=C["global"], lw=.9)
    a.set_title(f"(d) BHSig260 (n = {len(y)})", loc="left"); a.set_xlim(2018, 2027)
    a.set_xticks([2019, 2022, 2025]); a.set_xlabel("Year")
    ax[0].set_yscale("log"); ax[0].set_ylim(.25, 32); ax[0].set_yticks([.3, 1, 3, 10, 30])
    ax[0].set_yticklabels(["0*", "1", "3", "10", "30"]); ax[0].minorticks_off(); ax[0].set_ylabel("Reported EER (%)")
    for a in ax:
        a.grid(axis="y", lw=.4, c=".9")
    K = lambda m, fc, ec, l: Line2D([], [], marker=m, ls="", mfc=fc, mec=ec, ms=4.5, label=l)
    h = [K("o", "k", "k", "WD"), K("^", "w", "k", "WI"), K("s", C["user"], C["user"], "user threshold"),
         K("s", C["not stated"], C["not stated"], "threshold not stated"),
         K("s", C["global"], C["global"], "global threshold, pair protocol"),
         K("s", "k", "k", "(d) Bengali"), K("D", "w", "k", "(d) Hindi")]
    f.legend(handles=h, ncol=7, loc="lower center", frameon=False, fontsize=7, handletextpad=.1, columnspacing=1)
    f.tight_layout(rect=(0, .07, 1, 1), w_pad=.6)
    f.savefig(path, bbox_inches=None); plt.close(f)
