# Convergence plot for optimize_jastrow (vmc_core and vmc_core_netket): energy and its error at every iteration.
#   left : all iterations
#   right: last half, zoomed, where the energy should only fluctuate; the dashed line is the mean of the last quarter
import matplotlib.pyplot as plt
import numpy as onp

COLOR = "#257de0"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _curve(ax, it, E, err):
    ax.fill_between(it, E - err, E + err, color=COLOR, alpha=0.2, linewidth=0)
    ax.plot(it, E, color=COLOR, linewidth=1.5, marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.8)


def plot_optimization(energies, title="", show=True):
    """energies: (n_iter, 2) array of (energy, error of the mean) per iteration, as returned by optimize_jastrow."""
    E, err = onp.asarray(energies, dtype=float).T
    n = len(E)
    it = onp.arange(1, n + 1)
    half = n // 2
    tail = E[-max(1, n // 4):]
    E_tail = tail.mean()
    err_tail = tail.std(ddof=1) / onp.sqrt(len(tail)) if len(tail) > 1 else err[-1]

    fig, (ax_all, ax_end) = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    _curve(ax_all, it, E, err)
    _curve(ax_end, it[half:], E[half:], err[half:])
    ax_end.axhline(E_tail, color=INK_2, linewidth=1, linestyle="--")
    ax_end.set_title(f"- - mean of last {len(tail)}: E = {E_tail:.4f} ± {err_tail:.4f}", color=INK, fontsize=9, loc="right")
    for ax, sub in ((ax_all, "all iterations"), (ax_end, f"iterations {half + 1}-{n}")):
        _style(ax)
        ax.set_xlabel("iteration", color=INK_2)
        ax.set_title(sub, color=INK_2, fontsize=10, loc="left")
    ax_all.set_ylabel(r"$E$  [$\hbar\omega$]", color=INK_2)
    fig.suptitle(f"Jastrow optimization{': ' + title if title else ''}", color=INK, fontsize=11, x=0.01, ha="left")
    if show:
        plt.show()
    return fig
