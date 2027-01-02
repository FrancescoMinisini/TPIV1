"""C(p, -p) against particle number, and where its peak is, for models made by sweep() of 2b.py at r2D = -0.1.

    python size_compare.py EB RUN [RUN ...]

Takes every agp_backflow model with binding energy EB in the runs, samples it afresh (saved as Cp_<tag>.npz, reused if
there), and writes size_compare.png and size_compare.csv in the last run. Reference: Laird et al. Fig. 5, i.e. theory up
to 3+3 and the 6+6 experiment. Peak: maximum of a parabola through the points within FIT p_F of the highest one
(C is even in p, so the points are mirrored at p = 0); its error is a bootstrap over the groups of chains.
"""
import csv
import re
import sys

import matplotlib.pyplot as plt
import numpy as np

import correlation_plots as cp
from ansatz_compare import measure_C
from fig45_compare import load_paper
from runs import find_run

ANSATZ, PER_CHAIN, FIT = "agp_backflow", 120, 0.25


def peak(x, C):
    """Position and height of the maximum of C, in the units of x."""
    x, C = np.concatenate((-x[:0:-1], x)), np.concatenate((C[:0:-1], C))
    top = x[np.argmax(C)]
    near = np.abs(x - top) <= FIT + 1e-9
    a, b, c = np.polyfit(x[near] - top, C[near], 2)
    if a >= 0:
        return abs(top), C.max()
    shift = np.clip(-b/(2*a), -FIT, FIT)
    return abs(top + shift), a*shift**2 + b*shift + c


def main(EB, runs):
    paths = {}
    for run in map(find_run, runs):
        for path in run.glob(f"fig2b_vmc_params_*_EB{EB:g}_{ANSATZ}.npz"):
            paths[int(re.search(r"params_(\d+)\+", path.name)[1])] = path
    paper = load_paper()
    rng, rows, x = np.random.default_rng(0), [], cp.X
    sizes = sorted(paths)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), width_ratios=(3, 2))
    for n, color in zip(sizes, plt.cm.viridis(np.linspace(0, .9, len(sizes)))):
        b = measure_C(paths[n], n, PER_CHAIN)
        C, dC = b.mean(0), b.std(0, ddof=1)/np.sqrt(len(b))
        boot = np.array([peak(x, b[i].mean(0)) for i in rng.integers(len(b), size=(1000, len(b)))])
        p0, C0 = peak(x, C)
        row = dict(n=n, p_peak_over_pF=p0, p_peak_err=boot[:, 0].std(), C_peak_1e2=1e2*C0, C_peak_err_1e2=1e2*boot[:, 1].std())
        ax[0].errorbar(x, 1e2*C, 1e2*dC, fmt="o", ms=4, color=color, lw=1, capsize=2, label=f"{n}+{n}")
        ax[1].errorbar(n, p0, row["p_peak_err"], fmt="o", color=color, capsize=3)
        if (5, EB, f"{n}+{n}") in paper:
            xp, Cp = paper[5, EB, f"{n}+{n}"]
            ax[0].plot(xp, 1e2*Cp, color=color, lw=1.5)
            m = x <= xp[-1]
            diff = C[m] - np.interp(x[m], xp, Cp)
            paper_peak = peak(x[m], np.interp(x[m], xp, Cp))[0]      # the same fit on the same grid
            row.update(paper_p_peak=paper_peak, paper_C_peak_1e2=1e2*Cp.max(), rms_to_paper_1e2=1e2*np.sqrt(np.mean(diff**2)),
                       max_pull=np.max(np.abs(diff)/dC[m]))
            ax[1].plot(n, paper_peak, "_", ms=16, mew=2, color=color)
        rows.append(row)
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    xe, Ce = paper[5, EB, "6+6exp"]
    ax[0].plot(xe, 1e2*Ce, "s:", ms=3, lw=.8, color="0.4", label="6+6 experiment")
    ax[1].plot(6, xe[np.argmax(Ce)], "s", ms=6, color="0.4")
    ax[0].axhline(0, color="0.35", lw=.6)
    ax[0].axvline(1, color="0.35", lw=.8)
    ax[1].axhline(1, color="0.35", lw=.8)
    ax[0].set(xlabel=r"$p/p_F$", ylabel=r"$C^{(2)}(p)\,l_r^4$  [$\times 10^{-2}$]", xlim=(-0.03, 2.4),
              title=rf"$\epsilon_b$ = {EB:g}, $r_{{2D}}/l_r^2$ = $-0.1$: points VMC, lines paper")
    ax[1].set(xlabel=r"$N_\uparrow = N_\downarrow$", ylabel=r"peak position $p/p_F$", ylim=(-0.05, 1.2),
              title="points VMC, bars paper, square experiment")
    ax[0].legend(frameon=False, fontsize=9)
    for a in ax:
        a.grid(alpha=.3, lw=.5)
    fig.tight_layout()
    out = find_run(runs[-1])/"size_compare.png"
    fig.savefig(out, dpi=180)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out}")


if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2:])
