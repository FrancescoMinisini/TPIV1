"""Figures of the report, as vector PDFs in figures/, from the saved results in Project/Project/out (read only).

    python make_figures.py            # all figures; needs only numpy and matplotlib, no GPU

Reference curves: fig2b_paper.csv and fig45_paper.csv, read from the vector graphics of Laird et al.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent/"Project"/"Project"
OUT, FIGURES = CODE/"out", HERE/"figures"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "0.4",
    "lines.linewidth": 1.2, "legend.frameon": False, "mathtext.fontset": "cm", "font.family": "serif",
    "pdf.fonttype": 42})
COLUMN, PAGE = 3.4, 7.0                                 # widths in inches
# One color and marker per ansatz, the same in every figure
ANSATZ = {
    "slater": ("Slater", "0.45", "s"),
    "agp": ("AGP", "#257de0", "o"),
    "agp_pair": ("AGP + pairs", "#f47230", "^"),
    "agp_jastrow": ("AGP + Jastrow", "#00b894", "D"),
    "agp_jastrow_pair": ("AGP + both", "#f2a600", "v"),
    "agp_backflow": ("AGP + both + backflow", "#6a4ce2", "P"),
    "agp_ferminet": ("AGP-FermiNet", "#008a17", "X"),
}
SIZES = {1: "#84b9f3", 2: "#338ced", 3: "#0e3d7e"}      # ordered quantity: light to dark


def p_F(n):
    return (8*n)**0.25


def curves(name, key, x, y):
    data = {}
    with open(CODE/name) as f:
        for r in csv.DictReader(f):
            data.setdefault(key(r), []).append((float(r[x]), float(r[y])))
    return {k: np.array(sorted(v)).T for k, v in data.items()}


def energies(*runs):
    data = {}
    for run in runs:
        with open(OUT/run/"fig2b_vmc.csv") as f:
            for r in csv.DictReader(f):
                data.setdefault((int(r["n_up"]), r["ansatz"]), []).append(
                    (float(r["EB"]), float(r["energy"]), float(r["error"])))
    return {k: np.array(sorted(v)).T for k, v in data.items()}


def correlator(run, n, ansatz, EB="1.97"):
    """p/p_F, C and its standard error over the groups of chains."""
    with np.load(OUT/run/f"Cp_{n}+{n}_EB{EB}_{ansatz}.npz") as d:
        b = d["blocks"]
        return d["p_over_pF"], b.mean(0), b.std(0, ddof=1)/np.sqrt(len(b))


def save(fig, name):
    fig.savefig(FIGURES/name, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    print("saved", FIGURES/name)


def fig_energies():
    paper = curves("fig2b_paper.csv", lambda r: (int(r["n"]), r["state"]), "EB", "energy")
    vmc = energies("2026-12-22_001724", "fig2b_agp_extensions")
    fig, ax = plt.subplots(1, 3, figsize=(PAGE, 2.5), layout="constrained")
    for n in (1, 2, 3):
        ax[0].plot(*paper[n, "GS"], color="0.35", lw=1, label="Laird et al." if n == 1 else None)
        eb, E, dE = vmc[n, "agp_jastrow_pair"]
        label, color, marker = ANSATZ["agp_jastrow_pair"]
        ax[0].errorbar(eb, E, dE, fmt=marker, ms=4, color=color, label=label if n == 1 else None)
        ax[0].text(.07, paper[n, "GS"][1][0] + .25, f"{n}+{n}")
    ax[0].set(xlabel=r"$\epsilon_b/\hbar\omega_r$", ylabel=r"$E/\hbar\omega_r$", ylim=(-.3, 11))
    ax[0].legend(loc="upper right")
    for a, n in zip(ax[1:], (2, 3)):
        for name in ("slater", "agp", "agp_pair", "agp_jastrow", "agp_jastrow_pair"):
            label, color, marker = ANSATZ[name]
            eb, E, dE = vmc[n, name]
            a.errorbar(eb, E - np.interp(eb, *paper[n, "GS"]), dE, marker=marker, ms=4, color=color, label=label)
        a.axhline(0, color="0.35", lw=.8)
        a.set(xlabel=r"$\epsilon_b/\hbar\omega_r$", ylabel=r"$(E-E_{\rm ref})/\hbar\omega_r$", title=f"{n}+{n}")
        a.title.set_fontsize(8)
    ax[1].legend(loc="upper left")
    for a, s in zip(ax, "abc"):
        a.set_title(f"({s})", loc="left", fontsize=8)
    save(fig, "energies.pdf")


def fig_ansatz():
    paper = curves("fig45_paper.csv", lambda r: (int(r["fig"]), float(r["eps_b"]), r["curve"]), "x", "C")
    xp, Cp = paper[4, 1.97, "-0.1"]
    fig, ax = plt.subplots(2, 1, figsize=(COLUMN, 3.9), sharex=True, height_ratios=(3, 2), layout="constrained")
    ax[0].plot(xp, 100*Cp, color="0.35", lw=1.6, label="Laird et al.")
    for run, name in (("ansatz_3+3_classical", "agp"), ("ansatz_3+3_nqs", "agp_jastrow_pair"),
                      ("ansatz_3+3_nqs", "agp_backflow"), ("ansatz_3+3_nqs", "agp_ferminet")):
        x, C, dC = correlator(run, 3, name)
        p, label, color, marker = x*p_F(3), *ANSATZ[name]
        m = p <= xp[-1]
        for a, y in ((ax[0], C[m]), (ax[1], C[m] - np.interp(p[m], xp, Cp))):
            a.errorbar(p[m], 100*y, 100*dC[m], marker=marker, ms=3, lw=.8, elinewidth=.6, color=color, label=label)
    ax[1].axhline(0, color="0.35", lw=1)
    for a in ax:
        a.axvline(p_F(3), color="0.6", lw=.6)
    ax[0].text(p_F(3) + .05, .04, r"$p_F$")
    ax[0].set(ylabel=r"$100\,C^{(2)}(p)\,l_r^4$", xlim=(-.1, 5))
    ax[1].set(xlabel=r"$p\,l_r/\hbar$", ylabel="VMC $-$ reference")
    ax[0].legend(loc="upper right")
    save(fig, "ansatz_correlator.pdf")


def fig_sizes():
    paper = curves("fig45_paper.csv", lambda r: (int(r["fig"]), float(r["eps_b"]), r["curve"]), "x", "C")
    fig, ax = plt.subplots(figsize=(COLUMN, 2.6), layout="constrained")
    for n, marker in zip(SIZES, "osD"):
        xp, Cp = paper[5, 1.97, f"{n}+{n}"]
        x, C, dC = correlator("sizes_EB1.97_1-3", n, "agp_backflow")
        ax.plot(xp, 100*Cp, color=SIZES[n], lw=1)
        ax.errorbar(x, 100*C, 100*dC, fmt=marker, ms=3, elinewidth=.6, color=SIZES[n], label=f"{n}+{n}")
    xe, Ce = paper[5, 1.97, "6+6exp"]
    ax.plot(xe, 100*Ce, "x", ms=3, color="#f47230", label="6+6, experiment")
    ax.axvline(1, color="0.6", lw=.6)
    ax.axhline(0, color="0.6", lw=.6)
    ax.set(xlabel=r"$p/p_F$", ylabel=r"$100\,C^{(2)}(p)\,l_r^4$", xlim=(-.03, 2.4), ylim=(-.35, 2.75))
    ax.legend(loc="upper right", ncol=2)
    save(fig, "size_correlator.pdf")


if __name__ == "__main__":
    fig_energies()
    fig_ansatz()
    fig_sizes()
