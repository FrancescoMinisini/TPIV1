"""Compare our C(p, -p) with Figs. 4 and 5 of Laird et al., arXiv:2408.17015v2.

Run: python fig45_compare.py      (after fig45_runs.py and correlation_plots.py on its runs)

The paper's curves are read from the vector paths in the PDF, as in fig2b_compare.py:
  fig45_paper.csv     fig, eps_b, curve, x, C        C = C^(2)(p) l_r^4 (the figures show it x 1e2)
                      Fig. 4 (3+3): x = p l_r/hbar, curve = r2D (-0.2, -0.1, -0.05, -0.001) or BCS
                      Fig. 5 (r2D = -0.1): x = p/p_F, curve = 1+1, 2+2, 3+3 (theory) or 6+6exp (experiment)
Ours: every corr_<n>+<n>_EB<eb>_<ansatz>.npz in a run of out/ whose config.json records r2D.
Writes out/fig4_compare.png and out/fig5_compare.png, and prints VMC - paper per curve.
"""
import csv
import json
import re
from pathlib import Path
import numpy as np
import fitz          # PyMuPDF
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from runs import OUT_DIR

HERE = Path(__file__).resolve().parent
PDF, PAPER_CSV = str(HERE/"papers/2023.pdf"), HERE/"fig45_paper.csv"

# Axis calibration from the major tick marks, in PDF points (y grows downwards).
# Fig. 4, page 13, 3 x 2 panels: p l_r = 0 and 5 at the first and last bottom tick of each column,
# C = 0 at the lowest tick of each row (the eps_b = 0 line lies on it), 1e-2 per 63.46 pt.
FIG4_X = ((175.21, 304.49), (322.69, 451.97))    # (p = 0, p = 5), left and right column
FIG4_Y0, FIG4_DY = (240.68, 388.30, 535.91), (240.68-113.76)/2
FIG4_TOP = (107.4, 255.0, 402.6)                 # top edge of each row's frames
FIG4_EB = ((0.0, 0.40), (0.79, 1.20), (1.59, 1.97))
GRAY_DASHES = {0: -0.2, 5: -0.05, 2: -0.001}     # thin gray lines: dash/gap ratio (0 = solid) -> r2D
# Fig. 5, page 15, 3 panels in a column: p/p_F = 0 and 2.4 at the first and last tick, C = 0 at the thin zero line.
FIG5_X = (206.39, 391.81)
FIG5_Y0, FIG5_DY = (193.83, 317.28, 440.73), (193.83-114.80)/2
FIG5_TOP = (106.9, 230.3, 353.8)
FIG5_EB = (0.79, 1.20, 1.97)
FIG5_CURVES = {(1.0, 0.1, 0.2): "1+1", (0.1, 0.4, 1.0): "2+2", (0.2, 0.7, 0.5): "3+3", (0.5, 0.0, 0.5): "6+6exp"}

R2D_COLORS = {-0.001: "#84b9f3", -0.05: "#338ced", -0.1: "#1b64be", -0.2: "#0e3d7e"}   # |r2D|: light -> dark
POP_COLORS = {1: "#A040B0", 2: "#2E8B57", 3: "#4169E1"}     # as in fig2b_compare.py
C_REF = "0.35"                                              # BCS, experiment, p_F


def p_F(n):
    return (8*n)**0.25     # paper eq. (10), units hbar/l_r


def vertices(d):
    """Start point and the end point of every line/Bezier segment of a path."""
    return [d["items"][0][1]] + [item[-1] for item in d["items"]]


def row_of(d, tops):
    """Panel row of a path: its centre lies below the top of that row's frame and above the next."""
    return sum(t < (d["rect"].y0 + d["rect"].y1)/2 for t in tops) - 1


def extract():
    doc, rows = fitz.open(PDF), []
    for d in doc[12].get_drawings():       # Fig. 4
        if d.get("color") is None or len(d["items"]) < 20:   # curves only, not legend, frames, ticks or text
            continue
        color = tuple(round(c, 1) for c in d["color"])
        if color == (1.0, 0.1, 0.2):
            curve = "-0.1"
        elif color == (0.2, 0.7, 0.5):
            curve = "BCS"
        elif color == (0.6, 0.6, 0.6):
            dash = [float(v) for v in d["dashes"].split("]")[0].strip("[ ").split()]
            curve = str(GRAY_DASHES[round(dash[0]/dash[1]) if dash else 0])
        else:
            continue
        col = int(d["rect"].x0 > 313)
        row = row_of(d, FIG4_TOP)
        (x0, x5), y0 = FIG4_X[col], FIG4_Y0[row]
        rows += [(4, FIG4_EB[row][col], curve, 5*(p.x-x0)/(x5-x0), 1e-2*(y0-p.y)/FIG4_DY) for p in vertices(d)]
    for d in doc[14].get_drawings():       # Fig. 5
        color = d.get("color") and tuple(round(c, 1) for c in d["color"])
        if color not in FIG5_CURVES or len(d["items"]) < 5:
            continue
        row = row_of(d, FIG5_TOP)
        (x0, x24), y0 = FIG5_X, FIG5_Y0[row]
        rows += [(5, FIG5_EB[row], FIG5_CURVES[color], 2.4*(p.x-x0)/(x24-x0), 1e-2*(y0-p.y)/FIG5_DY)
                 for p in vertices(d)]
    with open(PAPER_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("fig", "eps_b", "curve", "x", "C"))
        w.writerows((fig, f"{eb:.2f}", c, f"{x:.4f}", f"{C:.6f}") for fig, eb, c, x, C in rows)


def load_paper():
    """(fig, eps_b, curve) -> (x, C), sorted by x."""
    paper = {}
    with open(PAPER_CSV) as f:
        for r in csv.DictReader(f):
            paper.setdefault((int(r["fig"]), float(r["eps_b"]), r["curve"]), []).append((float(r["x"]), float(r["C"])))
    return {k: np.array(sorted(v)).T for k, v in paper.items()}


def load_ours():
    """(n, eps_b, r2D) -> (p/p_F, C, dC), from the runs of out/ that record r2D."""
    ours = {}
    for config in sorted(OUT_DIR.glob("*/config.json")):
        r2D = json.loads(config.read_text()).get("r2D")
        if r2D is None:          # older runs: r2D = -0.001, at other eps_b
            continue
        for f in sorted(config.parent.glob("corr_*.npz")):
            n, _, eb = re.fullmatch(r"corr_(\d+)\+(\d+)_EB([\d.]+)_?\w*\.npz", f.name).groups()
            with np.load(f) as c:
                ours[int(n), float(eb), float(r2D)] = c["p_over_pF"], c["C_p"], c["C_p_err"]
    return ours


def check(paper):
    """The extraction against itself: Fig. 5's 3+3 curve is Fig. 4's red one, with p rescaled by p_F."""
    for eb in FIG5_EB:
        x5, C5 = paper[5, eb, "3+3"]
        x4, C4 = paper[4, eb, "-0.1"]
        dev = np.max(np.abs(C5 - np.interp(x5*p_F(3), x4, C4)))
        print(f"  eps_b={eb}: Fig. 5 3+3 vs Fig. 4 r2D=-0.1, max |difference| = {dev*1e2:.3f}e-2")


def compare(name, x, C, dC, xp, Cp):
    """VMC - paper on our momentum grid, within the paper's range."""
    m = (x >= xp[0]) & (x <= xp[-1])
    diff = C[m] - np.interp(x[m], xp, Cp)
    pull = diff/np.where(dC[m] > 0, dC[m], np.nan)
    print(f"  {name:28s} max paper {Cp.max()*1e2:5.2f}e-2  rms(VMC-paper) {np.sqrt(np.mean(diff**2))*1e2:5.2f}e-2"
          f"  max |VMC-paper|/err {np.nanmax(np.abs(pull)):5.1f}")


def vmc_points(ax, x, C, dC, color, label=None):
    ax.errorbar(x, 1e2*C, 1e2*dC, fmt="o", ms=4, mfc="white", mew=1.2, color=color, capsize=2, lw=1,
                zorder=3, label=label)


def panel_style(ax, eb, pF):
    ax.axhline(0, color=C_REF, lw=.6)
    ax.axvline(pF, color=C_REF, lw=.8)
    ax.text(pF, 0.02, r" $p_F$", color="0.15", transform=ax.get_xaxis_transform(), va="bottom")
    ax.text(0.97, 0.95, rf"$\epsilon_b/(\hbar\omega_r)$ = {eb:.2f}", color="0.15",
            transform=ax.transAxes, ha="right", va="top")
    ax.grid(alpha=.3, lw=.5)


def plot_fig4(paper, ours, out):
    """The paper's curve for a given r2D and eps_b is drawn only where we have a VMC result."""
    print("\nFig. 4 (3+3):")
    r2D_ours = {r2D for n, _, r2D in ours if n == 3}
    fig, axes = plt.subplots(3, 2, figsize=(9, 9), sharex=True, sharey=True)
    for (row, col), ax in np.ndenumerate(axes):
        eb = FIG4_EB[row][col]
        if eb == 0:      # noninteracting: C = 0 exactly; this panel holds the legend
            handles = [Line2D([], [], color=R2D_COLORS[r], lw=2 if r == -0.1 else 1.2,
                              label=rf"$r_{{2D}}/l_r^2$ = {r:g}") for r in sorted(R2D_COLORS) if r in r2D_ours]
            handles += [Line2D([], [], color=C_REF, lw=1, ls="-.", label="BCS limit (paper)"),
                        Line2D([], [], color="0.3", lw=1.2, label="paper (lines)"),
                        Line2D([], [], color="0.3", marker="o", mfc="white", ls="", label="VMC, AGP (points)")]
            ax.legend(handles=handles, frameon=False, loc="center", fontsize=9)
            ax.axhline(0, color=C_REF, lw=.6)
            ax.text(0.97, 0.95, r"$\epsilon_b$ = 0: C = 0", color="0.15", transform=ax.transAxes, ha="right", va="top")
            continue
        xb, Cb = paper[4, eb, "BCS"]
        ax.plot(xb, 1e2*Cb, color=C_REF, lw=1, ls="-.")
        for r2D, color in R2D_COLORS.items():
            if (4, eb, str(r2D)) in paper and (3, eb, r2D) in ours:
                xp, Cp = paper[4, eb, str(r2D)]
                ax.plot(xp, 1e2*Cp, color=color, lw=2 if r2D == -0.1 else 1.2)
                x, C, dC = ours[3, eb, r2D]
                m = x*p_F(3) <= 5
                vmc_points(ax, x[m]*p_F(3), C[m], dC[m], color)
                compare(f"eps_b={eb} r2D={r2D:g}", x*p_F(3), C, dC, xp, Cp)
        panel_style(ax, eb, p_F(3))
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$C^{(2)}(p)\,l_r^4$  [$\times 10^{-2}$]")
    for ax in axes[-1]:
        ax.set_xlabel(r"$p\,l_r/\hbar$")
    axes[0, 0].set(xlim=(0, 5), ylim=(-0.15, 2.2))
    fig.suptitle(r"3+3: VMC vs Laird et al. Fig. 4")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"saved {out}")


def plot_fig5(paper, ours, out):
    print("\nFig. 5 (r2D = -0.1):")
    fig, axes = plt.subplots(3, 1, figsize=(6, 9), sharex=True, sharey=True)
    for ax, eb in zip(axes, FIG5_EB):
        xe, Ce = paper[5, eb, "6+6exp"]
        ax.plot(xe, 1e2*Ce, color=C_REF, lw=.8, ls=":", marker="s", ms=3)
        for n, color in POP_COLORS.items():
            xp, Cp = paper[5, eb, f"{n}+{n}"]
            ax.plot(xp, 1e2*Cp, color=color, lw=1.5)
            if (n, eb, -0.1) in ours:
                x, C, dC = ours[n, eb, -0.1]
                vmc_points(ax, x, C, dC, color)
                compare(f"eps_b={eb} {n}+{n}", x, C, dC, xp, Cp)
        panel_style(ax, eb, 1.0)
        ax.set_ylabel(r"$C^{(2)}(p)\,l_r^4$  [$\times 10^{-2}$]")
    axes[0].legend(handles=[*(Line2D([], [], color=c, lw=1.5, label=f"{n}+{n}") for n, c in POP_COLORS.items()),
                            Line2D([], [], color=C_REF, lw=.8, ls=":", marker="s", ms=3, label="6+6 experiment"),
                            Line2D([], [], color="0.3", lw=1.5, label="paper (lines)"),
                            Line2D([], [], color="0.3", marker="o", mfc="white", ls="", label="VMC, AGP (points)")],
                   frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.88))
    axes[-1].set_xlabel(r"$p/p_F$")
    axes[0].set(xlim=(0, 2.4), ylim=(-0.6, 2.2))
    fig.suptitle(r"VMC vs Laird et al. Fig. 5 ($r_{2D}/l_r^2$ = $-0.1$)")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"saved {out}")


def compare_all():
    """Both figures, from fig45_paper.csv (see extract) and the corr_*.npz in out/."""
    paper = load_paper()
    print(f"paper: {len(paper)} curves, {sum(v.shape[1] for v in paper.values())} points in {PAPER_CSV}")
    check(paper)
    ours = load_ours()
    print(f"VMC curves found: {sorted(ours)}")
    plot_fig4(paper, ours, OUT_DIR/"fig4_compare.png")
    plot_fig5(paper, ours, OUT_DIR/"fig5_compare.png")


if __name__ == "__main__":
    extract()
    compare_all()
