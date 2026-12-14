"""Compare our VMC ground-state energies with Fig. 2(b) of Laird et al., arXiv:2408.17015v2.

Run: python fig2b_compare.py [run]    run: a folder name in out/ or a path; default the newest run

The paper's curves are read from the vector paths in the PDF (no digitizing by eye):
  fig2b_paper.csv          paper data: n (= N_up = N_down), state (GS / 1ES), EB, energy
  <run>/fig2b_compare.png  our VMC (<run>/fig2b_vmc.csv) on top of the paper's ground state,
                           plus the difference VMC - paper
"""
import csv
import sys
from pathlib import Path
import numpy as np
import fitz          # PyMuPDF
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from runs import find_run

HERE = Path(__file__).resolve().parent
PDF, PAPER_CSV = str(HERE/"2408.17015v2.pdf"), HERE/"fig2b_paper.csv"
PDF_COLORS = {1: (0.5, 0.0, 0.5), 2: (0.2, 0.7, 0.5), 3: (0.1, 0.4, 1.0)}   # line colors in the PDF
COLORS = {1: "#A040B0", 2: "#2E8B57", 3: "#4169E1"}                         # purple, green, blue (CVD-checked)

# Panel (b) is on page 8. Axis calibration from its major tick marks, in PDF points:
#   x: EB = 0, 0.5, ..., 2   at x = 204.78, 251.11, 297.45, 343.78, 390.12
#   y: E  = 0, 2, ..., 12    at y = 346.43, 327.35, ..., 231.89
X0, X2 = 204.78, 390.12
Y0, Y12 = 346.43, 231.89


def extract():
    """Vertices of the six colored polylines of panel (b), converted to (EB, E)."""
    page = fitz.open(PDF)[7]
    rows = []
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("color") is None or not (225 < r.y0 and r.y1 < 352):   # panel (b) only
            continue
        color = tuple(round(c, 1) for c in d["color"])
        n = next((k for k, c in PDF_COLORS.items() if c == color), None)
        if n is None:
            continue
        state = "GS" if d["dashes"].startswith("[]") else "1ES"         # solid / dashed
        points = [d["items"][0][1]] + [item[2] for item in d["items"]]
        rows += [(n, state, 2*(p.x-X0)/(X2-X0), 12*(Y0-p.y)/(Y0-Y12)) for p in points]
    with open(PAPER_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("n", "state", "EB", "energy"))
        w.writerows((n, s, f"{eb:.4f}", f"{e:.4f}") for n, s, eb, e in rows)
    return rows


def load_paper():
    paper = {}
    with open(PAPER_CSV) as f:
        for r in csv.DictReader(f):
            paper.setdefault((int(r["n"]), r["state"]), []).append((float(r["EB"]), float(r["energy"])))
    return {k: np.array(sorted(v)).T for k, v in paper.items()}       # (n, state) -> (EB, E)


def load_vmc(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["source"] == "VMC"]
    return {n: np.array([(float(r["EB"]), float(r["energy"]), float(r["error"]))
                         for r in rows if int(r["n_up"]) == n]).T for n in (1, 2, 3)}


def check(paper):
    """Sanity checks of the extraction against values known exactly."""
    for n in (1, 2, 3):
        for state, E0 in (("GS", 2+4*(n-1)), ("1ES", 4+4*(n-1))):   # noninteracting: 2, 6, 10 and +2
            eb, e = paper[n, state]
            print(f"  {n}+{n} {state:3s} at EB=0: {e[0]:.3f} (exact {E0})")
    eb, e = paper[1, "GS"]
    print(f"  1+1 GS vs exact 2-EB: max deviation {np.max(np.abs(e-(2-eb))):.3f}")


def plot(paper, vmc, out):
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True,
                                  gridspec_kw=dict(height_ratios=(2, 1)))
    print(f"\n  {'':4s} {'EB':>4s} {'VMC':>16s} {'paper':>7s} {'VMC-paper':>10s}")
    for k, n in enumerate((1, 2, 3)):
        c = COLORS[n]
        eb, e = paper[n, "GS"]
        ax.plot(eb, e, color=c, lw=1.5)
        ax.text(0.04, e[0]+0.35, f"{n}+{n}", color="0.15")             # direct label at the line start
        if vmc[n].size == 0:                                            # population not in this run
            continue
        x, E, dE = vmc[n]
        ax.errorbar(x, E, yerr=dE, fmt="o", color=c, ms=5, mfc="white", mew=1.5, capsize=2)
        diff = E - np.interp(x, eb, e)
        axr.errorbar(x+0.025*(k-1), diff, yerr=dE, fmt="o-", color=c, ms=4, lw=1, capsize=2,
                     label=f"{n}+{n}")                                  # small x offset: no overlap
        for xi, Ei, dEi, di in zip(x, E, dE, diff):
            print(f"  {n}+{n} {xi:4.1f} {Ei:8.4f} ± {dEi:.4f} {Ei-di:7.3f} {di:+10.4f}")
    ax.set(ylabel=r"$E_{GS}/(\hbar\omega_r)$", xlim=(0, 2.05), ylim=(0, 11.2))
    ax.legend(handles=[Line2D([], [], color="0.3", lw=1.5, label="Laird et al. (paper, Fig. 2b)"),
                       Line2D([], [], color="0.3", marker="o", mfc="white", mew=1.5, ls="",
                              label="VMC (error bars smaller than symbols)")],
              frameon=False, loc="upper right")
    axr.axhline(0, color="0.35", lw=0.8)
    axr.set(xlabel=r"$\epsilon_b/(\hbar\omega_r)$", ylabel=r"VMC $-$ paper")
    axr.legend(frameon=False, ncol=3, loc="upper left")
    for a in (ax, axr):
        a.grid(alpha=.3, lw=.5)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    run = find_run(sys.argv[1] if len(sys.argv) > 1 else None)
    extract()
    paper = load_paper()
    print(f"extracted {sum(v.shape[1] for v in paper.values())} points -> {PAPER_CSV}")
    check(paper)
    plot(paper, load_vmc(run/"fig2b_vmc.csv"), run/"fig2b_compare.png")
