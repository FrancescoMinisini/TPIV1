"""Compare our VMC ground-state energies with Fig. 2(b) of Laird et al., arXiv:2408.17015v2.

Run: python fig2b_compare.py [run ...]    run: a folder name in out/ or a path; default the newest run
     Several runs share one plot, saved in the last one.

The paper's curves are read from the vector paths in the PDF (no digitizing by eye):
  fig2b_paper.csv          paper data: n (= N_up = N_down), state (GS / 1ES), EB, energy
  <run>/fig2b_compare.png  our VMC (fig2b_vmc.csv of each run) on top of the paper's ground state,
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
PDF, PAPER_CSV = str(HERE/"papers/2023.pdf"), HERE/"fig2b_paper.csv"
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


def load_vmc(paths):
    """(ansatz, n) -> (EB, E, dE), sorted by EB, from one or more runs; a later run replaces an earlier
    one where both have the same model. Runs older than the ansatz column were all AGP."""
    vmc = {}
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["source"] == "VMC":
                    vmc.setdefault((r.get("ansatz") or "agp", int(r["n_up"])), {})[float(r["EB"])] = (
                        float(r["energy"]), float(r["error"]))
    return {k: np.array([(eb, *v[eb]) for eb in sorted(v)]).T for k, v in vmc.items()}


def check(paper):
    """Sanity checks of the extraction against values known exactly."""
    for n in (1, 2, 3):
        for state, E0 in (("GS", 2+4*(n-1)), ("1ES", 4+4*(n-1))):   # noninteracting: 2, 6, 10 and +2
            eb, e = paper[n, state]
            print(f"  {n}+{n} {state:3s} at EB=0: {e[0]:.3f} (exact {E0})")
    eb, e = paper[1, "GS"]
    print(f"  1+1 GS vs exact 2-EB: max deviation {np.max(np.abs(e-(2-eb))):.3f}")


ANSATZ_STYLE = {"agp": dict(marker="o", ls="-", open=True, name="AGP"),          # color = population,
                "slater": dict(marker="s", ls="--", open=False, name="Slater"),  # marker/line = ansatz
                "agp_jastrow": dict(marker="^", ls="-.", open=True, name="AGP + new Jastrow"),
                "agp_pair": dict(marker="D", ls=":", open=True, name="AGP + short-range pairs"),
                "agp_jastrow_pair": dict(marker="v", ls="-", open=False, name="AGP + both")}


def plot(paper, vmc, out):
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True,
                                  gridspec_kw=dict(height_ratios=(2, 1)))
    ansatze = [a for a in ANSATZ_STYLE if any(k[0] == a for k in vmc)]   # those in this run
    n_series = 3*len(ansatze)
    print(f"\n  {'':4s} {'ansatz':23s} {'EB':>4s} {'VMC':>16s} {'paper':>7s} {'VMC-paper':>10s}")
    for k, n in enumerate((1, 2, 3)):
        c = COLORS[n]
        eb, e = paper[n, "GS"]
        ax.plot(eb, e, color=c, lw=1.5)
        ax.text(0.04, e[0]+0.35, f"{n}+{n}", color="0.15")             # direct label at the line start
        for j, a in enumerate(ansatze):
            if (a, n) not in vmc:                                       # population not in this run
                continue
            st = ANSATZ_STYLE[a]
            mfc = "white" if st["open"] else c
            x, E, dE = vmc[a, n]
            ax.errorbar(x, E, yerr=dE, fmt=st["marker"], color=c, ms=5, mfc=mfc, mew=1.5, capsize=2,
                        zorder=3 if st["open"] else 2)                # open markers stay visible on top
            diff = E - np.interp(x, eb, e)
            shift = min(0.012, 0.1/n_series)*(k*len(ansatze) + j - (n_series-1)/2)        # small x offset: no overlap
            axr.errorbar(x+shift, diff, yerr=dE, marker=st["marker"], ls=st["ls"], color=c,
                         ms=4, mfc=mfc, lw=1, capsize=2)
            for xi, Ei, dEi, di in zip(x, E, dE, diff):
                print(f"  {n}+{n} {st['name']:23s} {xi:4.1f} {Ei:8.4f} ± {dEi:.4f} {Ei-di:7.3f} {di:+10.4f}")
    ansatz_handles = [Line2D([], [], color="0.3", marker=ANSATZ_STYLE[a]["marker"], mew=1.5,
                             mfc="white" if ANSATZ_STYLE[a]["open"] else "0.3", ls="",
                             label=f"VMC, {ANSATZ_STYLE[a]['name']}") for a in ansatze]
    ax.set(ylabel=r"$E_{GS}/(\hbar\omega_r)$", xlim=(0, 2.08), ylim=(0, 11.2))
    ax.legend(handles=[Line2D([], [], color="0.3", lw=1.5, label="Laird et al. (paper, Fig. 2b)"),
                       *ansatz_handles], frameon=False, loc="upper right")
    axr.axhline(0, color="0.35", lw=0.8)
    axr.set(xlabel=r"$\epsilon_b/(\hbar\omega_r)$", ylabel=r"VMC $-$ paper")
    axr.legend(handles=[*(Line2D([], [], color=COLORS[n], lw=1.5, label=f"{n}+{n}") for n in (1, 2, 3)),
                        *(Line2D([], [], color="0.3", lw=1, ls=ANSATZ_STYLE[a]["ls"],
                                 marker=ANSATZ_STYLE[a]["marker"], ms=4,
                                 mfc="white" if ANSATZ_STYLE[a]["open"] else "0.3",
                                 label=ANSATZ_STYLE[a]["name"]) for a in ansatze)],
               frameon=False, ncol=3, loc="upper left")
    for a in (ax, axr):
        a.grid(alpha=.3, lw=.5)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    runs = [find_run(a) for a in sys.argv[1:]] or [find_run()]
    extract()
    paper = load_paper()
    print(f"extracted {sum(v.shape[1] for v in paper.values())} points -> {PAPER_CSV}")
    check(paper)
    plot(paper, load_vmc([run/"fig2b_vmc.csv" for run in runs]), runs[-1]/"fig2b_compare.png")
