"""Compare ansaetze at one fixed point: C(p, -p) against Laird et al. Fig. 4, with errors, and the energies.

    python ansatz_compare.py RUN [RUN ...]                  # 3+3, eps_b = 1.97, r2D = -0.1
    python ansatz_compare.py --plot RUN [RUN ...]           # only redraw, from the saved Cp_*.npz

Every model of the runs (made by sweep() of 2b.py) for that point is sampled afresh with N_CHAINS x PER_CHAIN
configurations; the result is saved next to its parameters as Cp_<tag>.npz and reused if it is there.
Writes ansatz_compare.png and ansatz_compare.csv in the last run. Error bars: spread over N_BLOCKS groups of chains;
points at different p come from the same samples, so they are correlated. The error of the rms is a bootstrap over the groups.
"""
import csv
import json
import sys

import matplotlib.pyplot as plt

import correlation_plots as cp
from core import *
from correlations import PairIntegratedEstimator
from fig45_compare import R2D_COLORS, load_paper, p_F
from runs import find_run

N, EB, R2D = 3, 1.97, -0.1
N_CHAINS, PER_CHAIN, N_BLOCKS = 1000, 60, 20
STYLE = {   # label, color, marker
    "agp": ("AGP", "0.45", "o"),
    "agp_jastrow": ("AGP + new Jastrow", "#E69F00", "s"),
    "agp_pair": ("AGP + short-range pairs", "#56B4E9", "^"),
    "agp_jastrow_pair": ("AGP + both", "#009E73", "D"),
    "agp_backflow": ("+ backflow", "#CC79A7", "v"),
    "agp_neural_backflow": ("+ neural backflow", "#D55E00", "P"),
    "agp_ferminet": ("AGP FermiNet", "#7B3294", "X"),
    "ferminet": ("FermiNet", "black", "*"),
}


def measure_C(path, n=N, per_chain=PER_CHAIN):
    """C(p, -p) of a saved n+n model in each group of chains: (N_BLOCKS, momenta), at the momenta cp.X p_F."""
    out = path.with_name(path.name.replace("fig2b_vmc_params_", "Cp_"))
    if out.exists():
        with np.load(out) as c:
            return c["blocks"]
    cp.N_CHAINS, cp.PER_CHAIN = N_CHAINS, per_chain
    vs = cp.load(path)[-1]
    est = PairIntegratedEstimator(vs.model, vs.variables, n, n, n_points=512, batch_size=100)
    theta = np.pi*np.arange(cp.N_ANGLES)/cp.N_ANGLES
    k = (p_F(n)*cp.X[:, None, None]*np.stack((np.cos(theta), np.sin(theta)), -1)).reshape(-1, 2)
    blocks = np.array([est.estimate(x, k, -k)["C"].reshape(len(cp.X), cp.N_ANGLES).mean(1)
                       for x in np.array_split(np.asarray(vs.samples), N_BLOCKS)])
    np.savez(out, p_over_pF=cp.X, blocks=blocks)
    return blocks


def rms(C, ref):
    return np.sqrt(np.mean((C - ref)**2, axis=-1))


def main(runs, plot_only=False):
    tag = f"{N}+{N}_EB{EB:g}_"
    paths, energies = {}, {}
    for run in map(find_run, runs):
        assert json.loads((run/"config.json").read_text())["r2D"] == R2D, f"{run} has another r2D"
        for path in run.glob(f"fig2b_vmc_params_{tag}*.npz"):
            paths[path.stem.split(tag)[1]] = path          # a later run replaces the same ansatz
        with open(run/"fig2b_vmc.csv") as f:
            energies.update({r["ansatz"]: r for r in csv.DictReader(f) if int(r["n_up"]) == N and float(r["EB"]) == EB})
    xp, Cp = load_paper()[4, EB, str(R2D)]
    p = cp.X*p_F(N)
    m = p <= xp[-1]
    ref = np.interp(p[m], xp, Cp)
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 8), sharex=True, height_ratios=(3, 2))
    ax[0].plot(xp, 1e2*Cp, color=R2D_COLORS[R2D], lw=2.5, label="paper")
    rng, rows = np.random.default_rng(0), []
    shown = [a for a in STYLE if a in paths and (not plot_only or
             paths[a].with_name(paths[a].name.replace("fig2b_vmc_params_", "Cp_")).exists())]
    for i, a in enumerate(shown):
        b = measure_C(paths[a])[:, m]
        C, dC = b.mean(0), b.std(0, ddof=1)/np.sqrt(len(b))
        boot = rms(b[rng.integers(len(b), size=(1000, len(b)))].mean(1), ref)
        e = energies[a]
        rows.append(dict(ansatz=a, energy=float(e["energy"]), energy_err=float(e["error"]), variance=float(e["variance"]),
                         rms_1e2=1e2*rms(C, ref), rms_err_1e2=1e2*boot.std(), peak_1e2=1e2*C.max(), p_peak=p[m][C.argmax()]))
        label, color, marker = STYLE[a]
        x = p[m] + 0.015*(i - (len(shown) - 1)/2)          # shifted so that the error bars can be told apart
        style = dict(fmt=marker, ms=4.5, color=color, lw=1, capsize=1.5, ls="-", alpha=.9)
        ax[0].errorbar(x, 1e2*C, 1e2*dC, label=rf"{label}:  $E$ = {rows[-1]['energy']:.3f}", **style)
        ax[1].errorbar(x, 1e2*(C - ref), 1e2*dC, **style)
    ax[1].axhline(0, color=R2D_COLORS[R2D], lw=2.5, zorder=0)
    for q in ax:
        q.axvline(p_F(N), color="0.35", lw=.8)
        q.grid(alpha=.3, lw=.5)
    ax[0].text(p_F(N), 0.02, r" $p_F$", transform=ax[0].get_xaxis_transform(), va="bottom")
    ax[0].set(ylabel=r"$C^{(2)}(p)\,l_r^4$  [$\times 10^{-2}$]", xlim=(-0.08, 5), title=
              rf"{N}+{N}, $\epsilon_b$ = {EB:g}, $r_{{2D}}/l_r^2$ = {R2D:g}")
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].set(xlabel=r"$p\,l_r/\hbar$", ylabel=r"VMC $-$ paper  [$\times 10^{-2}$]")
    fig.tight_layout()
    out = find_run(runs[-1])/"ansatz_compare.png"
    fig.savefig(out, dpi=180)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{v:20s}" for k, v in r.items()))
    print(f"saved {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main([a for a in args if a != "--plot"], "--plot" in args)
