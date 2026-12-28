"""Pair correlations C(1,2) = <n_up(1) n_down(2)> - <n_up(1)><n_down(2)> of models saved by 2b.py.

    python correlation_plots.py                                  # every model of the newest run in out/
    python correlation_plots.py 2026-12-15_131530                # every model of that run
    python correlation_plots.py 2026-12-15_131530/4+4_EB1_agp    # one model
    python correlation_plots.py RUN_A RUN_B/2+2_EB1_slater ...   # any mix

2b.py does not save samples: each model is rebuilt from fig2b_vmc_params_<tag>.npz and
sampled afresh. Writes corr_<tag>.png and corr_<tag>.npz next to the params:
  momentum  C(p, -p) vs p/p_F (paper Fig. 4) and the map C(p_up, pbar_down) (Fig. 3), with correlations.py
  position  C(r, r), C(r, -r) vs r/r_TF and the map C(r_up, rbar_down), from histograms of the samples
p_F = (8 N_up)^(1/4) hbar/l_r: local Fermi momentum at the trap centre (paper eq. 10).
r_TF = (8 N_up)^(1/4) l_r, the Thomas-Fermi radius, is the same number in these units.
Error bars: spread over N_BLOCKS groups of independent chains.
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from core import *
from correlations import PairIntegratedEstimator
from runs import find_run

N_CHAINS, PER_CHAIN = 500, 200     # fresh sample for each model
# Momentum space, for C(p, -p) and for the map: samples used (spread over all chains), integration
# points per sample (see PairIntegratedEstimator), samples per GPU batch (lower it if memory runs out)
N_CONFIGS, N_POINTS, BATCH = (20000, 10000), (512, 128), (200, 50)
N_BLOCKS = 10                      # groups of chains, for error bars
X = np.linspace(0, 2.4, 25)        # momenta for C(p, -p), units of p_F
R = np.linspace(0, 1.6, 17)        # radial bin edges for C(r, r), units of r_TF
G = np.linspace(-1.6, 1.6, 33)     # map grid, same units
N_ANGLES = 4                       # directions averaged in C(p, -p), over half a turn: C(p, -p) = C(-p, p)
P_FIXED = 1.0                      # pbar_down = (P_FIXED p_F, 0): on the Fermi surface
R_FIXED = 0.5                      # rbar_down = (R_FIXED r_TF, 0)
EPS = 0.25                         # position space: radius (l_r) of the disk around a fixed point


def models(arg=None):
    """'run' -> all its models (None: newest run); 'run/<tag>' -> one; '<tag>' -> one in the newest run; or a .npz."""
    if arg and arg.endswith(".npz"):
        return [Path(arg)]
    try:
        return sorted(find_run(arg).glob("fig2b_vmc_params_*.npz"))
    except FileNotFoundError:
        if not arg:
            raise
        run, _, tag = arg.rpartition("/")
        path = find_run(run or None)/f"fig2b_vmc_params_{tag}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{arg!r} is neither a run nor a model ({path} missing)")
        return [path]


def load(path):
    """Rebuild a saved model with its run's potential and sample it."""
    n_up, n_down, EB, ansatz = re.fullmatch(
        r"fig2b_vmc_params_(\d+)\+(\d+)_EB([\d.]+)_?(\w*)\.npz", path.name).groups()
    config = path.parent/"config.json"
    extra_shells = json.loads(config.read_text())["extra_shells"] if config.exists() else 1
    with open(path.parent/"fig2b_vmc.csv") as f:   # D, R0 depend on EB only
        row = next(r for r in csv.DictReader(f) if float(r["EB"]) == float(EB))
    params = dict(np.load(path))
    _, _, vs = build_system(n_up=int(n_up), n_down=int(n_down), V0=-float(row["D"]), R0=float(row["R0"]),
                            extra_shells=extra_shells, jastrow_sum_cutoff=len(params["A"]),
                            n_chains=N_CHAINS, samples_per_chain=PER_CHAIN, sigma=0.3, sweep_size=20,
                            discard=500, params_init=params, ansatz=ansatz or "agp")
    vs.sample()
    return int(n_up), int(n_down), rf"{n_up}+{n_down}, $\epsilon_b$={EB}, {ansatz or 'agp'}", vs


def momentum(est, est_map, x, pF, thin=(1, 1)):
    """C(p, -p) averaged over directions, and the map C(p_up, pbar_down), from every thin-th step."""
    theta = np.pi*np.arange(N_ANGLES)/N_ANGLES
    k = (pF*X[:, None, None]*np.stack((np.cos(theta), np.sin(theta)), -1)).reshape(-1, 2)
    radial = est.estimate(x[:, ::thin[0]], k, -k)["C"].reshape(len(X), N_ANGLES).mean(1)
    grid = pF*np.stack(np.meshgrid(G, G), -1).reshape(-1, 2)
    cmap = est_map.estimate(x[:, ::thin[1]], grid, [[P_FIXED*pF, 0.]])["C"].reshape(len(G), len(G))
    return radial, cmap


def position(r, n_up, rTF):
    """Same correlations in real space, from r: (chains, samples, N, 2).

    <n_up n_down>: up and down particles of the same configuration. <n_up><n_down>: the
    up particles taken from another, independent chain, binned the same way.
    """
    up, down = r[..., :n_up, :], r[..., n_up:, :]
    other = np.roll(up, 1, axis=0)
    M, disk = r.shape[0]*r.shape[1], np.pi*EPS**2

    edges = R*rTF
    def radial(u, sign):   # per down particle: up particles within EPS of sign*r_down, binned in |r_down|
        near = np.linalg.norm(u[..., :, None, :] - sign*down[..., None, :, :], axis=-1) < EPS
        return np.histogram(np.linalg.norm(down, axis=-1).ravel(), edges, weights=near.sum(-2).ravel())[0]
    norm = M*disk*np.pi*np.diff(edges**2)
    same = (radial(up, 1) - radial(other, 1))/norm
    opposite = (radial(up, -1) - radial(other, -1))/norm

    step = (G[1] - G[0])*rTF
    gedges = np.append(G*rTF - step/2, G[-1]*rTF + step/2)
    w = (np.linalg.norm(down - [R_FIXED*rTF, 0.], axis=-1) < EPS).sum(-1)   # down particles at rbar
    w = np.repeat(w[..., None], n_up, -1).ravel()
    def hist(u):
        return np.histogram2d(u[..., 0].ravel(), u[..., 1].ravel(), [gedges]*2, weights=w)[0].T  # rows: y
    cmap = (hist(up) - hist(other))/(M*disk*step**2)
    return same, opposite, cmap


def correlations(n_up, n_down, vs):
    pF = (8*n_up)**0.25    # = r_TF
    est, est_map = (PairIntegratedEstimator(vs.model, vs.variables, n_up, n_down, n_points=m, batch_size=b)
                    for m, b in zip(N_POINTS, BATCH))
    x = np.asarray(vs.samples)    # (chains, samples, 2N)
    thin = [max(x.shape[0]*x.shape[1]//m, 1) for m in N_CONFIGS]    # steps between the samples used
    blocks = [(*momentum(est, est_map, xb, pF, thin), *position(xb.reshape(*xb.shape[:2], -1, 2), n_up, pF))
              for xb in np.array_split(x, N_BLOCKS)]
    keys = ("C_p", "C_p_map", "C_rr", "C_r-r", "C_r_map")
    out = {}
    for key, b in zip(keys, map(np.array, zip(*blocks))):
        out[key], out[key+"_err"] = b.mean(0), b.std(0, ddof=1)/np.sqrt(len(b))
    return out


def map_panel(ax, fig, C, fixed, label):
    vmax = np.abs(C).max()
    cs = ax.contourf(G, G, C, levels=np.linspace(-vmax, vmax, 15), cmap="RdBu_r")
    fig.colorbar(cs, ax=ax, format="%.1e")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, ls="--", color="k", lw=.8))
    ax.plot(fixed, 0, "ko")
    ax.plot(-fixed, 0, "k+", ms=10)
    ax.set(aspect="equal", xlabel=rf"${label}_{{\uparrow,x}}/{label}_{{F}}$",
           ylabel=rf"${label}_{{\uparrow,y}}/{label}_{{F}}$")


def plot(c, title, path):
    rc = (R[1:] + R[:-1])/2
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    ax[0, 0].errorbar(X, c["C_p"], c["C_p_err"], fmt="o-", ms=3, color="royalblue")
    ax[0, 0].set(xlabel=r"$p/p_F$", ylabel=r"$C(\mathbf{p}, -\mathbf{p})$")
    map_panel(ax[0, 1], fig, c["C_p_map"], P_FIXED, "p")
    ax[0, 1].set_title(r"$C(\mathbf{p}_\uparrow, \bar{\mathbf{p}}_\downarrow)$, $\bar{\mathbf{p}}_\downarrow$ = dot")
    ax[1, 0].errorbar(rc, c["C_rr"], c["C_rr_err"], fmt="o-", ms=3, color="royalblue", label=r"$C(\mathbf{r}, \mathbf{r})$")
    ax[1, 0].errorbar(rc, c["C_r-r"], c["C_r-r_err"], fmt="s--", ms=3, color="seagreen", label=r"$C(\mathbf{r}, -\mathbf{r})$")
    ax[1, 0].set(xlabel=r"$r/r_{TF}$", ylabel="position-space C")
    ax[1, 0].legend(frameon=False)
    map_panel(ax[1, 1], fig, c["C_r_map"], R_FIXED, "r")
    ax[1, 1].set(xlabel=r"$r_{\uparrow,x}/r_{TF}$", ylabel=r"$r_{\uparrow,y}/r_{TF}$",
                 title=r"$C(\mathbf{r}_\uparrow, \bar{\mathbf{r}}_\downarrow)$, $\bar{\mathbf{r}}_\downarrow$ = dot")
    for a in (ax[0, 0], ax[1, 0]):
        a.axhline(0, color="0.35", lw=.8)
        a.axvline(1, color="0.35", lw=.8)
        a.grid(alpha=.3, lw=.5)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(args):
    paths = [p for a in (args or [None]) for p in models(a)]
    done = []
    for path in paths:
        tag = path.stem.removeprefix("fig2b_vmc_params_")
        n_up, n_down, title, vs = load(path)
        c = correlations(n_up, n_down, vs)
        np.savez(path.parent/f"corr_{tag}.npz", p_over_pF=X, r_edges_over_rTF=R, map_grid=G, **c)
        plot(c, title, path.parent/f"corr_{tag}.png")
        print(f"{path.parent/f'corr_{tag}.png'}", flush=True)
        done.append((title, c))
    if len(done) > 1:    # all models on one plot
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        rc = (R[1:] + R[:-1])/2
        for title, c in done:
            ax[0].errorbar(X, c["C_p"], c["C_p_err"], fmt="o-", ms=3, label=title)
            ax[1].errorbar(rc, c["C_rr"], c["C_rr_err"], fmt="o-", ms=3)
        ax[0].set(xlabel=r"$p/p_F$", ylabel=r"$C(\mathbf{p}, -\mathbf{p})$")
        ax[1].set(xlabel=r"$r/r_{TF}$", ylabel=r"$C(\mathbf{r}, \mathbf{r})$")
        for a in ax:
            a.axhline(0, color="0.35", lw=.8)
            a.axvline(1, color="0.35", lw=.8)
            a.grid(alpha=.3, lw=.5)
        ax[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(paths[0].parent/"corr_compare.png", dpi=150)
        print(paths[0].parent/"corr_compare.png")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]).split())   # several names, or one quoted string of them
