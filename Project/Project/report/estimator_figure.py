"""Old and new estimator of C(p, -p) for 1+1, against quadrature of the same wave function (figures/estimator.pdf).

    JAX_PLATFORMS=cpu python report/estimator_figure.py          # compute (saved in figures/estimator.npz) and plot
    python report/estimator_figure.py --plot                     # only redraw

Model: the AGP of out/fig45_1+1_2+2_r2D-0.1 at eps_b = 1.97. Both estimators get the same number of wave-function evaluations:
per configuration 3 x 8 for the old one (MCCorrelationEstimator) and 3 x 512 for the new one (PairIntegratedEstimator).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE/"figures/estimator.npz"
REPLICAS, PIECES, NEW_PER_PIECE, K, POINTS = 8, 32, 32, 8, 512      # independent repetitions; nested budgets
OLD_PER_PIECE = NEW_PER_PIECE*POINTS//K
P_F = 8**0.25


def quadrature(psi, p, h, n_r, n_theta, L=6.):
    """n_up(p), n_down(-p), G(p, -p) for momenta (p, 0): one particle on a square grid, the other polar around it."""
    g = np.arange(-L, L + h/2, h)
    fixed = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    edges = np.array([0, .05, .1, .2, .4, .8, 1.6, 3.2, 6., 10.])    # Gauss-Legendre in each interval
    t, w = np.polynomial.legendre.leggauss(n_r)
    r = np.concatenate([(b - a)/2*t + (a + b)/2 for a, b in zip(edges, edges[1:])])
    wr = np.concatenate([(b - a)/2*w for a, b in zip(edges, edges[1:])])*r
    th = 2*np.pi*np.arange(n_theta)/n_theta
    d = (r[:, None, None]*np.stack((np.cos(th), np.sin(th)), -1)).reshape(-1, 2)
    wd = np.repeat(wr*2*np.pi/n_theta, n_theta)
    phase = np.exp(-1j*np.outer(d[:, 0], p))*wd[:, None]             # exp(-i p.d)
    norm, n, A = 0., [np.zeros(len(p)), np.zeros(len(p))], np.zeros(len(p), complex)
    for c in fixed:
        for s in (0, 1):                                             # s = 0: up moves, down fixed at c; s = 1: reversed
            moved = c + d
            x = np.concatenate((moved, np.broadcast_to(c, d.shape))[::1 if s == 0 else -1], axis=1)
            f = psi(x)
            F = f @ phase                                            # |F| does not depend on c's phase
            n[s] += np.abs(F)**2                                     # even in p by the symmetry of |F|^2 under -p below
            if s == 0:
                norm += np.sum(f*f*wd)
                A += F                                               # exp(-i p.(r_up - r_down)) = exp(-i p.d)
    return n[0]/norm/(2*np.pi)**2, n[1]/norm/(2*np.pi)**2, np.abs(A)**2*h*h/norm/(2*np.pi)**4


def compute():
    import jax
    import correlation_plots as cp
    from core import psi_ratio
    from correlations import MCCorrelationEstimator, PairIntegratedEstimator
    cp.N_CHAINS, cp.PER_CHAIN = 512, REPLICAS*PIECES*OLD_PER_PIECE//512
    vs = cp.load(HERE.parent/"out/fig45_1+1_2+2_r2D-0.1/fig2b_vmc_params_1+1_EB1.97_agp.npz")[-1]
    x = np.asarray(vs.samples).reshape(512, -1, 4)
    model, variables = vs.model, vs.variables
    logpsi = jax.jit(lambda x: model.apply(variables, x, method=model.signed_logpsi))

    def psi(x):
        s, l = logpsi(x)
        return np.asarray(s)*np.exp(np.asarray(l))

    p = P_F*cp.X
    exact = [np.array(quadrature(psi, p, *grid)) for grid in ((0.5, 12, 32), (0.35, 18, 48))]
    C = [g - a*b for a, b, g in exact]
    print("quadrature, change under refinement:", np.abs(C[1] - C[0]).max(), flush=True)
    k = np.stack((p, 0*p), -1)
    old, new = (np.zeros((REPLICAS, PIECES, 3, len(p))) for _ in range(2))
    for i in range(REPLICAS):
        part = x[i*512//REPLICAS:(i + 1)*512//REPLICAS]              # other chains for each repetition
        flat = part.transpose(1, 0, 2).reshape(PIECES, OLD_PER_PIECE, 4)
        e_old = MCCorrelationEstimator(model, variables, psi_ratio, 1, 1, n_displacements=K, width=1.0, batch_size=1024, seed=100 + i)
        e_new = PairIntegratedEstimator(model, variables, 1, 1, n_points=POINTS, batch_size=16, seed=200 + i)
        for j in range(PIECES):
            o = e_old.estimate(flat[j], k, -k)
            n = e_new.estimate(flat[j, ::OLD_PER_PIECE//NEW_PER_PIECE], k, -k)
            old[i, j] = o["n_up"], o["n_down"], np.diag(o["G"])
            new[i, j] = n["n_up"], n["n_down"], n["G"]
        print("repetition", i, flush=True)
    np.savez(DATA, x=cp.X, exact=C[1], old=old, new=new)


def plot():
    d = np.load(DATA)
    evals = 3*K*OLD_PER_PIECE*np.arange(1, PIECES + 1)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.6))
    for key, label, color, marker in (("old", "direct", "#D55E00", "s"), ("new", "pair-integrated", "#1b64be", "o")):
        m = np.cumsum(d[key], axis=1)/np.arange(1, PIECES + 1)[None, :, None, None]
        C = 1e2*(m[:, :, 2] - m[:, :, 0]*m[:, :, 1])                 # repetition, budget, momentum
        rms = np.sqrt(np.mean((C - 1e2*d["exact"])**2, axis=-1))
        for c in C[:, -1]:
            ax[0].plot(d["x"], c, marker, ms=2, mew=0, alpha=.6, color=color)
        ax[0].plot([], [], marker, ms=4, color=color, label=label)
        ax[1].loglog(evals, rms.T, color=color, lw=.5, alpha=.4)
        ax[1].loglog(evals, np.sqrt(np.mean(rms**2, axis=0)), color=color, lw=1.6, label=label)
        print(key, "rms error at 1, 8, 32 pieces:", np.sqrt(np.mean(rms**2, 0))[[0, 7, -1]], "repetitions:", rms[:, -1].round(4))
    ax[0].plot(d["x"], 1e2*d["exact"], "k-", lw=.8, label="quadrature", zorder=5)
    ax[0].set(xlabel=r"$p/p_F$", ylabel=r"$C^{(2)}(p)\;[10^{-2}]$")
    ax[1].set(xlabel="wave-function evaluations", ylabel=r"rms error $[10^{-2}]$")
    for a, s in zip(ax, "ab"):
        a.legend(frameon=False, fontsize=7, loc="upper right" if s == "a" else "lower left")
        a.text(.5, .9, f"({s})", transform=a.transAxes)
    fig.tight_layout()
    fig.savefig(HERE/"figures/estimator.pdf")
    fig.savefig("/tmp/claude-1000/s/286532354877/scratchpad/est.png", dpi=200)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        compute()
    plot()
