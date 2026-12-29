from core import *
from numerical2body import *
from runs import new_run, find_run
import csv
import json
import matplotlib.pyplot as plt

C_VMC, C_REF = "royalblue", "0.35"   # VMC data / exact or reference curves


def optimization_history(log):
    """Per-iteration diagnostics NetKet logs by itself during optimize().

    NetKet's TauCorr is not kept: with ~10 samples per chain it cannot be
    estimated (it reports 0). The production run measures tau instead.
    """
    E = log.data["Energy"]
    return dict(energy=np.real(E["Mean"]), error=np.real(E["Sigma"]),
                variance=np.real(E["Variance"]), R_hat=np.asarray(E["R_hat"]),
                acceptance=np.asarray(log.data["acceptance"]),
                sigma=np.asarray(log.data["sigma"]))   # Gaussian step, see shrink_sigma


HISTORY = ("energy", "error", "variance", "R_hat", "acceptance", "sigma")   # what optimization_history returns


def load_history(path=None):
    """An earlier run's fig2b_vmc_opt_<tag>.csv as optimization_history; empty if there is none.

    Columns older files lack (sigma) come back as NaN.
    """
    if path is None or not path.exists():
        return {k: np.empty(0) for k in HISTORY}
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    return {k: data[k] if k in data.dtype.names else np.full(len(data), np.nan) for k in HISTORY}


def production(vs, H, n, per_chain, discard=500, max_chunk=2000):
    """Fresh sample with fixed parameters. E_L is evaluated once and reused."""
    n_chains = vs.sampler.n_chains
    vs.chunk_size = None    # the optimization chunk need not divide the new n_samples
    vs.n_samples = n_chains*per_chain
    vs.n_discard_per_chain = discard
    vs.chunk_size = chunk_for(vs.n_samples, max_chunk)   # E_L in chunks: see chunk_for
    vs.sample()
    eloc = local_values(vs, H).reshape(n_chains, -1)          # (chains, samples)
    stats = nk.stats.statistics(eloc)
    acf = autocorrelation(eloc, max_lag=50)
    r = np.asarray(vs.samples).reshape(n_chains, -1, 2*n, 2)   # (chains, samples, particles, xy)
    return dict(energy=float(stats.mean), error=float(stats.error_of_mean),
                variance=float(stats.variance), R_hat=float(stats.R_hat),
                acceptance=float(vs.sampler_state.acceptance),
                eloc=eloc, acf=acf, tau=autocorrelation_time(acf),
                running=running_energy(eloc),
                density=density_from_samples(r, np.linspace(0, 4, 81)),
                pair=pair_from_samples(r, n, np.linspace(0, 3, 61)))


def plot_optimization(h, path, title, E_final=None, E_exact=None):
    """Stacked panels on one iteration axis, so a spike can be traced across metrics."""
    it = np.arange(len(h["energy"]))
    fig, ax = plt.subplots(4, 1, figsize=(6, 8), sharex=True)
    ax[0].plot(it, h["energy"], color=C_VMC, lw=1, label="VMC")
    ax[0].fill_between(it, h["energy"]-h["error"], h["energy"]+h["error"], color=C_VMC, alpha=.3, lw=0)
    if E_final is not None:
        ax[0].axhline(E_final, color=C_VMC, ls=":", lw=1, label=f"production {E_final:.3f}")
    if E_exact is not None:
        ax[0].axhline(E_exact, color=C_REF, ls="--", lw=1, label=r"exact $2-\epsilon_b$")
    ax[0].set(ylabel=r"$E/(\hbar\omega_r)$", title=title)
    ax[0].legend(frameon=False)
    ax[1].semilogy(it, h["variance"], color=C_VMC, lw=1)
    ax[1].set(ylabel=r"Var $E_L$")             # 0 for an exact eigenstate
    ax[2].plot(it, h["acceptance"], color=C_VMC, lw=1)
    ax[2].set(ylabel="acceptance")
    ax[2].twinx().plot(it, h["sigma"], color=C_REF, lw=1, ls="--")   # step: dashed, right axis
    ax[3].plot(it, h["R_hat"], color=C_VMC, lw=1)
    ax[3].axhline(1, color=C_REF, ls="--", lw=1)   # 1 = chains agree
    ax[3].set(ylabel=r"$\hat R$", xlabel="iteration")
    for a in ax:
        a.grid(alpha=.3, lw=.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_production(p, path, title, n):
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5))
    lag = np.arange(len(p["acf"]))
    ax[0, 0].plot(lag, p["acf"], "o-", color=C_VMC, ms=3, lw=1)
    ax[0, 0].axhline(0, color=C_REF, lw=.8)
    ax[0, 0].set(xlabel="lag (recorded samples)", ylabel=r"autocorrelation of $E_L$",
                 title=rf"$\tau$ = {p['tau']:.1f} samples")
    run = p["running"]
    k = np.arange(1, len(run["mean"])+1)
    ax[0, 1].plot(k, run["mean"], color=C_VMC, lw=1)
    ax[0, 1].fill_between(k, run["mean"]-run["error"], run["mean"]+run["error"], color=C_VMC, alpha=.3, lw=0)
    ax[0, 1].set(xlabel="samples per chain", ylabel="running mean of E",
                 title=f"E = {p['energy']:.4f} ± {p['error']:.4f}")
    r, dens, ddens = p["density"]
    ax[1, 0].plot(r, dens, color=C_VMC, lw=1.5, label="VMC")
    ax[1, 0].fill_between(r, dens-ddens, dens+ddens, color=C_VMC, alpha=.3, lw=0)
    ax[1, 0].plot(r, exact_radial_density(r, n, n), color=C_REF, ls="--", lw=1, label="noninteracting")
    ax[1, 0].set(xlabel="r", ylabel="n(r)", title="radial density")
    ax[1, 0].legend(frameon=False)
    rp, P = p["pair"]
    ax[1, 1].plot(rp, P, color=C_VMC, lw=1.5)
    ax[1, 1].set(xlabel=r"$|r_\uparrow - r_\downarrow|$", ylabel="P(r) per unit area",
                 title="opposite-spin pair distribution")
    for a in ax.flat:
        a.grid(alpha=.3, lw=.5)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sweep(EB_values, populations=(1, 2, 3), *, run_name=None, warmstart=None, n_iter=300, lr=0.01, extra_shells=1, n_chains=64, samples_per_chain=100,production_per_chain=1000, seed=123, plot=False, max_chunk=2000, ansatz="agp", target_acceptance=0.5, r2D=-0.001, diag_shift=0.1, max_norm=None, discard_per_iteration=10):
    """Run one independent ground-state optimization per (N_up, EB, ansatz).

    n_iter is the total number of iterations: a warm start runs only the ones its
    source has not done yet, and its saved history continues the source's.
    Energies at EB=0 are exact noninteracting references, not MC results.
    Each positive EB is calibrated once and reused for all populations.
    For final results repeat with more shells/samples and independent seeds.
    The unrestricted full G is not an explicit total-Lz=0 projection.
    Without a model of their own in the source, the AGP extensions warm start from its plain AGP
    and the models of nqs.py from its agp_jastrow_pair.
    diag_shift, max_norm, discard_per_iteration: see optimize.
    r2D: effective range of the potential, -0.001 (~0) in Fig. 2 of the paper, -0.1 in Figs. 3-6.

    """
    EB_values = sorted(set(float(x) for x in EB_values))
    ansatze = [ansatz] if isinstance(ansatz, str) else list(ansatz)   # one name or a list: one run each
    if not set(ansatze) <= set(ANSATZE):   # before any folder or hours of optimization
        raise ValueError(f"ansatz must be among {ANSATZE}, got {ansatz!r}")
    if warmstart is not None:
        warmstart = find_run(warmstart)
        if not any(warmstart.glob("fig2b_vmc_params_*.npz")):
            raise FileNotFoundError(f"{warmstart} holds no saved parameters to warm start from")
    run_dir = new_run(run_name)     # after the checks: a bad warmstart leaves no empty folder
    print(f"run folder: {run_dir}", flush=True)
    with open(run_dir/"config.json", "w") as f:   # what produced this folder
        json.dump(dict(warmstart=warmstart and str(warmstart), EB_values=EB_values,
                       populations=list(populations), n_iter=n_iter, lr=lr,
                       extra_shells=extra_shells, n_chains=n_chains,
                       samples_per_chain=samples_per_chain,
                       production_per_chain=production_per_chain, seed=seed,
                       max_chunk=max_chunk, ansatz=ansatze,
                       target_acceptance=target_acceptance, r2D=r2D,
                       diag_shift=diag_shift, max_norm=max_norm,
                       discard_per_iteration=discard_per_iteration), f, indent=2)
    base = run_dir/"fig2b_vmc"
    rows = []
    fields = ("n_up", "n_down", "EB", "D", "R0", "r2D", "energy", "error", "variance",
              "acceptance", "tau", "R_hat", "source", "init", "ansatz")
    with open(f"{base}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i, EB in enumerate(EB_values):
            p = calibrate_potential(EB, target_r2D=r2D)
            print(f"EB={EB:g}: D={p['D']:.6g}, R0={p['R0']:.6g}, r2D={p['r2D']:.6g}", flush=True)
            for n, ansatz in ((n, a) for n in populations for a in ansatze):
                tag = f"{n}+{n}_EB{EB:g}_{ansatz}"
                if EB == 0:
                    E, err, variance = exact_energy(n, n), 0., 0.
                    acc = tau = rhat = float("nan")
                    source, init = "noninteracting_exact", ""
                else:
                    params, init, prev = None, "cold", load_history()
                    if warmstart is not None:
                        ckpt = warmstart/f"fig2b_vmc_params_{tag}.npz"
                        if not ckpt.exists() and ansatz == "agp":   # older runs: AGP only, no ansatz in the name
                            ckpt = warmstart/f"fig2b_vmc_params_{n}+{n}_EB{EB:g}.npz"
                        if not ckpt.exists() and ansatz in AGP_EXTENSIONS:          # new coefficients start at 0
                            ckpt = warmstart/f"fig2b_vmc_params_{n}+{n}_EB{EB:g}_agp.npz"
                        if not ckpt.exists() and ansatz in NQS:
                            ckpt = warmstart/f"fig2b_vmc_params_{n}+{n}_EB{EB:g}_agp_jastrow_pair.npz"
                        if ckpt.exists():
                            with np.load(ckpt) as saved:
                                params = dict(saved)
                            init = warmstart.name
                            prev = load_history(ckpt.with_name(ckpt.name.replace("_params_", "_opt_").replace(".npz", ".csv")))
                        else:
                            print(f"{n}+{n} {ansatz}: {warmstart.name} has no {ckpt.name}, cold start", flush=True)
                    todo = max(n_iter - len(prev["energy"]), 0)
                    print(f"{n}+{n} {ansatz}: {len(prev['energy'])} iterations done, {todo} to go", flush=True)
                    known = prev["sigma"][np.isfinite(prev["sigma"])]
                    sigma = known[-1] if len(known) else 0.3   # go on with the step the source ended on
                    H, V, vs = build_system(n_up=n, n_down=n, V0=p["V0"], R0=p["R0"], extra_shells=extra_shells, jastrow_sum_cutoff=12, pair_tail=0.001, n_chains=n_chains, samples_per_chain=samples_per_chain, sigma=sigma, sweep_size=20, discard=200, seed=seed+100*i+n, params_init=params, chunk_size=chunk_for(n_chains*samples_per_chain, max_chunk), ansatz=ansatz)
                    new = load_history()
                    if todo:
                        new = optimization_history(optimize(H, vs, n_iter=todo, lr=lr, diag_shift=diag_shift, max_norm=max_norm,
                                                            target_acceptance=target_acceptance,
                                                            discard_per_iteration=discard_per_iteration))
                    np.savez(f"{base}_params_{tag}.npz", **{k: np.asarray(v) for k, v in flatten_dict(vs.parameters, sep="/").items()})
                    h = {k: np.concatenate([prev[k], new[k]]) for k in HISTORY}   # the whole history, warm start included
                    pr = production(vs, H, n, production_per_chain, max_chunk=max_chunk)   # fresh sample, no parameter updates
                    E, err, variance = pr["energy"], pr["error"], pr["variance"]
                    acc, tau, rhat = pr["acceptance"], pr["tau"], pr["R_hat"]
                    source = "VMC"
                    # Raw data, one file each per (n, EB): fig2b_vmc_opt_<tag>.csv and fig2b_vmc_prod_<tag>.npz
                    np.savetxt(f"{base}_opt_{tag}.csv",
                               np.column_stack([np.arange(len(h["energy"])), *h.values()]),
                               delimiter=",", header="iteration,"+",".join(h), comments="")
                    np.savez(f"{base}_prod_{tag}.npz", eloc=pr["eloc"], acf=pr["acf"],
                             density_r=pr["density"][0], density=pr["density"][1],
                             density_err=pr["density"][2], pair_r=pr["pair"][0], pair=pr["pair"][1])
                    if plot:
                        title = rf"{n}+{n}, $\epsilon_b$={EB:g}, {ansatz}"
                        plot_optimization(h, f"{base}_opt_{tag}.png", title, E_final=E,
                                          E_exact=2-EB if n == 1 else None)  # the paper's only exact value: E_1+1 = 2 - eps_b
                        plot_production(pr, f"{base}_prod_{tag}.png", title, n)
                row = dict(n_up=n, n_down=n, EB=EB, D=p["D"], R0=p["R0"],
                           r2D=p["r2D"], energy=E, error=err, variance=variance,
                           acceptance=acc, tau=tau, R_hat=rhat, source=source, init=init, ansatz=ansatz)
                rows.append(row)
                writer.writerow(row)
                file.flush()
                print(f"{n}+{n} {ansatz}: E={E:.6f} +/- {err:.6f}  acceptance={acc:.2f}  "
                      f"tau={tau:.1f}  R_hat={rhat:.3f}", flush=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.linspace(0, max(EB_values), 200)
    ax.plot(x, 2-x, ":", color="0.35", label="1+1 exact benchmark")
    for n, color in zip(populations, ["purple", "seagreen", "royalblue"]):
        for ansatz, fmt in zip(ansatze, ["o-", "s--", "^-.", "D:", "v-"]):
            rr = [row for row in rows if row["n_up"] == n and row["ansatz"] == ansatz]
            ax.errorbar([row["EB"] for row in rr], [row["energy"] for row in rr],
                        yerr=[row["error"] for row in rr], fmt=fmt, color=color,
                        capsize=3, label=f"{n}+{n} {ansatz}")
    ax.set(xlabel=r"$\epsilon_b/(\hbar\omega_r)$",
           ylabel=r"$E_{GS}/(\hbar\omega_r)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{base}.png", dpi=180)
    return rows

if __name__ == "__main__":   # importable: fig45_runs.py uses sweep
    eb = [0.1,0.25,0.5,1.0,1.5,2.0]
    n = [1,2,3]
    iters = 2000        # total iterations: a warm start runs only the ones still missing
    lr = .005
    extra_shells = 1
    chains = 1000
    samples_per_chain = 30
    production_per_chain = 100
    seed = 123
    max_chunk = None   # samples per E_L evaluation on the GPU: lower it if memory runs out
    plot = True 
    run_name = None    # this run's folder in out/; None -> the start time, e.g. out/2026-12-14_153000
    warmstart = None   # earlier run to continue from (folder name in out/ or path), e.g. "2026-12-14_153000"
    ansatz = ["slater","agp"]   # "agp" (AGPJastrow), "slater" (SlaterJastrow), or a list: one run each
    target_acceptance = 0.5   # the Gaussian step (starts at 0.3) shrinks by 10% per iteration below this; 0: fixed
    r2D = -0.001   # effective range r2D/l_r^2: ~0, as in Fig. 2 of the paper

    sweep(eb, n, run_name=run_name, warmstart=warmstart, n_iter=iters, lr=lr,
          extra_shells=extra_shells, n_chains=chains,
          samples_per_chain=samples_per_chain,
          production_per_chain=production_per_chain,
          seed=seed, plot=plot, ansatz=ansatz, target_acceptance=target_acceptance, r2D=r2D)
