from core import *
from numerical2body import *

def sweep(EB_values, populations=(1, 2, 3), *, n_iter=300, lr=0.01, extra_shells=1, n_chains=64, samples_per_chain=100,production_per_chain=1000, seed=123, output="fig2b_vmc.csv", plot=False):
    """Run one independent ground-state optimization per (N_up, EB).

    Energies at EB=0 are exact noninteracting references, not MC results.
    Each positive EB is calibrated once and reused for all populations.
    For final results repeat with more shells/samples and independent seeds.
    The unrestricted full G is not an explicit total-Lz=0 projection.
    """
    import csv
    import matplotlib.pyplot as plt
    EB_values = sorted(set(float(x) for x in EB_values))
    rows = []
    fields = ("n_up", "n_down", "EB", "D", "R0", "r2D", "energy", "error", "variance", "source")
    with open(output, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i, EB in enumerate(EB_values):
            p = calibrate_potential(EB)
            print(f"EB={EB:g}: D={p['D']:.6g}, R0={p['R0']:.6g}, r2D={p['r2D']:.6g}", flush=True)
            for n in populations:
                if EB == 0:
                    E, err, variance = exact_energy(n, n), 0., 0.
                    source = "noninteracting_exact"
                else:
                    H, V, vs = build_system(n_up=n, n_down=n, V0=p["V0"], R0=p["R0"], extra_shells=extra_shells, jastrow_sum_cutoff=12, pair_tail=0.001, n_chains=n_chains, samples_per_chain=samples_per_chain, sigma=0.12, sweep_size=20, discard=200, seed=seed+100*i+n)
                    log = optimize(H, vs, n_iter=n_iter, lr=lr, diag_shift=1e-2)
                    # Fresh production sample, no parameter updates.
                    vs.n_samples = n_chains * production_per_chain
                    vs.n_discard_per_chain = 500
                    vs.sample()
                    stats = vs.expect(H)
                    E = float(np.real(stats.mean))
                    err = float(stats.error_of_mean)
                    variance = float(stats.variance)
                    source = "VMC"
                    if plot:  # learning curve, saved as <output>_curve_<n>+<n>_EB<EB>.png
                        it = np.arange(n_iter)
                        Ei = np.real(log.data["Energy"]["Mean"])
                        dEi = np.real(log.data["Energy"]["Sigma"])
                        fig_c, ax_c = plt.subplots(figsize=(6, 4))
                        ax_c.plot(it, Ei, color="royalblue", lw=1, label="VMC")
                        ax_c.fill_between(it, Ei-dEi, Ei+dEi, color="royalblue", alpha=.3)
                        ax_c.axhline(E, color="royalblue", ls=":", label=f"final {E:.3f} ± {err:.3f}")
                        if n == 1:  # only exact value the paper gives: E_1+1 = 2 - eps_b
                            ax_c.axhline(2-EB, color="k", ls="--", label=r"exact $2-\epsilon_b$")
                        ax_c.set(xlabel="iteration", ylabel=r"$E/(\hbar\omega_r)$",
                                 title=rf"{n}+{n}, $\epsilon_b$={EB:g}")
                        ax_c.legend()
                        fig_c.tight_layout()
                        fig_c.savefig(f"{output.rsplit('.', 1)[0]}_curve_{n}+{n}_EB{EB:g}.png", dpi=150)
                        plt.close(fig_c)
                row = dict(n_up=n, n_down=n, EB=EB, D=p["D"], R0=p["R0"],
                           r2D=p["r2D"], energy=E, error=err, variance=variance,
                           source=source)
                rows.append(row)
                writer.writerow(row)
                file.flush()
                print(f"{n}+{n}: E={E:.6f} +/- {err:.6f}", flush=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.linspace(0, max(EB_values), 200)
    ax.plot(x, 2-x, ":", color="0.35", label="1+1 exact benchmark")
    for n, color in zip(populations, ["purple", "seagreen", "royalblue"]):
        rr = [row for row in rows if row["n_up"] == n]
        ax.errorbar([row["EB"] for row in rr], [row["energy"] for row in rr],
                    yerr=[row["error"] for row in rr], fmt="o-", color=color,
                    capsize=3, label=f"{n}+{n}")
    ax.set(xlabel=r"$\epsilon_b/(\hbar\omega_r)$",
           ylabel=r"$E_{GS}/(\hbar\omega_r)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output.rsplit(".", 1)[0]+".png", dpi=180)
    return rows

eb = [1]
# eb = [0, .1, .3, .5, 1, 1.5, 2]
n = [3]
iters = 300
lr = .01
extra_shells = 2
chains = 100
samples_per_chain = 100
production_per_chain = 1000
seed = 123
output = "out/fig2b_vmc.csv"
plot = True   # save a learning-curve plot for every (n, EB) optimization

sweep(eb, n, n_iter=iters, lr=lr,
      extra_shells=extra_shells, n_chains=chains,
      samples_per_chain=samples_per_chain,
      production_per_chain=production_per_chain,
      seed=seed, output=output, plot=plot)
