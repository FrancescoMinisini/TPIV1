# NetKet version of vmc_core: same physics, the Monte Carlo machinery is NetKet's.
#   2D harmonic trap, N = n_up + n_down spin-1/2 fermions, opposite spins interact through -V0 sech^2(r/R0)
#   Psi = D_up D_down e^J (or the paired sum of determinant products), J = sum_{i up, j down} sum_k a_k e^{-r_ij^2/2s_k^2}
#
#   vmc_core                       here
#   logpsi, logpsi_paired          SlaterJastrow(n_up, n_down), SlaterJastrow(n_up, n_down, dets=PAIRED_DETS)
#   kinetic + potential            make_hamiltonian: nk KineticEnergy + trap + V0 * interaction (PotentialEnergy)
#   metropolis_step                nk.sampler.MetropolisGaussian (all particles moved at once, like metropolis_step)
#   sample_mcmc                    run_vmc: energy, error, tau, R_hat from NetKet; pair and density from the samples
#   optimize_jastrow (Newton)      optimize_jastrow: NetKet VMC driver, same Newton step as a NetKet preconditioner
#   jastrow_metric                 kinetic_metric / KineticMetric (any model, autodiff)
#
# Units hbar = m = omega = 1. Configurations are flat in NetKet: x.shape = (..., N*D), particles ordered
# (up_1, ..., up_{n_up}, down_1, ...), each as (x, y). Inside the model we reshape to (..., N, D).

from functools import lru_cache, partial
from math import factorial

import flax.linen as nn
import jax
import netket as nk
import numpy as onp
from jax import numpy as jnp
from jax.flatten_util import ravel_pytree
from numpy.polynomial.hermite import herm2poly

from opt_plot import plot_optimization

# double precision: in float32 the energy is only accurate to ~5e-7, too coarse for the 1e-10 Stage 1 check
jax.config.update("jax_enable_x64", True)

D = 2
R0 = 0.1
# samples per evaluation of the local energy: NetKet takes the Hessian of log psi on all samples at once, and the long
# runs (4000 chains x 400 samples) do not fit in memory unchunked
CHUNK_SIZE = 8192
# Jastrow widths s_k: fixed, geometrically spaced between R0/2 and 2.5; only the a_k are variational
S_K = onp.geomspace(R0 / 2, 2.5, 8)

# AGP pair orbital: shells 0..AGP_SHELLS-1 of the trap (10 orbitals for 4 shells), one weight c_s per shell
AGP_SHELLS = 4

# N=4 (2+2) open shell, paired state: Psi = sum_{p=x,y} D_up[phi_0,phi_p] D_down[phi_0,phi_p] e^J
# each entry is one term: (orbitals of the up particles, orbitals of the down particles)
PAIRED_DETS = (
    (((0, 0), (1, 0)), ((0, 0), (1, 0))),
    (((0, 0), (0, 1)), ((0, 0), (0, 1))),
)


# ---------------------------------------------------------------- orbitals

def hermite1d(x, n):
    # physicists' H_n converted to the power basis, times the Gaussian and the normalization
    coeff = herm2poly([0] * n + [1])
    return jnp.polyval(jnp.asarray(coeff[::-1]), x) * jnp.exp(-0.5 * x**2) / (onp.pi**0.25 * onp.sqrt(2.0**n * factorial(n)))


def hermite2d(nx, ny, x, y):
    return hermite1d(x, nx) * hermite1d(y, ny)


# shell filling (nx,ny): (s,0),(s-1,1)...(0,s), as a tuple so it can be a field of a flax module (must be hashable)
def occupied_orbitals(n):
    labels = []
    s = 0
    while len(labels) < n:
        for i in range(s + 1):
            if len(labels) == n:
                break
            labels.append((s - i, i))
        s += 1
    return tuple(labels)


def exact_energy(n_up, n_down):
    return sum(nx + ny + 1 for nx, ny in occupied_orbitals(n_up)) + sum(nx + ny + 1 for nx, ny in occupied_orbitals(n_down))

# exact energy of one up-down pair in the trap at this V0: relative motion from two_body.py (same sech^2, same R0) plus
# hbar omega for the centre of mass (mass 2, 2D)
@lru_cache
def two_body_energy(V0):
    import two_body                     # the first import runs two_body's E_B table (and prints it)
    assert two_body.R0 == R0, "two_body.py and vmc_core_netket.py use different R0"
    E_rel, _ = two_body.lowest_state(V0, two_body.r, two_body.h, two_body.K, trapped=True)
    return 1.0 + float(E_rel)


def reference_energies(n_up, n_down, V0):
    """Reference levels for the optimization plots, {label: energy} in hbar omega.
    E_0       : non-interacting ground state (exact_energy), the V0 = 0 limit
    (N/2) E_2 : N/2 independent dimers in the trap, E_2 = two_body_energy(V0); the strong-binding limit, exact for 1+1.
                Only for n_up = n_down and V0 > 0. Neither level is a bound on the interacting ground state energy.
    """
    refs = {r"$E_0$ (no interaction)": float(exact_energy(n_up, n_down))}
    if V0 > 0 and n_up == n_down:
        label = r"$E_2$ (exact two-body)" if n_up == 1 else rf"${n_up}\,E_2$ ({n_up} free dimers)"
        refs[label] = n_up * two_body_energy(V0)
    return refs


# Z: (..., n, D) positions of the n particles of one spin -> M_ij = phi_j(z_i), shape (..., n, n)
def orbital_values(Z, labels):
    return jnp.stack([hermite2d(nx, ny, Z[..., 0], Z[..., 1]) for nx, ny in labels], axis=-1)


# O_k = d ln psi / d a_k = sum over up-down pairs of the k-th Gaussian, shape (..., len(widths))
def jastrow_basis(up, down, widths):
    r2 = jnp.sum((up[..., :, None, :] - down[..., None, :, :]) ** 2, axis=-1)          # (..., n_up, n_down)
    return jnp.sum(jnp.exp(-r2[..., None] / (2 * jnp.asarray(widths) ** 2)), axis=(-3, -2))


# ---------------------------------------------------------------- wavefunction

class SlaterJastrow(nn.Module):
    """log|Psi| for Psi = sum_t D_up^t D_down^t e^J.

    dets=None is the single determinant of the lowest orbitals (vmc_core.logpsi), dets=PAIRED_DETS the paired state
    (vmc_core.logpsi_paired). The only variational parameters are the Jastrow coefficients, params = {"a": (8,)},
    initialized to 0, i.e. the Stage 1 wavefunction.

    agp=True replaces the determinants by the AGP (antisymmetrized geminal power, n_up = n_down) with an s-wave pair orbital
        Psi = det[ phi(r_i up, r_j down) ] e^J,   phi(r, r') = sum_s c_s sum_{k in shell s} phi_k(r) phi_k(r')
    sum_{k in shell s} phi_k(r) phi_k(r') is rotation invariant, so the pairs have zero total angular momentum
    (s-wave). c_0 = 1 is fixed (the overall scale of Psi is irrelevant), params["c"] = (c_1, ..., c_{S-1}).
    By Cauchy-Binet det[A C B^T] = sum over n-subsets K of orbitals of prod_{k in K} c_k det A_K det B_K: a sum of
    D_up D_down over every way of putting the n pairs in the orbitals. c_s = 1 up to the Fermi shell and 0 above (the
    initialization) gives back the closed-shell Slater determinant; c_s > 0 above the Fermi shell scatters pairs across
    the shell gap, as in BCS.

    The model is real: it returns log|Psi| and drops the sign. NetKet samples |Psi|^2 = e^{2 log|Psi|}, and the local
    energy only needs the derivatives of log|Psi|, which equal those of log Psi away from the nodes (the sign is
    piecewise constant), so nothing is lost for H.
    """
    n_up: int
    n_down: int
    dets: tuple | None = None
    widths: tuple = tuple(S_K)
    agp: bool = False
    agp_shells: int = AGP_SHELLS
    signed: bool = False          # True: return (log|Psi|, sign of Psi), for the ratios Psi(R')/Psi(R) of the momentum estimators

    @nn.compact
    def __call__(self, x):
        a = self.param("a", nn.initializers.zeros, (len(self.widths),), jnp.float64)
        Z = x.reshape(*x.shape[:-1], self.n_up + self.n_down, D)
        up, down = Z[..., :self.n_up, :], Z[..., self.n_up:, :]

        if self.agp:
            log_det, sign = self._agp(up, down)
            log_psi = log_det + jastrow_basis(up, down, self.widths) @ a
            return (log_psi, sign) if self.signed else log_psi

        dets = self.dets if self.dets is not None else ((occupied_orbitals(self.n_up), occupied_orbitals(self.n_down)),)
        logs, signs = [], []
        for up_labels, down_labels in dets:
            assert len(up_labels) == self.n_up and len(down_labels) == self.n_down, "orbitals do not match N_up, N_down"
            s_up, l_up = _slogdet(up, up_labels)
            s_down, l_down = _slogdet(down, down_labels)
            logs.append(l_up + l_down)
            signs.append(s_up * s_down)
        if len(dets) == 1:
            log_det, sign = logs[0], signs[0]
        else:
            # log|sum_t s_t e^{l_t}| without overflow; return_sign=True, otherwise nan whenever the sum is negative
            log_det, sign = jax.nn.logsumexp(jnp.stack(logs, -1), axis=-1, b=jnp.stack(signs, -1), return_sign=True)

        log_psi = log_det + jastrow_basis(up, down, self.widths) @ a
        return (log_psi, sign) if self.signed else log_psi

    def _agp(self, up, down):
        assert self.n_up == self.n_down, "AGP needs n_up = n_down"
        labels = occupied_orbitals(self.agp_shells * (self.agp_shells + 1) // 2)      # all orbitals of the shells
        shell = onp.array([nx + ny for nx, ny in labels])
        s_F = shell[len(occupied_orbitals(self.n_up)) - 1]                           # Fermi shell
        c0 = jnp.asarray((onp.arange(1, self.agp_shells) <= s_F).astype(float))
        c = self.param("c", lambda key, shape, dtype: c0, (self.agp_shells - 1,), jnp.float64)
        weights = jnp.concatenate([jnp.ones(1), c])[shell]
        F = jnp.einsum("...ik,k,...jk->...ij", orbital_values(up, labels), weights, orbital_values(down, labels))
        sign, log_det = jnp.linalg.slogdet(F)
        return log_det, sign


def _slogdet(Z, labels):
    if len(labels) == 0:                                   # no particle of this spin: empty determinant = 1
        return jnp.ones(Z.shape[:-2]), jnp.zeros(Z.shape[:-2])
    return jnp.linalg.slogdet(orbital_values(Z, labels))


# ---------------------------------------------------------------- Hamiltonian

def make_hilbert(n_up, n_down):
    # N as a tuple: n_up particles of the first spin, then n_down of the second, in an infinite 2D plane
    return nk.hilbert.Particle(N=(n_up, n_down), D=D)


# x: one flat configuration, shape (N*D,)
def trap_potential(x):
    return 0.5 * jnp.sum(x**2)


# sum over up-down pairs of sech^2(r/R0) = 4q/(1+q)^2, q = e^{-2r/R0}: this form does not overflow at large r.
# Cached per n_up so that the same function object (and the same compiled code) is reused for every V0.
@lru_cache
def sech2_pairs(n_up):
    def f(x):
        Z = x.reshape(-1, D)
        r = jnp.sqrt(jnp.sum((Z[:n_up, None, :] - Z[None, n_up:, :]) ** 2, axis=-1))
        q = jnp.exp(-2.0 * r / R0)
        return jnp.sum(4.0 * q / (1.0 + q) ** 2)
    return f


# H = -1/2 sum_i lapl_i + 1/2 sum_i r_i^2 - V0 sum_{i up, j down} sech^2(r_ij/R0)
# NetKet computes the kinetic local energy with autodiff, -1/2 (lapl log psi + |grad log psi|^2), as vmc_core.kinetic
def make_hamiltonian(hi, V0):
    n_up = hi.n_per_spin[0]
    return (nk.operator.KineticEnergy(hi, mass=1.0)
            + nk.operator.PotentialEnergy(hi, trap_potential)
            + nk.operator.PotentialEnergy(hi, sech2_pairs(n_up), coefficient=-V0))


# ---------------------------------------------------------------- variational state

def make_vstate(hi, a=None, c=None, paired=False, agp=False, n_chains=1000, n_samples=400, n_discard=100, sigma=0.3, sweep_size=None,
                seed=0, chunk_size=CHUNK_SIZE):
    """MCState sampling |Psi|^2 with Gaussian all-particle moves.

    n_samples: recorded samples PER CHAIN (as in vmc_core.sample_mcmc), NetKet's total is n_chains * n_samples
    n_discard: thermalisation steps per chain, repeated at every new sampling (vs.reset() or a driver step)
    sigma:     std of the Gaussian move of every coordinate (a uniform step in [-s, s] has std s/sqrt(3))
    sweep_size: Metropolis steps between two recorded samples (vmc_core's sweep_step), NetKet's default is N*D
    chunk_size: evaluate the local energy (and its gradient) in chunks of this many samples, to bound memory
    """
    n_up, n_down = hi.n_per_spin
    model = SlaterJastrow(n_up, n_down, dets=PAIRED_DETS if paired else None, agp=agp)
    sampler = nk.sampler.MetropolisGaussian(hi, sigma=sigma, n_chains=n_chains, sweep_size=sweep_size, dtype=jnp.float64)
    n_total = n_chains * n_samples
    if chunk_size is not None:
        # NetKet needs a chunk size that divides the number of samples: take the largest one <= chunk_size
        chunk_size = max(c for c in range(1, min(chunk_size, n_total) + 1) if n_total % c == 0)
    vs = nk.vqs.MCState(sampler, model, n_samples=n_total, n_discard_per_chain=n_discard,
                        seed=seed, sampler_seed=seed + 1, chunk_size=chunk_size)
    params = dict(vs.parameters)
    for name, value in (("a", a), ("c", c)):
        if value is not None:
            params[name] = jnp.asarray(value, dtype=jnp.float64)
    vs.parameters = params
    return vs


# ---------------------------------------------------------------- measurements

# Returns a dict with the requested measures
#   energy     : {"mean", "error", "sigma", "tau", "R_hat"}. error is NetKet's error of the mean, which already accounts
#                for the autocorrelation tau (in units of recorded samples); sigma is the std of E_L (0 for an exact
#                eigenstate); R_hat ~ 1 if the chains agree with each other (> 1.01 means not thermalised)
#   acceptance : fraction of accepted moves in the last sampling (NetKet counts the thermalisation steps too)
#   pair       : (r, P) opposite-spin pair distribution P_updown(r), per pair and per unit area (integral over d^2r = 1)
#   density    : (r, n, error) radial density, integral over d^2r = N, error from the spread of the chains
#   vstate     : the MCState, to continue sampling or to look at vs.samples
def run_vmc(n_up, n_down, V0=0.0, measures=("energy", "acceptance"), **kwargs):
    hi = make_hilbert(n_up, n_down)
    vs = make_vstate(hi, **kwargs)
    return measure(vs, make_hamiltonian(hi, V0), measures)


def measure(vs, H, measures=("energy", "acceptance")):
    measures = set(measures)
    allowed = {"energy", "acceptance", "pair", "density"}
    if not measures <= allowed:
        raise ValueError(f"Unknown measures: {measures - allowed}")

    n_up, n_down = vs.hilbert.n_per_spin
    results = {"vstate": vs}
    if "energy" in measures:
        E = vs.expect(H)
        results["energy"] = dict(mean=float(E.mean.real), error=float(E.error_of_mean), sigma=float(onp.sqrt(E.variance)),
                                 tau=float(E.tau_corr), R_hat=float(E.R_hat))
    # vs.samples are the samples expect used (they are cached until vs.reset()); shape (n_chains, n_samples, N, D)
    Z = onp.asarray(vs.samples).reshape(vs.sampler.n_chains, -1, n_up + n_down, D)
    if "acceptance" in measures:
        results["acceptance"] = float(vs.sampler_state.acceptance)
    if "pair" in measures:
        results["pair"] = pair_distribution(Z, n_up)
    if "density" in measures:
        results["density"] = radial_density(Z)
    return results


def pair_distribution(Z, n_up, edges=onp.linspace(0, 4, 81)):
    up, down = Z[..., :n_up, :], Z[..., n_up:, :]
    r = onp.sqrt(onp.sum((up[..., :, None, :] - down[..., None, :, :]) ** 2, axis=-1))
    areas = onp.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    return (edges[1:] + edges[:-1]) / 2, onp.histogram(r, bins=edges)[0] / (r.size * areas)


def radial_density(Z, edges=onp.linspace(0, 5, 101)):
    n_chains, n_samples = Z.shape[:2]
    radii = onp.linalg.norm(Z, axis=-1).reshape(n_chains, -1)
    hist = onp.stack([onp.histogram(rc, bins=edges)[0] for rc in radii])
    areas = onp.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    density_chains = hist / (n_samples * areas)
    return ((edges[1:] + edges[:-1]) / 2, density_chains.mean(axis=0),
            density_chains.std(axis=0, ddof=1) / onp.sqrt(n_chains))


# exact n(r) of the 4+4 non-interacting filling (angular average)
def n_exact(r):
    return onp.exp(-r**2) / onp.pi * (3 + 2 * r**2 + 1.5 * r**4)


# ---------------------------------------------------------------- optimization

# M_kl = < sum_i grad_i O_k . grad_i O_l >, O_k = d ln psi / d a_k (grad_i: derivative w.r.t. the position of particle i)
# Around an eigenstate, changing ln psi by da.O raises the energy by 1/2 da.<M>.da (kinetic energy of the change),
# so <M> is the Hessian of E(a). Computed with autodiff for any model: grad_x of the parameter gradient of log psi.
# x: (n_samples, N*D), summed in chunks of chunk_size samples to bound memory
def kinetic_metric(apply_fun, variables, x, chunk_size=CHUNK_SIZE):
    return sum(_kinetic_metric_sum(apply_fun, variables, x[i:i + chunk_size])
               for i in range(0, len(x), chunk_size)) / len(x)


# apply_fun is static: one compilation per model
@partial(jax.jit, static_argnums=0)
def _kinetic_metric_sum(apply_fun, variables, x):
    def O(xi):
        g = jax.grad(lambda p: apply_fun({**variables, "params": p}, xi))(variables["params"])
        return ravel_pytree(g)[0]
    dO = jax.vmap(jax.jacfwd(O))(x)                                   # (n_samples, n_params, N*D)
    return jnp.einsum("skx,slx->kl", dO, dO)


class KineticMetric:
    """NetKet preconditioner for a Newton step:  da = <M>^-1 dE/da  (vmc_core.optimize_jastrow).

    Why not SR (S_kl = <O_k O_l> - <O_k><O_l>): the narrow Gaussians (s_k ~ R0) are almost never sampled, so their O_k
    hardly fluctuate, S_kk ~ 1e-5 and S^-1 throws a_k to ~1e100 in one step. In M the same Gaussians come with
    |grad O_k|^2 ~ 1/s_k^2, the curvature is large and the step small, as it should be.
    diag_shift is added to the diagonal of M (0 = plain Newton step, as in vmc_core).

    The AGP weights c (any parameter other than "a") change the nodes: there O_c ~ 1/(distance to the node) and <M> is
    infinite. For them the Hessian is taken as 2 gap S (exact for mixing in a state at energy gap above, S = covariance
    of O_c); gap = 2 hbar omega is the energy to lift a pair by one shell. Blocks a-c of the Hessian are dropped.
    """

    def __init__(self, diag_shift=0.0, gap=2.0, sr_shift=1e-4):
        self.diag_shift, self.gap, self.sr_shift = diag_shift, gap, sr_shift

    def __call__(self, vstate, gradient, step=None):
        # vstate.samples are the ones the driver has just used for the gradient
        x = vstate.samples.reshape(-1, vstate.hilbert.size)
        g, unravel = ravel_pytree(gradient)
        is_a = onp.asarray(ravel_pytree({k: jnp.full(jnp.shape(v), k == "a") for k, v in gradient.items()})[0], bool)
        ia, ic = onp.where(is_a)[0], onp.where(~is_a)[0]
        M = kinetic_metric(vstate.model.apply, vstate.variables, x)[onp.ix_(ia, ia)]
        dp = jnp.zeros_like(g).at[ia].set(jnp.linalg.solve(M + self.diag_shift * jnp.eye(len(ia)), g[ia]))
        if len(ic):
            O = log_derivatives(vstate.model.apply, vstate.variables, x)[:, ic]
            O = O - O.mean(0)
            S = O.T @ O / len(O)
            dp = dp.at[ic].set(jnp.linalg.solve(2 * self.gap * S + self.sr_shift * jnp.eye(len(ic)), g[ic]))
        return unravel(dp)


# O_k(x) = d ln psi / d theta_k at every sample, (n_samples, n_params)
def log_derivatives(apply_fun, variables, x, chunk_size=CHUNK_SIZE):
    return jnp.concatenate([_log_derivatives(apply_fun, variables, x[i:i + chunk_size])
                            for i in range(0, len(x), chunk_size)])


@partial(jax.jit, static_argnums=0)
def _log_derivatives(apply_fun, variables, x):
    def O(xi):
        return ravel_pytree(jax.grad(lambda p: apply_fun({**variables, "params": p}, xi))(variables["params"]))[0]
    return jax.vmap(O)(x)


def optimize_jastrow(n_up, n_down, V0, a=None, c=None, paired=False, agp=False, n_iter=30, lr=0.5, preconditioner=None, n_chains=1000,
                     n_samples=50, n_discard=10, n_thermalise=200, sigma=0.3, seed=0, progress=True, plot=True, title=None,
                     refs=None):
    """Optimize the a_k with NetKet's VMC driver: a <- a - lr P^-1 dE/da, one short sampling per iteration.

    preconditioner: None = KineticMetric() (Newton step, as vmc_core); any NetKet preconditioner works too, e.g.
                    nk.optimizer.SR(diag_shift=...), but see KineticMetric for why SR is unstable for this Jastrow.
    a=None starts from a_k = 0 (Stage 1); for N > 2 pass the optimized N=2 parameters.
    agp=True optimizes the AGP weights c too (c=None starts from the closed-shell Slater determinant).
    The chains continue from one iteration to the next, so only the first sampling needs a full thermalisation.
    The energies of the iterations are noisy (few samples each): for the final energy do one long run_vmc at the result.
    Returns the final parameters {"a": a_k (, "c": c_s)}, to pass on as run_vmc(..., **params), and (energy, error) at
    every iteration, shape (n_iter, 2), to check convergence (error: error of the mean, NetKet logs it as "Sigma").
    plot=True shows that energy at every iteration (opt_plot.plot_optimization); title labels the plot (default: N, V0,
    wavefunction). refs: reference energies drawn in the plot, {label: energy}; None = reference_energies (E_0 and
    (N/2) E_2), {} = none.
    """
    hi = make_hilbert(n_up, n_down)
    H = make_hamiltonian(hi, V0)
    vs = make_vstate(hi, a=a, c=c, paired=paired, agp=agp, n_chains=n_chains, n_samples=n_samples, n_discard=n_thermalise,
                     sigma=sigma, seed=seed)
    vs.sample()
    vs.n_discard_per_chain = n_discard

    driver = nk.driver.VMC(H, nk.optimizer.Sgd(learning_rate=lr), variational_state=vs,
                           preconditioner=KineticMetric() if preconditioner is None else preconditioner)
    log = nk.logging.RuntimeLog()
    driver.run(n_iter=n_iter, out=log, show_progress=progress)
    energies = onp.stack([onp.asarray(log["Energy"]["Mean"]).real, onp.asarray(log["Energy"]["Sigma"])], axis=-1)
    if plot:
        wf = "AGP" if agp else "paired" if paired else "Slater"
        plot_optimization(energies, f"N={n_up}+{n_down}, V0={V0:.4g}, {wf}-Jastrow" if title is None else title,
                          refs=reference_energies(n_up, n_down, V0) if refs is None else refs)
    return {k: onp.asarray(v) for k, v in vs.parameters.items()}, energies


# ---------------------------------------------------------------- momentum correlations

# Momentum distributions from the off-diagonal density matrices (Psi real, c_k = (2pi)^-1 int d^2r e^{-ik.r} psi(r)):
#   n_s(k)      = (2pi)^-2 sum_{i of spin s}  < cos(k.d_i) Psi(R_i')/Psi(R) / w(r') >            int d^2k n_s = N_s
#   G(k1, k2)   = <n_up(k1) n_down(k2)> = (2pi)^-4 sum_{i up, j down} < cos(k1.d_i + k2.d_j) Psi(R_ij')/Psi(R) / w w >
#   C(k1, k2)   = G(k1, k2) - n_up(k1) n_down(k2)      (0 for Psi = D_up D_down: the two spins are independent)
# R_i' = R with particle i moved to r' ~ w (Gaussian of width sigma_w around the trap centre), d_i = r' - r_i;
# R_ij' = R with i and j moved to two independent r', r'' ~ w. The integral over r' is done by Monte Carlo with weight w.
# Cooper pairs show up as C(p, -p) > 0 around p_F: opposite-spin particles with opposite momenta.

def offdiag_samples(vs, sigma_w=1.0, n_max=200_000, seed=0, chunk_size=2**16):
    """Displacements d and weights Psi(R')/Psi(R)/w for every particle (one-body) and every up-down pair (two-body).

    n_max: use at most this many of vs.samples (the two-body arrays have n_up*n_down entries per sample).
    chunk_size: Psi is evaluated on at most this many displaced configurations at once (S * n_up * n_down in total for
                the two-body part: 1.8M for 3+3, ~4 GB unchunked); the result does not depend on it.
    Returns d1 (S, N, D), w1 (S, N), d2 (S, P, 2, D), w2 (S, P), with P = n_up*n_down pairs ordered (i up, j down).
    The samples are kept in chain order, so contiguous blocks of S are independent (used for the error bars).
    """
    n_up, n_down = vs.hilbert.n_per_spin
    N = n_up + n_down
    X = jnp.asarray(vs.samples).reshape(-1, N, D)[:n_max]
    S = len(X)
    model = vs.model.clone(signed=True)
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))

    def log_w(r):                                           # log of the 2D Gaussian density w(r')
        return -jnp.sum(r**2, -1) / (2 * sigma_w**2) - jnp.log(2 * onp.pi * sigma_w**2)

    @jax.jit
    def _ratios(X, Xp, log_w_tot):                         # Psi(R')/Psi(R)/w for X (s, N, D), Xp (s, M, N, D)
        l0, s0 = model.apply(vs.variables, X.reshape(len(X), N * D))
        l1, s1 = model.apply(vs.variables, Xp.reshape(*Xp.shape[:2], N * D))
        return s1 * s0[:, None] * jnp.exp(l1 - l0[:, None] - log_w_tot)

    def ratios(X, Xp, log_w_tot):                          # the same, in chunks of samples
        c = max(1, chunk_size // Xp.shape[1])
        return jnp.concatenate([_ratios(X[i:i + c], Xp[i:i + c], log_w_tot[i:i + c]) for i in range(0, S, c)])

    # one-body: particle i -> r'
    rp = sigma_w * jax.random.normal(k1, (S, N, D))
    Xp = jnp.where(jnp.eye(N, dtype=bool)[None, :, :, None], rp[:, :, None, :], X[:, None])      # (S, N, N, D)
    w1 = ratios(X, Xp, log_w(rp))
    d1 = rp - X

    # two-body: up i -> r', down j -> r''
    pairs = [(i, n_up + j) for i in range(n_up) for j in range(n_down)]
    rp = sigma_w * jax.random.normal(k2, (S, len(pairs), 2, D))
    Xp = jnp.repeat(X[:, None], len(pairs), axis=1)
    for p, (i, j) in enumerate(pairs):
        Xp = Xp.at[:, p, i].set(rp[:, p, 0]).at[:, p, j].set(rp[:, p, 1])
    w2 = ratios(X, Xp, log_w(rp[:, :, 0]) + log_w(rp[:, :, 1]))
    I, J = onp.array(pairs).T
    d2 = jnp.stack([rp[:, :, 0] - X[:, I], rp[:, :, 1] - X[:, J]], axis=2)
    return d1, w1, d2, w2


def _mean_err(blocks):
    return blocks.mean(axis=0), blocks.std(axis=0, ddof=1) / onp.sqrt(len(blocks))


def pair_momentum_radial(off, n_up, p, n_blocks=50):
    """Angle-averaged C(p, -p) and n_s(p) on the grid p (magnitudes); cos averaged over the angle of p gives J0.

    For an isotropic state (closed shells) the angle average of n_up(p) n_down(-p) is n_up(p) n_down(p).
    Returns dict with "C", "G", "n_up", "n_down", each (mean, error) of shape (len(p),).
    Computed one block of samples at a time: the per-sample arrays (S, n_up*n_down, len(p)) are ~1 GB for 3+3.
    """
    from scipy.special import j0
    d1, w1, d2, w2 = (onp.asarray(a) for a in off)
    p = onp.asarray(p)
    S_b = len(w1) // n_blocks                                                                      # samples per block
    n_up_b, n_dn_b, G_b = [], [], []
    for b in range(n_blocks):
        s = slice(b * S_b, (b + 1) * S_b)
        one = j0(p * onp.linalg.norm(d1[s], axis=-1)[..., None]) * w1[s, :, None] / (2 * onp.pi)**2   # (S_b, N, len(p))
        n_up_b.append(one[:, :n_up].sum(1).mean(0))
        n_dn_b.append(one[:, n_up:].sum(1).mean(0))
        # k1 = p, k2 = -p: cos(p.(d_i - d_j)) -> J0(|p| |d_i - d_j|)
        rel = onp.linalg.norm(d2[s, :, 0] - d2[s, :, 1], axis=-1)
        G_b.append((j0(p * rel[..., None]) * w2[s, :, None]).sum(1).mean(0) / (2 * onp.pi)**4)
    n_up_b, n_dn_b, G_b = onp.array(n_up_b), onp.array(n_dn_b), onp.array(G_b)
    return dict(C=_mean_err(G_b - n_up_b * n_dn_b), G=_mean_err(G_b), n_up=_mean_err(n_up_b), n_down=_mean_err(n_dn_b))


def pair_momentum_map(off, n_up, p1, p2_grid, n_blocks=50, chunk=1000):
    """C(p1, p2) for a fixed p1 (D,) and p2 on a grid (M, D). Returns (mean, error), shape (M,).

    Sums are accumulated chunk by chunk (the per-sample array would be S x P x M), one block of samples at a time.
    """
    p1, K = jnp.asarray(p1), jnp.asarray(p2_grid)

    @jax.jit
    def chunk_sums(d1, w1, d2, w2):
        n_up_ = jnp.sum(jnp.cos(d1[:, :n_up] @ p1) * w1[:, :n_up])
        n_dn_ = jnp.sum(jnp.cos(d1[:, n_up:] @ K.T) * w1[:, n_up:, None], axis=(0, 1))
        G_ = jnp.sum(jnp.cos((d2[:, :, 0] @ p1)[..., None] + d2[:, :, 1] @ K.T) * w2[..., None], axis=(0, 1))
        return n_up_, n_dn_, G_

    S_b = len(off[1]) // n_blocks // chunk * chunk                 # samples per block, a multiple of chunk
    assert S_b > 0, "fewer samples than n_blocks * chunk"
    blocks = []
    for b in range(n_blocks):
        sums = [chunk_sums(*(a[i:i + chunk] for a in off)) for i in range(b * S_b, (b + 1) * S_b, chunk)]
        blocks.append([onp.asarray(sum(s[k] for s in sums)) / S_b for k in range(3)])
    n_up_b, n_dn_b, G_b = (onp.stack([bl[k] for bl in blocks]) for k in range(3))
    return _mean_err((G_b - n_up_b[:, None] * n_dn_b) / (2 * onp.pi)**4)
