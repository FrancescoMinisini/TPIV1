import numpy as onp
import typing
from math import factorial
from functools import partial
# from scipy.special import eval_hermite
from jax import hessian, grad, vmap
from jax import numpy as np
from numpy.polynomial.hermite import herm2poly
from tqdm import tqdm
from opt_plot import plot_optimization
import jax
# double precision: in float32 the energy is only accurate to ~5e-7, too coarse for the 1e-10 check
jax.config.update("jax_enable_x64", True)


RNG = onp.random.default_rng(1)

# number of particles
N = 8
n_up = 2
n_down = N - n_up
n_chains = 10
n_samples = 1000
D = 2

def hermite1d(x, n):
    c = [0]*n + [1]
    # c = [0 for i in range(n)]
    # c+=[1]
    
    #creates a polynomial in the hermite basis
    coeff = herm2poly(c)
    #converts from hermite basis to polynomial basis
    H = np.polyval(coeff[::-1], x)
    return H * np.exp(-0.5*x**2) / (
        np.pi**0.25 * np.sqrt(2.0**n * factorial(n))
    )

def hermite2d(nx, ny, x, y):
    return hermite1d(x, nx) * hermite1d(y, ny)

#as noted in notes we do (nx,ny): (s,0),(s-1,1)...(0,s)
def occupied_orbitals(n):
    labels = []
    s = 0
    while(len(labels)<n):
        for i in range(s+1):
            labels.append((s-i, i))
            if len(labels) == n:
                return labels
        s +=1 
    return labels
        

#Z is the mc samples of dimention (n_chians, N, D: x,y)
# we have to go through the Mij = phi_j ( z_i) where j is the j-th element in the labels and i is the i_th element in the coordinates
def orbital_values(Z,labels):
    N = Z.shape[1]
    x,y = Z[:,:,0], Z[:,:,1]
    M = np.stack([hermite2d(nx,ny, x, y) for nx, ny in labels],axis=-1)
    return M
    
def build_slaters(Z, n_up):
    N = Z.shape[1]
    M_up = orbital_values(Z[:,:n_up:,:], occupied_orbitals(n_up))
    M_down = orbital_values(Z[:,n_up:,:], occupied_orbitals(N-n_up))
    return M_up, M_down

# Jastrow widths s_k: fixed, geometrically spaced between R0/2 and 2.5; only the a_k (params, shape (8,)) are variational
R0 = 0.1
S_K = onp.geomspace(R0/2, 2.5, 8)

# jit: called at every Metropolis step, compiled it is ~10x faster than op-by-op execution
@partial(jax.jit, static_argnums=2)
def logpsi(Z, params, n_up):
    M_up, M_down = build_slaters(Z, n_up)
    s_up, D_up = np.linalg.slogdet(M_up)
    s_down, D_down = np.linalg.slogdet(M_down)
    return D_up + D_down + jastrow(Z, params, n_up)


# J = sum_{i up, j down} u(r_ij), u(r) = sum_k a_k exp(-r^2/2s_k^2); output shape (n_chains,)
def jastrow(Z, params, n_up):
    return jastrow_basis(Z, n_up) @ params

# O_k = d ln psi/d a_k: J is linear in the a_k, so O_k is the k-th Gaussian summed over the up-down pairs, shape (n_chains, 8)
@partial(jax.jit, static_argnums=1)
def jastrow_basis(Z, n_up):
    return np.sum(np.exp(-build_r2(Z, n_up)[..., None]/(2*S_K**2)), axis=(1, 2))

# M_kl = sum_i grad_i O_k . grad_i O_l, shape (n_chains, 8, 8). Its average is the Hessian of E(a) around an eigenstate:
# changing J by da.O raises the energy by 1/2 da.<M>.da (kinetic energy of the change)
@partial(jax.jit, static_argnums=1)
def jastrow_metric(Z, n_up):
    dO = vmap(jax.jacfwd(lambda z: jastrow_basis(z[None], n_up)[0]))(Z)   # (n_chains, 8, N, D)
    return np.einsum('cknd,clnd->ckl', dO, dO)


# N=4 (2+2) open shell: phi_x=(1,0) and phi_y=(0,1) are degenerate, the single determinant picks phi_x for both spins.
# Paired state: Psi = sum_{p=x,y} D_up[phi_0,phi_p] D_down[phi_0,phi_p] e^J
# Each entry of PAIRED_DETS is one term: (orbitals of the up particles, orbitals of the down particles)
PAIRED_DETS = (
    # up, down
    (((0, 0), (1, 0)), ((0, 0), (1, 0))),
    (((0, 0), (0, 1)), ((0, 0), (0, 1))),
)

# log|sum_t D_up^t D_down^t| + J for a sum of determinant products (dets is a tuple like PAIRED_DETS, static for jit)
# the terms can have opposite signs, so we keep the sign of each one from slogdet and add them with a signed logsumexp:
# log|sum_t s_t e^{l_t}| without overflow, and still differentiable for grad and hessian
@partial(jax.jit, static_argnums=(2, 3))
def logpsi_multidet(Z, params, n_up, dets):
    logs, signs = [], []
    for up_labels, down_labels in dets:
        assert len(up_labels) == n_up and len(down_labels) == Z.shape[1] - n_up, "orbitals do not match N_up, N_down"
        s_up, l_up = np.linalg.slogdet(orbital_values(Z[:, :n_up, :], up_labels))
        s_down, l_down = np.linalg.slogdet(orbital_values(Z[:, n_up:, :], down_labels))
        logs.append(l_up + l_down)
        signs.append(s_up * s_down)
    # return_sign=True is needed: without it logsumexp gives nan whenever the sum is negative (half of the configurations)
    log_det, _ = jax.nn.logsumexp(np.stack(logs, axis=-1), axis=-1, b=np.stack(signs, axis=-1), return_sign=True)
    return log_det + jastrow(Z, params, n_up)

# same signature as logpsi, so it can be passed to sample_mcmc in its place (only for n_up = n_down = 2)
def logpsi_paired(Z, params, n_up):
    return logpsi_multidet(Z, params, n_up, PAIRED_DETS)


def build_r2(Z, n_up):
    up = Z[:,:n_up,]
    down = Z[:,n_up:,:]
    diff = up[:, :, None, :] - down[:, None, :, :]
    return np.sum(diff**2, axis=-1)
# r.shape = (n_chains, n_up, n_down)

def initialize_J_params(jastrow_cutoff, sigma):
    return RNG.normal(0, sigma, jastrow_cutoff)

def exact_energy(n_up, n_down):
    return sum(nx+ny+1 for nx,ny in occupied_orbitals(n_up)) + \
           sum(nx+ny+1 for nx,ny in occupied_orbitals(n_down))


def metropolis_step(logpsi, Z, logpsi_Z, step_size, params, n_up, RNG=RNG):
    Z_prime = Z.copy()
    # Z has shape (n_chains, N, D)
    Z_prime += RNG.uniform(-step_size, step_size, size=Z.shape)
    logpsi_Z_prime = logpsi(Z_prime, params, n_up)
    R = np.exp(np.minimum(0., 2*(logpsi_Z_prime-logpsi_Z)))
    accept = R > np.asarray(RNG.random(Z.shape[0]))
    Z_new = np.where(accept[:, None, None], Z_prime, Z)
    
    logpsi_new = np.where(
        accept, logpsi_Z_prime, logpsi_Z
    )

    return Z_new, logpsi_new, accept

# E = -.5 sum(lapl L + grad L^2) + .5*(x^2 +y^2)
# logpsi: the wavefunction whose local energy we want (logpsi or logpsi_paired), it must be the one we sample from
def local_energy_single(Z, params, n_up, V0, logpsi=logpsi):
    return kinetic(Z, params, n_up, logpsi) + potential(Z, n_up, V0)

# vmap works like an iterator over more complex expressions: it batchifies them
# here it maps over the chains: Z.shape = (n_chains, N, D) -> output.shape = (n_chains,)
# jit: local_energy is now called once per recorded sample, without jit jax would re-trace grad and hessian at every call
# logpsi is static: jit compiles one version per wavefunction
@partial(jax.jit, static_argnames=("n_up", "logpsi"))
def local_energy(Z, params, n_up, V0, logpsi=logpsi):
    f = lambda z: local_energy_single(z, params, n_up, V0, logpsi)
    return vmap(f)(Z)


def kinetic(z, params, n_up, logpsi=logpsi):
    f = lambda x: logpsi(x[None, ...], params, n_up)[0]
    gradL = grad(f)(z)
    hess = hessian(f)(z)
    lapl = np.trace(hess.reshape(z.size, z.size))
    return -0.5 * (lapl + np.sum(gradL**2))

# z has shape (N,D)
def potential(z, n_up, V0, R0=0.1):

    # Harmonic trap
    V_trap = 0.5 * np.sum(z**2)

    # Opposite-spin pair distances
    up = z[:n_up]
    down = z[n_up:]

    diff = up[:, None, :] - down[None, :, :]
    r = np.sqrt(np.sum(diff**2, axis=-1))

    # Interaction potential
    q = np.exp(-2.0 * r / R0)
    V_int = -V0 * np.sum(4.0 * q / (1.0 + q)**2)

    return V_trap + V_int

# sweep_step = number of Metropolis steps between two recorded samples (thinning, to reduce correlation)
# No configuration is stored: at every recorded sample we measure E_L and V of each chain and update running averages.
# Returns
#   energy, error   : running estimate after every recorded sample, shape (n_samples,): energy[i] is the mean of E_L
#                     over the first i+1 samples, error[i] its standard error from the spread of the n_chains
#                     independent chain means. The final results are energy[-1], error[-1]
#   sigma           : running standard deviation of E_L inside a chain, shape (n_samples,), final value sigma[-1]
#                     (0 for an exact eigenstate: zero-variance benchmark; sigma[0] is nan, one sample has no spread)
#   acceptance_rate : fraction of accepted moves after thermalisation
#   V               : potential energy of every recorded sample, shape (n_samples, n_chains); one number per sample
#                     (N*D times smaller than the configurations), kept for the autocorrelation and the running mean
#   gradient        : dE/da_k = 2(<E_L O_k> - <E_L><O_k>), O_k = d ln psi/d a_k, shape (8,) (needs "energy" too)
#   hessian         : <M_kl>, approximate Hessian of E(a), shape (8, 8) (returned together with gradient)
#   pair            : (r, P) opposite-spin pair distribution P_updown(r) on 80 bins in 0 < r < 4, per pair and per unit
#                     area, so that its integral over d^2r is 1 (for N=2 it is |f_0(r)|^2)
#   Z               : last configuration of every chain, to restart from it with Z0
def sample_mcmc(logpsi, n_particles, n_samples, n_discard, step_size, n_up, n_chains, Z0=None, RNG=RNG, sweep_step=1, measures=("energy", "V", "acceptance"), r_edges=None, params=onp.zeros(len(S_K)), V0=0.0, progress=True):

    measures = set(measures)
    allowed = {"energy", "V", "density", "acceptance", "gradient", "pair"}
    if not measures <= allowed:
        raise ValueError(f"Unknown measures: {measures - allowed}")

    results = {}

    # Initialization
    if Z0 is None:
        Z = np.asarray(RNG.normal(size=(n_chains, n_particles, D)))
    else:
        Z = np.asarray(Z0)
        assert Z.shape == (n_chains, n_particles, D)

    logpsi_Z = logpsi(Z, params, n_up)

    # Thermalisation
    for _ in tqdm(range(n_discard * sweep_step), desc="thermalisation", disable=not progress):
        Z, logpsi_Z, _ = metropolis_step(
            logpsi, Z, logpsi_Z, step_size, params, n_up, RNG
        )

    # Initialize only requested measurements
    if "energy" in measures:
        E_mean = onp.zeros(n_chains)
        E_M2 = onp.zeros(n_chains)

        energy = onp.empty(n_samples)
        error = onp.empty(n_samples)
        sigma = onp.empty(n_samples)

    if "gradient" in measures:
        O_mean = onp.zeros((n_chains, len(params)))
        EO_mean = onp.zeros((n_chains, len(params)))
        M_mean = onp.zeros((n_chains, len(params), len(params)))

    if "V" in measures:
        V = onp.empty((n_samples, n_chains))

    if "density" in measures:
        if r_edges is None:
            r_edges = onp.linspace(0, 5, 101)

        n_bins = len(r_edges) - 1
        radial_hist = onp.zeros((n_chains, n_bins), dtype=int)

    if "acceptance" in measures:
        n_accepted = onp.zeros(n_chains)

    if "pair" in measures:
        pair_edges = onp.linspace(0, 4, 81)
        pair_hist = onp.zeros(len(pair_edges) - 1)

    # Sampling
    for i in tqdm(range(n_samples), desc="sampling", disable=not progress):

        for _ in range(sweep_step):
            Z, logpsi_Z, accept = metropolis_step(
                logpsi, Z, logpsi_Z, step_size, params, n_up, RNG
            )

            if "acceptance" in measures:
                n_accepted += accept

        # Energy
        if "energy" in measures:
            eloc = onp.asarray(local_energy(Z, params, n_up, V0, logpsi))

            delta = eloc - E_mean
            E_mean += delta / (i + 1)
            E_M2 += delta * (eloc - E_mean)

            energy[i] = E_mean.mean()
            error[i] = E_mean.std(ddof=1) / onp.sqrt(n_chains)
            sigma[i] = (
                onp.sqrt(onp.mean(E_M2) / i)
                if i > 0 else onp.nan
            )

            if "gradient" in measures:
                O = onp.asarray(jastrow_basis(Z, n_up))
                M_mean += (onp.asarray(jastrow_metric(Z, n_up)) - M_mean) / (i + 1)
                O_mean += (O - O_mean) / (i + 1)
                EO_mean += (eloc[:, None] * O - EO_mean) / (i + 1)

        # Potential
        if "V" in measures:
            V[i] = onp.asarray(vmap(lambda z: potential(z, n_up, V0))(Z))

        # Radial density histogram
        if "density" in measures:
            radii = onp.linalg.norm(onp.asarray(Z), axis=-1)

            bins = onp.searchsorted(r_edges, radii, side="right") - 1
            valid = (bins >= 0) & (bins < n_bins)

            indices = (
                onp.arange(n_chains)[:, None] * n_bins + bins
            )[valid]

            radial_hist += onp.bincount(
                indices, minlength=n_chains * n_bins
            ).reshape(n_chains, n_bins)

        # Opposite-spin pair distances r_ij, i up, j down
        if "pair" in measures:
            pair_hist += onp.histogram(onp.sqrt(onp.asarray(build_r2(Z, n_up))), bins=pair_edges)[0]

    # Return only requested measurements
    if "energy" in measures:
        results["energy"] = {
            "mean": energy,
            "error": error,
            "sigma": sigma
        }

    if "V" in measures:
        results["V"] = V

    if "density" in measures:
        results["density"] = {
            "hist": radial_hist,
            "edges": r_edges
        }

    if "acceptance" in measures:
        results["acceptance"] = (
            n_accepted.mean() / (n_samples * sweep_step)
        )

    if "gradient" in measures:
        results["gradient"] = 2 * (EO_mean.mean(axis=0) - E_mean.mean() * O_mean.mean(axis=0))
        results["hessian"] = M_mean.mean(axis=0)

    if "pair" in measures:
        areas = onp.pi * (pair_edges[1:]**2 - pair_edges[:-1]**2)
        n_counts = n_samples * n_chains * n_up * (n_particles - n_up)
        results["pair"] = ((pair_edges[1:] + pair_edges[:-1]) / 2, pair_hist / (n_counts * areas))

    results["Z"] = Z
    return results


# Gradient descent on the Jastrow coefficients, one short VMC run per iteration, with the gradient preconditioned by the
# Hessian (Newton step): a <- a - lr * M^-1 dE/da.
# Plain a <- a - lr * dE/da is far too slow here: the curvature of E(a) differs by ~1000 between the narrow and the wide
# Gaussians, so a step small enough for the narrow ones leaves the wide ones (the long-range part of u) almost unchanged.
# params=None starts from a_k = 0, i.e. the Stage 1 wavefunction; for N > 2 pass the optimized N=2 parameters.
# The chains continue from one iteration to the next (Z0), so only the first run needs a full thermalisation.
# The energies of the iterations are noisy (few samples each): for the final energy do one long sample_mcmc run at the result.
# Returns the final a_k and the energy and its error at every iteration (to check convergence)
# plot=True shows the energy at every iteration (opt_plot.plot_optimization); title labels the plot (default: wavefunction, N, V0)
def optimize_jastrow(logpsi, n_particles, n_up, V0, params=None, n_iter=30, lr=0.5, n_samples=50, n_discard=200, n_chains=100, step_size=0.5,
                     plot=True, title=None):
    params = onp.zeros(len(S_K)) if params is None else onp.array(params, dtype=float)
    Z, energies = None, []
    for it in tqdm(range(n_iter), desc="optimization"):
        res = sample_mcmc(logpsi, n_particles, n_samples, n_discard if Z is None else 10, step_size, n_up, n_chains, Z0=Z,
                          measures=("energy", "gradient"), params=params, V0=V0, progress=False)
        Z = res["Z"]
        params = params - lr * onp.linalg.solve(res["hessian"], res["gradient"])
        energies.append((res["energy"]["mean"][-1], res["energy"]["error"][-1]))
    if plot:
        plot_optimization(energies, f"{getattr(logpsi, '__name__', 'logpsi')}, N={n_particles} ({n_up} up), V0={V0:.4g}" if title is None else title)
    return params, onp.array(energies)

def n_exact(r):
    return onp.exp(-r**2) / onp.pi * (
        3 + 2*r**2 + 1.5*r**4
    )


def density_from_hist(hist, edges, n_samples):
    areas = onp.pi * (edges[1:]**2 - edges[:-1]**2)
    centers = (edges[:-1] + edges[1:]) / 2

    # Density estimated separately for every chain
    density_chains = hist / (n_samples * areas[None, :])

    density = density_chains.mean(axis=0)
    error = density_chains.std(axis=0, ddof=1) / onp.sqrt(
        hist.shape[0]
    )

    return centers, density, error

# Correlation monitoring
# E_L is constant for these exact eigenstates (its autocorrelation is 0/0), so we monitor the potential
# energy V = 1/2 sum_i r_i^2 of every recorded sample, obs shape (n_samples, n_chains)
# C(t) = <dO_s dO_{s+t}> / <dO^2>, dO = O - chain mean, averaged over s and over chains
def autocorrelation(obs, max_lag=100):
    dO = obs - obs.mean(axis=0)
    return onp.array([onp.mean(dO[:len(dO)-t] * dO[t:]) for t in range(min(max_lag, len(dO)//2))]) / onp.mean(dO**2)

# integrated autocorrelation time tau = 1 + 2 sum_t C(t), summed until C(t) first drops below 0:
# samples ~tau recorded steps apart are roughly independent, so n_samples/tau is the effective number of samples
def autocorrelation_time(C):
    cut = onp.argmax(C < 0) if onp.any(C < 0) else len(C)
    return 1 + 2 * onp.sum(C[1:cut])

