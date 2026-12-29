"""Continuous-space 2D trapped spin-1/2 fermions in NetKet.

Install: python -m pip install netket matplotlib
Run:     python netket_fermion_vmc.py --n-up 2 --n-down 6 --V0 0
         python netket_fermion_vmc.py --n-up 2 --n-down 2 --paired --V0 10
V0 is the potential depth, NOT the two-body binding energy E_B.
Units: hbar = m = omega = 1.
"""
from __future__ import annotations

import argparse
from functools import partial
from math import factorial

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
import netket as nk
import optax
import math
from flax.traverse_util import flatten_dict, unflatten_dict


def occupied_orbitals(n):
    """2D oscillator shells, ordered (s,0),(s-1,1),...,(0,s)."""
    labels = []
    s = 0
    while len(labels) < n:
        labels.extend((s-i, i) for i in range(s+1))
        s += 1
    return tuple(labels[:n])


def exact_energy(n_up, n_down):
    return sum(nx+ny+1 for n in (n_up, n_down)
               for nx, ny in occupied_orbitals(n))


def hermite_factor(x, n):
    """Normalized physicists' Hermite polynomial, without exp(-x²/2)."""
    h0 = jnp.ones_like(x)
    if n == 0:
        h = h0
    else:
        h1 = 2*x
        for k in range(1, n):
            h0, h1 = h1, 2*x*h1 - 2*k*h0
        h = h1
    return h / (np.pi**0.25 * np.sqrt(2.0**n * factorial(n)))


def orbital_matrix(r, labels):
    """Shape (..., particles, orbitals); common Gaussian factored out."""
    x, y = r[..., 0], r[..., 1]
    return jnp.stack([hermite_factor(x, nx)*hermite_factor(y, ny)
                      for nx, ny in labels], axis=-1)


def opposite_spin_r2(r, n_up):
    d = r[..., :n_up, None, :] - r[..., None, n_up:, :]
    return jnp.sum(d*d, axis=-1)

class SlaterJastrow(nn.Module):
    n_up: int
    n_down: int
    extra_shells: int = 1
    jastrow_sum_cutoff: int = 8
    optimize_orbitals: bool = True

    def setup(self):

        min_shells = math.ceil((math.sqrt(1 + 8 * max(self.n_up, self.n_down)) - 1) / 2)

        n_shells = min_shells + self.extra_shells

        K = n_shells * (n_shells + 1) // 2

        self.labels = occupied_orbitals(K)

        # Orbital coefficient matrices
        if self.optimize_orbitals:
            self.C_up = self.param("C_up",lambda key: jnp.eye(K, dtype=jnp.float64)[:, :self.n_up])
            self.C_down = self.param( "C_down",lambda key: jnp.eye(K, dtype=jnp.float64)[:, :self.n_down])

        else:
            self.C_up = jnp.eye(K, dtype=jnp.float64)[:, :self.n_up]
            self.C_down = jnp.eye(K, dtype=jnp.float64)[:, :self.n_down]

        # Jastrow parameters
        self.a = self.param("A", lambda key: jnp.zeros((self.jastrow_sum_cutoff,), dtype=jnp.float64))

        self.log_widths = self.param("log_widths", lambda key: jnp.log( jnp.geomspace(0.05, 2.5, self.jastrow_sum_cutoff)))

    def slater_matrices(self, up, down):
        phi_up = orbital_matrix(up, self.labels)
        phi_down = orbital_matrix(down, self.labels)

        D_up = phi_up @ self.C_up
        D_down = phi_down @ self.C_down

        return D_up, D_down

    def jastrow(self, r):
        r2 = opposite_spin_r2(r, self.n_up)
        widths = jnp.exp(self.log_widths)
        basis = jnp.exp(-r2[..., None] / (2 * widths**2))
        
        return jnp.sum(basis, axis=(-3, -2)) @ self.a

    def signed_logpsi(self, x):

        r = x.reshape(x.shape[:-1] + (self.n_up + self.n_down, 2) )

        up = r[..., :self.n_up, :]
        down = r[..., self.n_up:, :]

        D_up, D_down = self.slater_matrices(up, down)

        sign_up, logdet_up = jnp.linalg.slogdet(D_up)
        sign_down, logdet_down = jnp.linalg.slogdet(D_down)

        sign = sign_up * sign_down
        logdet = logdet_up + logdet_down

        gaussian = -0.5 * jnp.sum(r**2, axis=(-2, -1))

        logpsi = logdet + gaussian + self.jastrow(r)

        return sign, logpsi

    def __call__(self, x):
        return self.signed_logpsi(x)[1]

class AGPJastrow(nn.Module):
    n_up: int
    n_down: int
    extra_shells: int = 1
    jastrow_sum_cutoff: int = 8
    pair_tail: float = 0.05

    def setup(self):

        min_shells = math.ceil((math.sqrt(1 + 8 * max(self.n_up, self.n_down)) - 1) / 2)

        n_shells = min_shells + self.extra_shells

        K = n_shells * (n_shells + 1) // 2

        self.labels = occupied_orbitals(K)
        
        self.n_pairs = min(self.n_up, self.n_down)
        self.n_unpaired = abs(self.n_up - self.n_down)
        self.G = self.param("G",lambda key: jnp.diag( jnp.where( jnp.arange(K) < self.n_pairs, 1.0, self.pair_tail )))
        self.a = self.param("A", lambda key: jnp.zeros((self.jastrow_sum_cutoff,), dtype= jnp.float64))
        if self.n_unpaired > 0:
            self.U = self.param( "U", lambda key: jnp.eye(K, dtype=jnp.float64)[ :, self.n_pairs:self.n_pairs+self.n_unpaired])
        
        # No because this numerically doesnt work, we want to optimize their logarithm
        # self.S = self.param("S", nn.initializers.zeros_init(), (len(self.jastrow_sum_cutoff),), jnp.float64)
        self.log_widths = self.param("log_widths", lambda key: jnp.log( jnp.geomspace(0.05, 2.5, self.jastrow_sum_cutoff)
    )
)

    def orbitals(self, up, down):
        return orbital_matrix(up, self.labels), orbital_matrix(down, self.labels)

    def pairing_matrix(self, up, down):
        phi_up, phi_down = self.orbitals(up, down)

        A = phi_up @ self.G @ jnp.swapaxes(phi_down, -1, -2)

        if self.n_up > self.n_down:
            unpaired = phi_up @ self.U
            A = jnp.concatenate( (A, unpaired), axis=-1 )

        elif self.n_down > self.n_up:
            unpaired = phi_down @ self.U
            A = jnp.concatenate( (A, jnp.swapaxes(unpaired, -1, -2)), axis=-2 )

        return A

    def jastrow(self, r):
        r2 = opposite_spin_r2(r, self.n_up)
        widths = jnp.exp(self.log_widths)
        basis = jnp.exp( -r2[..., None] / (2 * widths**2))
        return jnp.sum(basis, axis=(-3, -2)) @ self.a

    def signed_logpsi(self, x):

        r = x.reshape( x.shape[:-1] + (self.n_up + self.n_down, 2) )

        up = r[..., :self.n_up, :]
        down = r[..., self.n_up:, :]

        sign, logdet = jnp.linalg.slogdet( self.pairing_matrix(up, down) )

        gaussian = -0.5 * jnp.sum(r**2, axis=(-2, -1))

        #   We removed the gaussian term in each orbitals. so it comes back here
        logpsi = logdet + gaussian + self.jastrow(r)

        return sign, logpsi

    def __call__(self, x):
        return self.signed_logpsi(x)[1]


def gaussians(r2, log_widths):
    """exp(-r²/2w²) for every width; shape (..., widths)."""
    return jnp.exp(-r2[..., None] / (2 * jnp.exp(log_widths)**2))


class AGPGeneralJastrow(AGPJastrow):
    """AGPJastrow plus two optional extensions; with all new coefficients at 0 it is AGPJastrow.

    general_jastrow: same-spin, one-body, centre-dependent pair and three-body terms in J.
    short_range_pairs: Gaussians of |r_up - r_down| in the pairing matrix, so in the determinant.
    """
    general_jastrow: bool = True
    short_range_pairs: bool = True

    def setup(self):
        super().setup()

        def coefficients(name, *shape):
            return self.param(name, lambda key: jnp.zeros(shape, dtype=jnp.float64))

        def log_widths(name, smallest, largest, n):
            return self.param(name, lambda key: jnp.log(jnp.geomspace(smallest, largest, n)))

        if self.general_jastrow:
            # Same spin
            self.b = coefficients("B", 6)
            self.log_widths_same = log_widths("log_widths_same", 0.2, 2.5, 6)
            # One body
            self.c = coefficients("C", 5)
            self.q = coefficients("Q")
            self.log_widths_one = log_widths("log_widths_one", 0.5, 3.0, 5)
            # Opposite spin, depending on the centre of the pair
            self.e = coefficients("E", 6, 3)
            self.log_widths_pair = log_widths("log_widths_pair", 0.1, 2.0, 6)
            self.log_widths_centre = log_widths("log_widths_centre", 0.6, 2.0, 3)
            # Three body
            self.f = coefficients("F", 5, 5)
            self.log_widths_three = log_widths("log_widths_three", 0.12, 2.0, 5)

        if self.short_range_pairs:
            self.d = coefficients("D", 8)
            self.log_widths_short = log_widths("log_widths_short", 0.08, 2.0, 8)

    def pairing_matrix(self, up, down):
        A = super().pairing_matrix(up, down)
        if self.short_range_pairs:
            r2 = jnp.sum((up[..., :, None, :] - down[..., None, :, :])**2, axis=-1)
            short = gaussians(r2, self.log_widths_short) @ self.d
            A = A.at[..., :self.n_up, :self.n_down].add(short)   # not the unpaired columns/rows
        return A

    def same_spin(self, s):
        i, j = np.triu_indices(s.shape[-2], 1)
        r2 = jnp.sum((s[..., i, :] - s[..., j, :])**2, axis=-1)
        return jnp.sum(gaussians(r2, self.log_widths_same), axis=-2) @ self.b

    def one_body(self, r):
        r2 = jnp.sum(r**2, axis=-1)
        return jnp.sum(gaussians(r2, self.log_widths_one), axis=-2) @ self.c - self.q * jnp.sum(r2, axis=-1)

    def centre_pair(self, r2, up, down):
        centre = (up[..., :, None, :] + down[..., None, :, :]) / 2
        g = gaussians(r2, self.log_widths_pair)
        h = gaussians(jnp.sum(centre**2, axis=-1), self.log_widths_centre)
        return jnp.sum((g @ self.e) * h, axis=(-3, -2, -1))

    def three_body(self, r2):
        """sum_i sum_{j != j'} F_kl g_k(r_ij) g_l(r_ij'), with j, j' of opposite spin to i."""
        F = (self.f + self.f.T) / 2
        g = gaussians(r2, self.log_widths_three)
        J = 0.
        for axis in (-2, -3):            # i is an up particle, then a down particle
            s = jnp.sum(g, axis=axis)
            J = J + jnp.sum((s @ F) * s, axis=(-2, -1)) - jnp.sum((g @ F) * g, axis=(-3, -2, -1))   # minus j = j'
        return J

    def jastrow(self, r):
        J = super().jastrow(r)
        if self.general_jastrow:
            up = r[..., :self.n_up, :]
            down = r[..., self.n_up:, :]
            r2 = opposite_spin_r2(r, self.n_up)
            J = (J + self.same_spin(up) + self.same_spin(down) + self.one_body(r)
                 + self.centre_pair(r2, up, down) + self.three_body(r2))
        return J


def potential(x, *, n_up, n_down, V0, R0, L=1):
    """Local potential on ONE flattened configuration, for NetKet."""
    r = x.reshape(n_up+n_down, 2)
    trap = 0.5*jnp.sum(r*r)
    # # Stable sech²(r/R0) without overflow of cosh.
    # q = jnp.exp(-2*jnp.sqrt(opposite_spin_r2(r, n_up))/R0)
    # sec = V0*jnp.sum(4*q/(1+q)**2)
    # return trap - sec
    r2 = opposite_spin_r2(r, n_up)
    rij = jnp.sqrt(r2)
    V1 = V0 * jnp.exp(-r2 / (2 * R0**2))
    V2 = -V0 * (rij / L) * jnp.exp(-r2 / (8 * R0**2))

    return trap + jnp.sum(V1 + V2)


# build_system(ansatz=...): AGPJastrow, SlaterJastrow, or AGPGeneralJastrow with (general_jastrow, short_range_pairs)
AGP_EXTENSIONS = {"agp_jastrow": (True, False), "agp_pair": (False, True), "agp_jastrow_pair": (True, True)}
# Defined in nqs.py: all of them contain the general Jastrow, so they start from a saved agp_jastrow_pair
NQS = ("agp_backflow", "agp_neural_backflow", "agp_ferminet", "ferminet")
ANSATZE = ("agp", "slater", *AGP_EXTENSIONS, *NQS)


def build_system( n_up=2, n_down=2, V0=0.0, R0=0.1, extra_shells=1, jastrow_sum_cutoff=8, pair_tail=0.05, n_chains=100, samples_per_chain=50, sigma=0.3, sweep_size=10, discard=200, seed=1, params_init=None, chunk_size=None, ansatz="agp", ):
    """Create the continuum Hilbert space, H, V, and MC variational state."""
    if ansatz not in ANSATZE:
        raise ValueError(f"Unknown ansatz {ansatz!r}: use one of {ANSATZE}.")
    if R0 <= 0 or V0 > 0:
        raise ValueError("Require R0 > 0 and V0 <= 0 (attractive, as in the paper).")
    if min(n_up, n_down) < 1:
        raise ValueError("Require n_up > 0 and n_down > 0.")
    if extra_shells < 0:
        raise ValueError("extra_shells must be nonnegative.")

    # Hilbert space

    hi = nk.hilbert.Particle(N=(n_up, n_down), D=2)

    # Hamiltonian
    V = nk.operator.PotentialEnergy( hi, partial( potential, n_up=n_up, n_down=n_down, V0=V0, R0=R0 ))
    H = nk.operator.KineticEnergy(hi, mass=1.0) + V

    # Variational ansatz
    if ansatz == "agp":
        model = AGPJastrow( n_up, n_down, extra_shells, jastrow_sum_cutoff, pair_tail )
    elif ansatz in AGP_EXTENSIONS:
        model = AGPGeneralJastrow( n_up, n_down, extra_shells, jastrow_sum_cutoff, pair_tail, *AGP_EXTENSIONS[ansatz] )
    elif ansatz in NQS:
        from nqs import MODELS      # nqs.py imports this file
        model = MODELS[ansatz]( n_up, n_down, extra_shells, jastrow_sum_cutoff, pair_tail )
    else:
        model = SlaterJastrow( n_up, n_down, extra_shells, jastrow_sum_cutoff )

    # Sampler
    sampler = nk.sampler.MetropolisGaussian( hi, sigma=sigma, n_chains=n_chains, sweep_size=sweep_size, reset_chains=False, dtype=jnp.float64 )

    # Variational state with default initialization
    vs = nk.vqs.MCState( sampler, model, n_samples=n_chains * samples_per_chain, n_discard_per_chain=discard, seed=seed, sampler_seed=seed + 1, chunk_size=chunk_size )

    # Override selected initial parameters
    if params_init is not None:
        params = flatten_dict(vs.parameters, sep="/")     # the networks of nqs.py have nested parameters
        for name, value in params_init.items():
            if name not in params:
                raise ValueError(f"Unknown parameter: {name}")
            value = jnp.asarray(
                value, dtype=params[name].dtype
            )
            
            if value.shape != params[name].shape:
                raise ValueError(
                    f"{name}: expected {params[name].shape}, "
                    f"got {value.shape}"
                )

            params[name] = value

        # Preserve the original PyTree structure
        vs.parameters = unflatten_dict(params, sep="/")

    return H, V, vs


def chunk_for(n_samples, max_chunk):
    """Largest divisor of n_samples up to max_chunk (NetKet needs chunk_size | n_samples).

    E_L needs the full (2N x 2N) Hessian of log psi per sample: with 10+10 and
    30k samples at once that is >3 GB; 2000 at a time peaks at ~0.75 GB.
    """
    return max(d for d in range(1, min(n_samples, max_chunk)+1) if n_samples % d == 0)


def shrink_sigma(target_acceptance=0.5, factor=0.9, sigma_min=1e-3):
    """driver.run callback: sigma *= factor after every iteration whose acceptance < target.

    Only ever decreases sigma; target_acceptance=0 keeps it fixed. Logs sigma.
    """
    def callback(step, log_data, driver):
        vs = driver.state
        sigma = float(vs.sampler.rule.sigma)
        log_data["sigma"] = sigma               # the sigma this iteration sampled with
        acc = vs.sampler_state.acceptance       # of this iteration's sampling only
        if acc is not None and acc < target_acceptance and sigma > sigma_min:
            chains = vs.sampler_state           # setting vs.sampler redraws the chains: keep them
            vs.sampler = vs.sampler.replace(rule=nk.sampler.rules.GaussianRule(max(factor*sigma, sigma_min)))
            vs.sampler_state = chains
        return True
    return callback

def optimize(H, vs, n_iter=100, lr=0.02, diag_shift=0.1,
             discard_per_iteration=10, target_acceptance=0.5, max_norm=None):
    """NetKet VMC using stochastic reconfiguration (natural gradient).

    The Gaussian step shrinks while acceptance < target_acceptance (see shrink_sigma);
    vs keeps the final step, so a later production sample uses it too.
    max_norm clips the norm of the natural gradient: the extended AGPs diverge without it at large lr.
    """
    # Warm up once with the initial discard configured in build_system.
    vs.sample()
    vs.n_discard_per_chain = discard_per_iteration
    # Molto piu conveniente risolvere the n_params x n_params linear system with a direct solver, instead of using the iterative conjugate gradient. The latter is more memory efficient, but slower and less stable for small systems.
    # Risulta essere per ora molto piu veloce
    optimizer = optax.sgd(lr)
    if max_norm is not None:
        optimizer = optax.chain(optax.clip_by_global_norm(max_norm), optimizer)
    driver = nk.driver.VMC(
        H, optimizer, variational_state=vs,
        # preconditioner=nk.optimizer.SR(diag_shift=diag_shift))
        preconditioner=nk.optimizer.SR(solver=nk.optimizer.solver.cholesky, diag_shift=diag_shift))

    log = nk.logging.RuntimeLog()
    driver.run(n_iter=n_iter, out=log, callback=shrink_sigma(target_acceptance))
    return log


def local_values(vs, op):
    """Support both recent LocalEstimators and older plain-array outputs."""
    result = vs.local_estimators(op)
    if hasattr(result, "data") and not isinstance(result, (np.ndarray, jax.Array)):
        result = result.data
    return np.asarray(result).real


def autocorrelation(obs, max_lag=100):
    """Input: (chains, recorded steps); output: normalized ACF."""
    obs = np.asarray(obs)
    delta = obs - obs.mean(axis=1, keepdims=True)
    variance = np.mean(delta**2)
    if variance == 0:
        return np.full(min(max_lag, obs.shape[1]//2), np.nan)
    return np.array([
        np.mean(delta[:, :delta.shape[1]-lag]*delta[:, lag:])/variance
        for lag in range(min(max_lag, delta.shape[1]//2))])


def autocorrelation_time(C):
    """1 + 2 sum of positive-lag ACF until the first negative value."""
    C = np.asarray(C)
    if C.size == 0 or not np.all(np.isfinite(C)):
        return np.nan
    negative = np.flatnonzero(C[1:] < 0)
    cut = negative[0]+1 if negative.size else C.size
    return 1 + 2*np.sum(C[1:cut])


def running_energy(eloc):
    """Original running chain statistics, with shape (recorded steps,)."""
    e = np.asarray(eloc)
    count = np.arange(1, e.shape[1]+1)
    means = np.cumsum(e, axis=1)/count
    m2 = np.maximum(np.cumsum(e*e, axis=1)-count*means**2, 0)
    sigma = np.full(e.shape[1], np.nan)
    sigma[1:] = np.sqrt(m2[:, 1:].mean(axis=0)/(count[1:]-1))
    error = (means.std(axis=0, ddof=1)/np.sqrt(e.shape[0])
             if e.shape[0]>1 else np.full(e.shape[1], np.nan))
    return dict(mean=means.mean(axis=0), error=error, sigma=sigma)


def exact_radial_density(r, n_up, n_down, n_angles=128):
    """Angular average of the occupied noninteracting oscillator orbitals.

    Also valid for the fixed 2+2 paired state: the x and y shell orbitals
    have the same angular average. Integrates to N over the plane.
    """
    r = jnp.asarray(r)
    theta = jnp.linspace(0, 2*jnp.pi, n_angles, endpoint=False)
    x = r[..., None]*jnp.cos(theta)
    y = r[..., None]*jnp.sin(theta)
    density = jnp.zeros_like(x)
    for n in (n_up, n_down):
        for nx, ny in occupied_orbitals(n):
            density += (hermite_factor(x, nx)*hermite_factor(y, ny))**2
    return np.asarray(jnp.mean(density, axis=-1)*jnp.exp(-r*r))


def density_from_samples(r, edges):
    """Total particle density n(r), integral over d²r = N (full range)."""
    areas = np.pi*np.diff(edges**2)
    radii = np.linalg.norm(r, axis=-1)
    chains = np.stack([np.histogram(chain, bins=edges)[0]
                       for chain in radii])
    densities = chains/(r.shape[1]*areas[None, :])
    mean = densities.mean(axis=0)
    error = densities.std(axis=0, ddof=1)/np.sqrt(r.shape[0]) if r.shape[0]>1 else np.full_like(mean, np.nan)
    return 0.5*(edges[1:]+edges[:-1]), mean, error


def pair_from_samples(r, n_up, edges):
    """Opposite-spin pair PDF per unit area, integral over d²r = 1."""
    n_down = r.shape[-2]-n_up
    dr = r[..., :n_up, None, :] - r[..., None, n_up:, :]
    distances = np.linalg.norm(dr, axis=-1)
    hist = np.histogram(distances, bins=edges)[0]
    areas = np.pi*np.diff(edges**2)
    normalizer = r.shape[0]*r.shape[1]*n_up*n_down
    return 0.5*(edges[:-1]+edges[1:]), hist/(normalizer*areas)


def measure(H, V, vs, n_up, n_down, samples_per_chain=1000,
            discard=200, density_edges=None, pair_edges=None):
    """Fresh, longer production run; stats and observables share samples."""
    vs.n_samples = vs.sampler.n_chains*samples_per_chain
    vs.n_discard_per_chain = discard
    vs.sample()
    energy = vs.expect(H)
    potential_stats = vs.expect(V)
    eloc = local_values(vs, H)
    vloc = local_values(vs, V)
    samples = np.asarray(vs.samples)
    r = samples.reshape(samples.shape[:-1] + (n_up+n_down, 2))
    if r.ndim != 4:
        raise ValueError(f"Expected (chain, step, particle, dimension); got {r.shape}")
    eloc = eloc.reshape(r.shape[:2])
    vloc = vloc.reshape(r.shape[:2])
    if density_edges is None:
        density_edges = np.linspace(0, 5, 101)
    if pair_edges is None:
        pair_edges = np.linspace(0, 4, 81)
    C = autocorrelation(vloc)
    return dict(energy=energy, potential=potential_stats,
                local_energies=eloc, local_potential=vloc,
                running_energy=running_energy(eloc),
                acceptance=vs.sampler_state.acceptance,
                density=density_from_samples(r, np.asarray(density_edges)),
                pair=pair_from_samples(r, n_up, np.asarray(pair_edges)),
                potential_acf=C, tau_potential=autocorrelation_time(C),
                samples=r, a=np.asarray(vs.parameters["a"]))


def psi_ratio(model, variables, x_new, x_old):
    """Signed real Psi(new)/Psi(old), useful for momentum estimators later."""
    s_new, log_new = model.apply(variables, x_new, method=model.signed_logpsi)
    s_old, log_old = model.apply(variables, x_old, method=model.signed_logpsi)
    return (s_new*s_old)*jnp.exp(log_new-log_old)

