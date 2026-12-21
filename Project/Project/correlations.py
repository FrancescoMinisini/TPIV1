"""Momentum correlation estimator for 2D NetKet VMC.

Includes Gaussian importance sampling, signed wavefunction ratios,
Monte Carlo integration and the connected correlation estimator.
Use the signed psi_ratio function from your existing VMC code.

Example:
    estimator = MCCorrelationEstimator(
        vs.model, vs.variables, psi_ratio, n_up=2, n_down=2,
        n_displacements=8, width=1.0, batch_size=256,
    )
    p = np.linspace(-3., 3., 61)
    momenta = np.stack((p, np.zeros_like(p)), axis=-1)
    results = estimator.estimate(vs.samples, momenta, -momenta)
    # For this momentum grid, np.diag(results["C"]) is C(p,-p).
"""

import jax
import jax.numpy as jnp
import numpy as np


class MCCorrelationEstimator:
    """Momentum densities and opposite-spin connected correlations.

    Conventions: d=2, hbar=1, first n_up particles have spin up.
    Configurations must be equilibrium samples of |Psi|^2/Z.
    """

    def __init__(
        self, model, variables, psi_ratio, n_up, n_down,
        n_displacements=8, width=1.0, batch_size=256, seed=123,
    ):
        self.model = model
        self.variables = variables
        self.psi_ratio = psi_ratio

        self.n_up = n_up
        self.n_down = n_down
        self.N = n_up + n_down
        self.D = 2

        self.n_displacements = n_displacements
        self.width = width
        self.batch_size = batch_size
        self.key = jax.random.PRNGKey(seed)

        if min(n_up, n_down, n_displacements, batch_size) <= 0 or width <= 0:
            raise ValueError("Particle counts, draws, width, batch size must be positive")

    # ---------- Sampling ----------

    def gaussian_pdf(self, s):
        """q(s), normalized Gaussian displacement PDF in 2D; shape (B,)."""
        r2 = jnp.sum(s**2, axis=-1)

        return jnp.exp(-r2 / (2 * self.width**2)) / (2 * jnp.pi * self.width**2)

    def sample_displacements(self, x):
        """Draw two independent Gaussian points per configuration (the new positions)."""
        self.key, key_s, key_t = jax.random.split(self.key, 3)
        shape = (x.shape[0], self.D)
        s = self.width * jax.random.normal(key_s, shape, dtype=x.dtype)
        t = self.width * jax.random.normal(key_t, shape, dtype=x.dtype)
        return s, t

    # ---------- Wavefunction evaluations ----------

    def displace(self, x, i, s):
        """Construct X_i^s; x: (B,2*N), s: (B,2)."""
        r = x.reshape(-1, self.N, self.D)
        r = r.at[:, i, :].add(s)
        return r.reshape(x.shape)

    def wavefunction_ratios(self, x, s, t):
        """Return signed ratios for an up, a down and a joint displacement."""
        # A representative particle of each spin suffices by exchange symmetry.
        i, j = 0, self.n_up

        x_up = self.displace(x, i, s)
        x_down = self.displace(x, j, t)
        x_both = self.displace(x_up, j, t)

        R_up = self.psi_ratio(self.model, self.variables, x_up, x)
        R_down = self.psi_ratio(self.model, self.variables, x_down, x)
        R_both = self.psi_ratio(self.model, self.variables, x_both, x)

        return R_up, R_down, R_both

    def fourier_phase(self, s, p):
        """exp(-i*p.s), for all B displacements and P momenta."""
        # s: (B,2), p: (P,2), output: (B,P)
        return jnp.exp(-1j * (s @ p.T))

    # ---------- Estimators ----------

    def single_density_sum(self, R, phase, q):
        """Sum the single-particle contributions over MC draws.

        R,q: (B,), phase: (B,P); output: (P,).
        No normalization or N_sigma prefactor yet.
        """
        weight = R / q
        return jnp.einsum("b,bp->p", weight, phase)

    def joint_density_sum(self, R_both, phase_s, phase_t, q_s, q_t):
        """Sum the joint two-particle contributions over MC draws.

        R_both,q_s,q_t: (B,); phase_s: (B,P); phase_t: (B,Q).
        Output: (P,Q). Use the joint ratio, not R_up*R_down.
        """
        weight = R_both / (q_s * q_t)
        return jnp.einsum("b,bp,bq->pq", weight, phase_s, phase_t)

    def connected_correlation(self, G, n_up_p, n_down_p):
        """G: (P,Q), n_up_p: (P,), n_down_p: (Q,)."""
        return G - n_up_p[:, None] * n_down_p[None, :]

    # ---------- Monte Carlo integration ----------

    def batch_contributions(self, x, momenta, momenta_prime):
        """Sum the estimators for one batch of original configurations."""
        # Repeat each configuration K times, each with a fresh pair of
        # independent displacements. No additional MCMC steps are taken.
        x = jnp.repeat(x, self.n_displacements, axis=0)

        # Draw the NEW positions r', r'' ~ q around the trap centre; s = r' - r_i.
        # q on s itself has infinite variance: E[(Psi(X_i^s)/Psi(X))^2] = 1 for
        # every s, so the integral of 1/q(s) diverges. On r' it is the density
        # over q, which decays as long as q is wider than the cloud's tail.
        r_new, r_new2 = self.sample_displacements(x)
        q_s, q_t = self.gaussian_pdf(r_new), self.gaussian_pdf(r_new2)
        r = x.reshape(-1, self.N, self.D)
        s, t = r_new - r[:, 0], r_new2 - r[:, self.n_up]
        R_up, R_down, R_both = self.wavefunction_ratios(x, s, t)
        phase_s = self.fourier_phase(s, momenta)
        phase_t = self.fourier_phase(t, momenta_prime)

        return (
            self.single_density_sum(R_up, phase_s, q_s),
            self.single_density_sum(R_down, phase_t, q_t),
            self.joint_density_sum(R_both, phase_s, phase_t, q_s, q_t),
            x.shape[0],
        )

    def estimate(self, samples, momenta, momenta_prime=None):
        """Compute n_up(p), n_down(p'), G(p,p') and C(p,p').

        samples: (chain, step, 2*N), (chain, step, N, 2) or (M,2*N).
        momenta: (P,2), momenta_prime: (Q,2).

        Returns the same-sample connected estimate; the product of
        finite-sample density means can have covariance bias. No error
        bars are provided. Very large importance weights can lead to
        slow/noisy convergence even when all estimates are finite.
        """
        samples = jnp.asarray(samples)
        if samples.ndim == 4 and samples.shape[-2:] == (self.N, self.D):
            samples = samples.reshape(-1, self.N * self.D)
        elif samples.ndim in (2, 3) and samples.shape[-1] == self.N * self.D:
            samples = samples.reshape(-1, self.N * self.D)
        else:
            raise ValueError("Unexpected configuration shape")

        if not jnp.issubdtype(samples.dtype, jnp.floating):
            raise ValueError("Coordinates must have a real floating-point dtype")

        momenta = jnp.asarray(momenta, dtype=samples.dtype)
        if momenta_prime is None:
            momenta_prime = momenta
        momenta_prime = jnp.asarray(momenta_prime, dtype=samples.dtype)

        if any(p.ndim != 2 or p.shape[1] != self.D or len(p) == 0
               for p in (momenta, momenta_prime)):
            raise ValueError("Momentum arrays must have shape (P,2) or (Q,2)")

        M = samples.shape[0]
        if M == 0:
            raise ValueError("No configurations supplied")

        P, Q = len(momenta), len(momenta_prime)
        dtype = jnp.result_type(samples.dtype, 1j)
        sum_up = jnp.zeros(P, dtype=dtype)
        sum_down = jnp.zeros(Q, dtype=dtype)
        sum_joint = jnp.zeros((P,Q), dtype=dtype)
        count = 0

        for start in range(0, M, self.batch_size):
            x = samples[start:start + self.batch_size]
            up, down, joint, B = self.batch_contributions(x, momenta, momenta_prime)
            sum_up += up
            sum_down += down
            sum_joint += joint
            count += B

        # count = M*K, irrespective of the number of momentum points.
        factor = (2 * jnp.pi)**self.D
        n_up_p = self.n_up * sum_up / (factor * count)
        n_down_p = self.n_down * sum_down / (factor * count)
        G = self.n_up * self.n_down * sum_joint / (factor**2 * count)

        # The exact diagonal momentum occupations are real. Retain the
        # imaginary estimates as diagnostics of Monte Carlo fluctuations.
        n_up_p, n_down_p, G = map(np.asarray, (n_up_p, n_down_p, G))
        if not all(np.all(np.isfinite(v)) for v in (n_up_p, n_down_p, G)):
            raise FloatingPointError(
                "Nonfinite estimator: inspect wavefunction ratios, nodes and "
                "Gaussian proposal weights; use JAX 64-bit precision."
            )
        C = self.connected_correlation(G.real, n_up_p.real, n_down_p.real)

        return {
            "p": np.asarray(momenta),
            "p_prime": np.asarray(momenta_prime),
            "n_up": n_up_p.real,
            "n_down": n_down_p.real,
            "G": G.real,
            "C": np.asarray(C),
            "imaginary_residual": {
                "n_up": n_up_p.imag,
                "n_down": n_down_p.imag,
                "G": G.imag,
            },
            "n_configurations": M,
            "n_draws": count,
        }
