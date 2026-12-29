"""Ansaetze beyond the classical AGP: backflow and neural networks (ansatz names: NQS in core.py).

All of them keep the general Jastrow of AGPGeneralJastrow and are smooth in the coordinates.
  agp_backflow          AGP, orbitals at collective coordinates x_i = r_i + sum_j eta(r_ij) (r_i - r_j)
  agp_neural_backflow   AGP, orbitals phi_a(r_i) + (W h_i)_a, with h_i a network that sees all the particles
  agp_ferminet          as above, sum of N_DET determinants, and short-range pairs that depend on h_i, h_j
  ferminet              sum of N_DET products det(up) det(down) of orbitals M phi(r_i) + W h_i: no pairing matrix
The first two are equal to agp_jastrow_pair when their new coefficients are 0, which is where they start.
"""
from core import *

N_DET = 4


class BackflowAGP(AGPGeneralJastrow):
    def setup(self):
        super().setup()
        self.eta = self.param("ETA", lambda key: jnp.zeros((6, 2), dtype=jnp.float64))      # same, opposite spin
        self.log_widths_eta = self.param("log_widths_eta", lambda key: jnp.log(jnp.geomspace(0.2, 2.5, 6)))

    def orbitals(self, up, down):
        def shift(a, b, eta):
            d = a[..., :, None, :] - b[..., None, :, :]
            return jnp.sum((gaussians(jnp.sum(d**2, axis=-1), self.log_widths_eta) @ eta)[..., None] * d, axis=-2)
        same, opposite = self.eta[:, 0], self.eta[:, 1]
        return super().orbitals(up + shift(up, up, same) + shift(up, down, opposite),
                                down + shift(down, down, same) + shift(down, up, opposite))


class Network(nn.Module):
    """h_i, shape (..., particles, width): a function of r_i and, symmetrically, of all the other particles."""
    width: int = 10
    layers: int = 2

    @nn.compact
    def __call__(self, up, down):
        weights = {}

        def dense(name, x):
            if name not in weights:    # the second spin uses the weights of the first
                weights[name] = self.param(name, nn.initializers.lecun_normal(), (x.shape[-1] + 1, self.width), jnp.float64)
            W = weights[name]
            return jnp.tanh(x @ W[:-1] + W[-1])

        def pairs(a, b):
            d = a[..., :, None, :] - b[..., None, :, :]
            r2 = jnp.sum(d**2, axis=-1)
            return jnp.concatenate((d * jnp.exp(-r2/8)[..., None], gaussians(r2, np.log([0.1, 0.3, 0.7, 1.5]))), axis=-1)

        def message(name, h, e):       # mean over the particles j of the second argument of pairs
            h = jnp.broadcast_to(h[..., None, :, :], e.shape[:-1] + h.shape[-1:])
            return jnp.mean(dense(name, jnp.concatenate((h, e), axis=-1)), axis=-2)

        spins = (up, down)
        e = {(s, t): pairs(spins[s], spins[t]) for s in (0, 1) for t in (0, 1)}
        h = [dense("in", s / 2) for s in spins]
        for l in range(self.layers):
            h = [h[s] + dense(f"update{l}", jnp.concatenate((h[s], message(f"same{l}", h[s], e[s, s]),
                                                             message(f"opposite{l}", h[1-s], e[s, 1-s])), axis=-1))
                 for s in (0, 1)]
        return h


def sum_of_determinants(signs, logs):
    """sign and log |sum_k sign_k exp(log_k)|, over the last axis."""
    top = jax.lax.stop_gradient(jnp.max(logs, axis=-1, keepdims=True))
    total = jnp.sum(signs * jnp.exp(logs - top), axis=-1)
    return jnp.sign(total), jnp.log(jnp.abs(total)) + top[..., 0]


class NeuralBackflowAGP(AGPGeneralJastrow):
    def setup(self):
        super().setup()
        self.network = Network()
        self.w = self.param("W", nn.initializers.zeros, (self.network.width, len(self.labels)), jnp.float64)

    def features(self, up, down):
        return self.network(up, down)

    def orbitals(self, up, down):
        phi = super().orbitals(up, down)
        return [p + h @ self.w for p, h in zip(phi, self.features(up, down))]


class FermiNetAGP(NeuralBackflowAGP):
    """A^k_ij = AGP with neural orbitals + sum_l g_l(r_ij) sum_m P^k_lm h_im h_jm;  g_0 = 1."""

    def setup(self):
        super().setup()
        self.p = self.param("P", nn.initializers.normal(1e-3), (N_DET, 9, self.network.width), jnp.float64)

    def signed_logpsi(self, x):
        r = x.reshape(x.shape[:-1] + (self.n_up + self.n_down, 2))
        up, down = r[..., :self.n_up, :], r[..., self.n_up:, :]
        h_up, h_down = self.features(up, down)
        r2 = jnp.sum((up[..., :, None, :] - down[..., None, :, :])**2, axis=-1)
        g = jnp.concatenate((jnp.ones(r2.shape + (1,)), gaussians(r2, self.log_widths_short)), axis=-1)
        pair = jnp.einsum("...ijl,klm,...im,...jm->...kij", g, self.p, h_up, h_down, optimize="optimal")
        A = self.pairing_matrix(up, down)[..., None, :, :]
        A = jnp.broadcast_to(A, A.shape[:-3] + (N_DET,) + A.shape[-2:])
        sign, log = sum_of_determinants(*jnp.linalg.slogdet(A.at[..., :self.n_up, :self.n_down].add(pair)))
        return sign, log - 0.5 * jnp.sum(r**2, axis=(-2, -1)) + self.jastrow(r)


class FermiNet(AGPGeneralJastrow):
    """The parameters G, D of the pairing matrix are kept, unused, so that a saved Jastrow can be loaded."""

    def setup(self):
        super().setup()
        self.network = Network()
        K, n = len(self.labels), max(self.n_up, self.n_down)
        occupied = lambda key: jnp.eye(K, n, dtype=jnp.float64) + 1e-2*jax.random.normal(key, (2, N_DET, K, n), jnp.float64)
        self.m = self.param("M", occupied)                            # spin, determinant, oscillator state, orbital
        self.w = self.param("W", nn.initializers.normal(1e-2), (2, N_DET, self.network.width, n), jnp.float64)

    def signed_logpsi(self, x):
        r = x.reshape(x.shape[:-1] + (self.n_up + self.n_down, 2))
        spins = r[..., :self.n_up, :], r[..., self.n_up:, :]
        sign, log = 1., 0.
        for s, (q, h) in enumerate(zip(spins, self.network(*spins))):
            n = q.shape[-2]
            orbitals = (orbital_matrix(q, self.labels)[..., None, :, :] @ self.m[s, ..., :n]
                        + h[..., None, :, :] @ self.w[s, ..., :n])
            sign_s, log_s = jnp.linalg.slogdet(orbitals)
            sign, log = sign * sign_s, log + log_s
        sign, log = sum_of_determinants(sign, log)
        return sign, log - 0.5 * jnp.sum(r**2, axis=(-2, -1)) + self.jastrow(r)


MODELS = {"agp_backflow": BackflowAGP, "agp_neural_backflow": NeuralBackflowAGP,
          "agp_ferminet": FermiNetAGP, "ferminet": FermiNet}
