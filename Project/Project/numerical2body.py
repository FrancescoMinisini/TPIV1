
import numpy as np
from scipy.sparse import diags
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, y0, y1
from functools import lru_cache



R0 = 0.1
L = 1.0

def V_int(r, V0):
    V1 = V0 * np.exp(-r**2 / (2 * R0**2))
    V2 = -V0 * (r / L) * np.exp(-r**2 / (8 * R0**2))

    return V1 + V2


# h = 0.001: R0 = 0.1 needs a fine grid, with h = 0.01 the V0 found for a given E_B is ~0.1% too small,
# which shifts the continuum (VMC) energies by up to 1e-2 at E_B = 2.5
def build_kinetic(r_max=12.0, h=0.001):
    n = int(round(r_max / h))
    h = r_max / n
    r = (np.arange(n) + 0.5) * h

    # Second derivative matrix
    main = -2 * np.ones(n)
    main[0] = -1    # f'(0) = 0
    main[-1] = -3   # f(r_max) = 0

    D2 = diags(
        [np.ones(n-1), main, np.ones(n-1)],
        [-1, 0, 1],     
        format="csr"
    ) / h**2

    # First derivative matrix
    main = np.zeros(n)
    main[0] = -0.5
    main[-1] = -0.5

    D1 = diags(
        [-0.5*np.ones(n-1), main, 0.5*np.ones(n-1)],
        [-1, 0, 1],
        format="csr"
    ) / h


# I am not sure about this
    # Radial kinetic operator
    K = -D2 - diags(1/r) @ D1
    # This is not symmetric under ordinary matrix transposition and we need it to be symmetric to use the eigsh eigensolver, we could do with another solver but this is stable and perfect, the eigval and vec are unchanged
    
    
    # Symmetrize using g(r) = sqrt(r) f(r) 
    S = diags(np.sqrt(r))
    S_inv = diags(1 / np.sqrt(r))

    K = (S @ K @ S_inv).tocsr()

    return r, h, K


def lowest_state(V0, r, h, K, trapped=False):

    V = V_int(r, V0)

    if trapped:
        V = V + r**2 / 4

    # Hamiltonian = kinetic + potential
    H = K + diags(V)

    # Lowest eigenvalue and eigenvector: H is symmetric tridiagonal, so this is exact and fast (eigsh is very slow on a fine grid)
    E, g = eigh_tridiagonal(H.diagonal(), H.diagonal(1), select="i", select_range=(0, 0))

    # Recover physical radial wavefunction
    #by recovering first eigenvector
    f = g[:, 0] / np.sqrt(r)

    # Normalize in 2D
    f /= np.sqrt(2*np.pi*h*np.sum(r*f**2))

    if f[0] < 0:
        f = -f

    return E[0], f

def find_V0(EB):
    def residual(V0):
        E, _ = lowest_state(V0, r, h, K)
        return E + EB

    # Define F(V0) = E_min(V0) + EB, where E_min(V0) is the lowest eigenvalue of the free-space Hamiltonian. Since the binding energy is EB = -E_min(V0), we find the value of V0 for which F(V0) = 0 using root finding.
    return brentq(residual, 20, 120)

def find_depth(EB, R0, points_per_R0=100):
    """For fixed R0 solve E_rel(trapped) = 1 - EB on the first branch."""
    if EB <= 0 or R0 <= 0:
        raise ValueError("Require EB > 0 and R0 > 0.")
    grid = build_kinetic(R0, points_per_R0=points_per_R0)
    def residual(D):
        return lowest_state(D, R0, grid) - 1 + EB
    # At zero interaction the exact residual is EB; correct only if the
    # discretization error were to exceed a very small requested EB.
    if residual(0) <= 0:
        raise ValueError("EB too small for this radial grid. Refine it.")
    hi = 1 / R0**2
    for _ in range(10):
        if residual(hi) < 0:
            return brentq(residual, 0, hi, xtol=1e-7)
        hi *= 2
    raise RuntimeError("Could not bracket the two-body energy root.")


def cot_delta(k, D, R0):
    """Free-space s-wave scattering; solve in x=r/R0 and match Bessels."""
    q = k * R0
    x0, xm = 1e-6, 20.
    def rhs(x, z):
        f, fp = z
        v = D * R0**2 * (-np.exp(-x*x/2) + R0*x*np.exp(-x*x/8))
        return fp, (v-q*q)*f-fp/x
    c = (-D*R0**2-q*q)/4
    sol = solve_ivp(rhs, (x0, xm), (1+c*x0*x0, 2*c*x0),
                    method="DOP853", rtol=2e-11, atol=2e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    f, fp = sol.y[:, -1]
    z = q*xm
    # f proportional to J0(kr) cos(delta) - Y0(kr) sin(delta).
    return (-q*y1(z)*f-y0(z)*fp)/(-q*j1(z)*f-j0(z)*fp)


def scattering_parameters(D, R0, kmax=0.4):
    """Fit Eq. (4), including k^4 as a nuisance term for extrapolation."""
    k = np.linspace(kmax/5, kmax, 5)
    y = np.pi*np.array([cot_delta(ki, D, R0) for ki in k])-2*np.log(k)
    c0, r2D, c4 = np.polynomial.polynomial.polyfit(k**2, y, 2)
    # Work in log(a2D) to avoid overflow close to the noninteracting limit.
    log_a2D = np.log(2) + c0/2 - np.euler_gamma
    return float(log_a2D), float(r2D)


def calibrate_potential(EB, target_r2D=-0.001, points_per_R0=100,
                        r0_bounds=(0.00625, 0.1)):
    """Return a dict of D (= -V0 in paper), R0, EB, r2D, log_a2D.
    EB=0 means noninteracting; scattering parameters are then undefined.
    A negative target r2D is assumed. The default width bracket is tested
    for EB in [0.1, 2]. For other EB, inspect/adjust r0_bounds.
    """
    if EB < 0 or target_r2D >= 0:
        raise ValueError("Require EB >= 0 and target_r2D < 0.")
    if EB == 0:
        return dict(EB=0., D=0., R0=0.1, r2D=np.nan, log_a2D=np.nan,
                    Erel=1.)
    @lru_cache(maxsize=None)
    def evaluate(R0):
        D = find_depth(EB, R0, points_per_R0)
        loga, r2D = scattering_parameters(D, R0)
        return D, loga, r2D
    def residual(R0):
        return evaluate(R0)[2] - target_r2D
    lo, hi = r0_bounds
    if residual(lo) * residual(hi) > 0:
        raise ValueError("Width bracket does not straddle target r2D; adjust r0_bounds.")
    R0 = brentq(residual, lo, hi, xtol=1e-9)
    D, loga, r2D = evaluate(R0)
    return dict(EB=float(EB), D=D, R0=R0, r2D=r2D, log_a2D=loga,
                Erel=lowest_state(D, R0,
                    build_kinetic(R0, points_per_R0=points_per_R0)))

