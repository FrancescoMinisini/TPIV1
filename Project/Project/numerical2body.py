
import numpy as np
from scipy.sparse import diags
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, y0, y1
from functools import lru_cache


def V_int(r, D, R0):
    return D * (
        -np.exp(-r**2 / (2 * R0**2))
        + r * np.exp(-r**2 / (8 * R0**2))
    )


def build_kinetic(R0, points_per_R0=100, r_max=12.0):

    # Resolve the interaction potential with a fixed
    # number of grid points per potential width.
    n = int(np.ceil(r_max * points_per_R0 / R0))
    h = r_max / n

    # Midpoint radial grid
    r = (np.arange(n) + 0.5) * h

    # Main diagonal of the symmetric kinetic operator
    main = np.full(n, 2.0 / h**2)

    # Dirichlet boundary condition at r_max
    main[-1] = 3.0 / h**2 + 1.0 / (2 * r[-1] * h)

    # Off-diagonal of the transformed kinetic operator
    off = -(r[:-1] + h / 2) / (
        h**2 * np.sqrt(r[:-1] * r[1:])
    )

    return r, h, main, off


def lowest_state(D, R0, grid, trapped=True):

    r, h, main, off = grid

    V = V_int(r, D, R0)

    if trapped:
        V = V + r**2 / 4

    # Diagonalize the symmetric tridiagonal Hamiltonian
    E, g = eigh_tridiagonal(
        main + V,
        off,
        select="i",
        select_range=(0, 0)
    )

    # Recover the physical radial wavefunction
    f = g[:, 0] / np.sqrt(r)

    # Normalize using the 2D measure
    f /= np.sqrt(2 * np.pi * h * np.sum(r * f**2))

    if f[0] < 0:
        f = -f

    return float(E[0]), f


def find_depth(EB, R0, points_per_R0=100):

    if EB <= 0 or R0 <= 0:
        raise ValueError("Require EB > 0 and R0 > 0.")

    grid = build_kinetic(R0,points_per_R0=points_per_R0 )

    def residual(D):
        Erel, _ = lowest_state( D, R0, grid, trapped=True)
        return Erel - 1 + EB

    if residual(0) <= 0:
        raise ValueError("EB too small for this radial grid. Refine it.")
    hi = 1 / R0**2
    for _ in range(10):
        if residual(hi) < 0:
            return brentq(residual, 0, hi, xtol=1e-7)
        hi *= 2

    raise RuntimeError("Could not bracket energy root.")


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


def calibrate_potential( EB, target_r2D=-0.001, points_per_R0=100, r0_bounds=(0.00625, 0.15)
):

    if EB < 0 or target_r2D >= 0:
        raise ValueError("Require EB >= 0 and target_r2D < 0." )

    if EB == 0:
        return dict( EB=0., D=0., V0=0., R0=0.1, r2D=np.nan, log_a2D=np.nan, Erel=1., Etotal=2.)

    @lru_cache(maxsize=None)
    def evaluate(R0):
        D = find_depth(EB, R0, points_per_R0)
        loga, r2D = scattering_parameters(D, R0)
        return D, loga, r2D
    def residual(R0):
        return evaluate(R0)[2] - target_r2D
    lo, hi = r0_bounds
    if residual(lo) * residual(hi) > 0:
        raise ValueError( "Width bracket does not straddle target r2D.")

    R0 = brentq( residual, lo, hi, xtol=1e-9 )

    D, loga, r2D = evaluate(R0)

    grid = build_kinetic( R0, points_per_R0=points_per_R0 )

    Erel, _ = lowest_state( D, R0, grid, trapped=True )

    return dict( EB=float(EB), D=D, V0=-D, R0=R0, r2D=r2D, log_a2D=loga, Erel=Erel, Etotal=1 + Erel )
