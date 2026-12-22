"""Reproducible numerical companion to Jost Functions and Kramers Rates.

Run: python jost.py [--json results.json]
Requires Python 3.10+, numpy, scipy, mpmath. No computations run on import.
Units: hbar = 1, 2m = 1. Stochastic drift mobility is separately set to 1.

Checks: delta/square-well bound states, double-delta poles and complete
energy FWHMs, strong-barrier scaling, and quartic-potential MFPT quadrature.
The latter is checked against a backward boundary-value solve at moderate
noise. No numerical proof of WKB, FW/Varadhan, or a Jost--FP equivalence
is claimed. Scattering and initial MFPT reference data are sourced from this program.
Escape-spectrum and additional asymptotic data are in escape_spectrum.py.
"""

import argparse
import json
import platform
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.integrate import quad, solve_bvp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


def require(condition, message):
    """Validation remains active even when Python is run with -O."""
    if not condition:
        raise RuntimeError(message)


def positive(**values):
    if any(not np.isfinite(v) or v <= 0 for v in values.values()):
        raise ValueError(f"Parameters must be finite and positive: {values}")


def interior_grid(L, dx):
    """Unknowns are strictly inside [-L,L]; endpoint values are zero."""
    positive(L=L, dx=dx)
    intervals = round(2 * L / dx)
    if intervals < 4 or not np.isclose(intervals * dx, 2 * L, rtol=1e-12):
        raise ValueError("2L/dx must be an integer of at least four")
    return np.linspace(-L, L, intervals + 1)[1:-1]


def delta_well_jost_root(g):
    positive(g=g)
    # Dimensionless kappa/g avoids a hard-coded bracket that fails at small g.
    return g * brentq(lambda u: 1 - 1 / (2 * u), 0.1, 1.0)


def delta_well_findiff(g, L=60.0, dx=0.02):
    positive(g=g)
    x = interior_grid(L, dx)
    i = np.argmin(abs(x))
    require(abs(x[i]) < 1e-10 * dx, "Delta well requires a node at zero")
    diag = np.full(x.size, 2 / dx**2)
    diag[i] -= g / dx
    return float(eigh_tridiagonal(diag, np.full(x.size - 1, -1 / dx**2),
                                 eigvals_only=True, select='i',
                                 select_range=(0, 0))[0])


def well_bound_states(V0, a):
    """All negative-energy roots, bracketed by parity on half-pi branches.

    Sine/cosine matching equations remove tangent/cotangent poles. A root
    at E=0 is a threshold state, not a normalizable bound state, and is
    excluded to floating-point precision.
    """
    positive(V0=V0, a=a)
    z = a * np.sqrt(V0)
    states = []
    for n in range(int(np.floor(2 * z / np.pi)) + 1):
        lo, hi = n * np.pi / 2, min((n + 1) * np.pi / 2, z)
        if hi - lo <= 32 * np.finfo(float).eps * max(1, z):
            continue
        parity = 'even' if n % 2 == 0 else 'odd'

        def f(theta):
            kap = np.sqrt(max(0.0, z * z - theta * theta))
            if parity == 'even':
                return kap * np.cos(theta) - theta * np.sin(theta)
            return kap * np.sin(theta) + theta * np.cos(theta)

        theta = brentq(f, lo, hi, xtol=5e-15, rtol=1e-14)
        E = (theta / a)**2 - V0
        require(abs(f(theta)) < 1e-9 * max(1, z), "Bad square-well root")
        require(E < 0, "Unresolved threshold: increase precision")
        states.append({'parity': parity, 'E': float(E)})
    return states


def well_findiff(V0, a, L=120.0, dx=0.00125, nlevels=None,
                 cell_average=True):
    """Cell-average potential preserves the well area at either interface.

    By default return every negative eigenvalue (no six-level truncation).
    nlevels is only for convergence diagnostics that also need positive
    box levels. cell_average=False reproduces the old interface treatment,
    while retaining the corrected Dirichlet boundary placement.
    """
    positive(V0=V0, a=a)
    if L <= a + dx:
        raise ValueError("Box must extend beyond the well")
    x = interior_grid(L, dx)
    if cell_average:
        overlap = np.clip(np.minimum(x + dx / 2, a)
                          - np.maximum(x - dx / 2, -a), 0, dx)
        V = -V0 * overlap / dx
    else:
        V = np.where(abs(x) < a, -V0, 0.0)
    kwargs = ({'select': 'v', 'select_range': (-V0, 0.0)} if nlevels is None
              else {'select': 'i', 'select_range': (0, nlevels - 1)})
    return eigh_tridiagonal(2 / dx**2 + V, np.full(x.size - 1, -1 / dx**2),
                            eigvals_only=True, **kwargs)


def scattering_matrix(k, g, a):
    """M @ (r,A,B,t) = (exp(-ika), ik exp(-ika), 0, 0)."""
    k = complex(k)
    ep, em = np.exp(1j * k * a), np.exp(-1j * k * a)
    M = np.array([[-ep, em, ep, 0],
                  [1j*k*ep, (1j*k-g)*em, -(1j*k+g)*ep, 0],
                  [0, ep, em, -ep],
                  [0, -1j*k*ep, 1j*k*em, (1j*k-g)*ep]], dtype=complex)
    return M, np.array([em, 1j*k*em, 0, 0])


def transmission(k, g, a):
    M, rhs = scattering_matrix(k, g, a)
    return np.linalg.solve(M, rhs)[3]


def scalar_transmission(k, g, a):
    """Closed form, for k != 0; its numerator and denominator vanish at 0."""
    if k == 0:
        return 0j
    return (2j*k)**2 / ((2j*k-g)**2 - g*g*np.exp(4j*k*a))


def resonance_pole(n, g, a=1.0, dps=50):
    """Parity root without trigonometric poles; preserve mpmath precision.

    n=1,2,... labels even/odd cavity branches. Seed is suitable for the
    repulsive barriers used here; failure is explicit, never suppressed.
    """
    positive(g=g, a=a)
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    with mp.workdps(dps):
        gg, aa = mp.mpf(str(g)), mp.mpf(str(a))
        k0 = n * mp.pi / (2 * aa)
        seed = k0 / (1 + 1/(gg*aa)) - 1j*k0**2/(gg**2*aa)

        def f(k):
            if n % 2:
                return k*mp.sin(k*aa) + (1j*k-gg)*mp.cos(k*aa)
            return (1j*k-gg)*mp.sin(k*aa) - k*mp.cos(k*aa)

        root = mp.findroot(f, seed, solver='muller', tol=mp.mpf('1e-40'),
                           maxsteps=100)
        require(mp.re(root) > 0 and mp.im(root) < 0, "Pole outside resonance quadrant")
        require((n-1)*mp.pi/(2*aa) < mp.re(root) < n*mp.pi/(2*aa),
                "Root finder left the requested cavity branch")
        require(abs(f(root)) / (1 + gg + abs(root)) < mp.mpf('1e-35'),
                "Parity residual too large")
        # Independent algebraic form. k=0 is a spurious numerator zero.
        residual = abs((2j*root-gg)**2 - gg**2*mp.exp(4j*root*aa))
        residual /= 1 + abs(2j*root-gg)**2 + abs(gg**2*mp.exp(4j*root*aa))
        require(residual < mp.mpf('1e-35'), "Scalar denominator residual too large")
        return +root


def resonance_width(n, pole, g, a):
    """Complete nearest half-maximum crossings, measured exactly in E=k^2.

    Unit-transmission peak satisfies 2k cos(2ka)+g sin(2ka)=0.
    Search each side adaptively, and fail if no half crossing exists within
    half a cavity-mode spacing. Never substitute a scan endpoint.
    """
    spacing = np.pi / (2*a)
    peak = brentq(lambda k: 2*k*np.cos(2*k*a)+g*np.sin(2*k*a),
                  (n-.5)*spacing, n*spacing, xtol=1e-13)
    T = lambda k: float(abs(transmission(k, g, a))**2)
    require(abs(T(peak)-1) < 1e-10, "Incorrect transmission maximum")
    half = T(peak) / 2

    def crossing(direction):
        distance = max(abs(float(mp.im(pole))) / 4, 1e-10)
        previous = peak
        while True:
            distance = min(distance, spacing / 2)
            candidate = peak + direction * distance
            if candidate <= 0:
                candidate = np.finfo(float).eps
            if T(candidate) < half:
                return brentq(lambda k: T(k)-half,
                              min(previous, candidate), max(previous, candidate),
                              xtol=1e-13)
            if distance >= spacing / 2:
                raise RuntimeError("No local half-maximum crossing; overlapping peaks")
            previous = candidate
            distance *= 1.25

    left, right = crossing(-1), crossing(1)
    require(left < peak < right, "Invalid FWHM interval")
    return {'k_peak': peak, 'k_left': left, 'k_right': right,
            'energy_fwhm': right**2-left**2}


def quartic_potential(x):
    return (x*x-1)**2 / 4


def mfpt_quadrature(D, b, r=-2.0, x0=-1.0):
    """Quartic MFPT, reflecting r and absorbing b, scaled by exp(-1/(4D)).

    This deliberately bounded benchmark uses x0=-1 and b=0 or 1. Removing
    the barrier exponential from the outer integral improves conditioning.
    """
    positive(D=D)
    if not (r < x0 == -1.0 and b in (0.0, 1.0)):
        raise ValueError("Benchmark requires r < x0=-1 and b=0 or 1")

    def outer(y):
        inner = quad(lambda z: np.exp(-quartic_potential(z)/D), r, y,
                     epsabs=1e-12, epsrel=2e-11)[0]
        return np.exp((quartic_potential(y)-.25)/D) * inner / D

    scaled, error = quad(outer, x0, b, epsabs=1e-11, epsrel=2e-10)
    require(error < 1e-7 * scaled, "MFPT outer quadrature error too large")
    return float(scaled * np.exp(.25/D)), float(scaled)


def mfpt_bvp(D, b, tol=1e-9):
    """Independent collocation solve of D T''-V'T'=-1 for moderate noise.

    Solve the scaled equation; this check is restricted to D=0.1,0.05,
    since a small local residual alone does not certify an exponentially
    ill-conditioned weak-noise boundary-value problem.
    """
    if D not in (.1, .05) or b not in (0.0, 1.0):
        raise ValueError("BVP benchmark supports D=0.1,0.05 and b=0,1")
    x = np.linspace(-2, b, 501)
    forcing = np.exp(-.25/D)

    def ode(x, y):
        return np.vstack((y[1], ((x**3-x)*y[1]-forcing)/D))

    sol = solve_bvp(ode, lambda yl, yr: np.array([yl[1], yr[0]]), x,
                    np.zeros((2, x.size)), tol=tol, max_nodes=30000)
    require(sol.success, f"MFPT collocation failed: {sol.message}")
    return float(sol.sol(-1)[0] * np.exp(.25/D))


def run_validation():
    data = {'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                         'scipy': scipy.__version__, 'mpmath': mp.__version__}}
    data['delta'] = []
    for g in [.5, 1., 2., 4.]:
        kap = delta_well_jost_root(g)
        fd = delta_well_findiff(g)
        require(abs(kap-g/2) < 1e-11, "Incorrect delta root")
        require(abs(fd+kap**2) < .002, "Delta energy discrepancy")
        data['delta'].append({'g': g, 'kappa': kap, 'E': -kap**2, 'E_fd': fd})
    data['delta_convergence'] = [{'dx': dx, 'E_fd': delta_well_findiff(4, dx=dx)}
                                 for dx in [.04, .02, .01]]
    errs = [abs(row['E_fd']+4) for row in data['delta_convergence']]
    require(all(3.9 < errs[i]/errs[i+1] < 4.1 for i in range(2)),
            "Delta grid convergence is not second order")

    data['square_well'] = []
    for V0, a in [(10., 1.), (20., 1.5), (5., 2.)]:
        states = well_bound_states(V0, a)
        fd = well_findiff(V0, a)
        require(len(states) == len(fd), "Square-well bound-state count mismatch")
        err = max(abs(row['E']-E) for row, E in zip(states, fd))
        require(err < 1e-4, "Square-well eigenvalues have not converged")
        data['square_well'].append({'V0': V0, 'a': a, 'L': 120., 'dx': .00125,
                                   'states': states, 'E_fd': fd.tolist()})
    data['shallow_convergence'] = []
    for L, dx, average in [(30., .01, False), (120., .01, False),
                            (30., .01, True), (120., .01, True),
                            (120., .005, True), (120., .0025, True),
                            (120., .00125, True)]:
        levels = well_findiff(10, 1, L, dx, nlevels=3, cell_average=average)
        data['shallow_convergence'].append({'L': L, 'dx': dx,
                                          'cell_average': average, 'E3': float(levels[2])})

    data['resonances'] = []
    for n in range(1, 5):
        pole = resonance_pole(n, 8, 1)
        with mp.workdps(50):
            E = pole**2
            Eres, gamma = float(mp.re(E)), float(-2*mp.im(E))
            pole_string = mp.nstr(pole, 40)
        M, _ = scattering_matrix(complex(pole), 8, 1)
        sv = np.linalg.svd(M, compute_uv=False)
        require(sv[-1]/sv[0] < 1e-13, "Matching matrix not singular at pole")
        row = {'n': n, 'pole_high_precision': pole_string,
               'kr': float(mp.re(pole)), 'gamma_k': float(-mp.im(pole)),
               'Eres': Eres, 'Gamma': gamma, 'Q': Eres/gamma}
        row.update(resonance_width(n, pole, 8, 1))
        data['resonances'].append(row)
    require(data['resonances'][-1]['k_right'] > 6, "Fourth width regression")
    flux_error, formula_error = 0., 0.
    for k in np.linspace(.1, 7, 500):
        M, rhs = scattering_matrix(k, 8, 1)
        r, _, _, t = np.linalg.solve(M, rhs)
        flux_error = max(flux_error, abs(abs(r)**2+abs(t)**2-1))
        formula_error = max(formula_error, abs(t-scalar_transmission(k, 8, 1)))
    require(flux_error < 1e-12 and formula_error < 1e-12, "Scattering consistency failed")
    data['scattering_checks'] = {'max_flux_error': flux_error,
                                 'max_transmission_formula_error': formula_error}
    data['barrier_scaling'] = []
    previous = None
    for g in [8., 16., 32., 64., 128.]:
        pole = resonance_pole(1, g)
        with mp.workdps(50):
            width = float(-2*mp.im(pole**2))
        require(previous is None or width < previous, "Wrong scaling branch")
        data['barrier_scaling'].append({'g': g, 'Gamma': width,
                                        'g2_Gamma': g*g*width})
        previous = width

    data['mfpt'] = []
    for D in [.1, .05, .025, .0125]:
        for b in [0., 1.]:
            tau, scaled = mfpt_quadrature(D, b)
            prefactor = (np.pi if b == 0 else 2*np.pi)/np.sqrt(2)
            row = {'D': D, 'b': b, 'tau': tau, 'scaled_tau': scaled,
                   'kramers_tau': prefactor*np.exp(.25/D),
                   'ratio_to_kramers': scaled/prefactor}
            if D in (.1, .05):
                bvp = mfpt_bvp(D, b)
                relerr = abs(bvp/tau-1)
                require(relerr < 2e-6, "MFPT quadrature/collocation disagreement")
                row.update({'tau_bvp': bvp, 'bvp_relative_error': relerr})
            data['mfpt'].append(row)
    for b in [0., 1.]:
        errors = [abs(row['ratio_to_kramers']-1) for row in data['mfpt'] if row['b']==b]
        require(all(errors[i+1] < errors[i] for i in range(3)),
                "MFPT does not approach Kramers limit")
    return data


def print_report(data):
    print('JOST / KRAMERS NUMERICAL VALIDATION')
    print('Versions:', data['versions'])
    for section, rows in data.items():
        if section == 'versions':
            continue
        print('\n' + section.upper().replace('_', ' '))
        for row in rows if isinstance(rows, list) else [rows]:
            print(json.dumps(row, ensure_ascii=True, allow_nan=False))
    print('\nAll numerical checks passed.')
    print('Scope: tested examples only; no numerical WKB/FW/Varadhan or FP-spectrum claim.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, help='also save all results as JSON')
    args = parser.parse_args()
    data = run_validation()
    print_report(data)
    if args.json:
        args.json.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
