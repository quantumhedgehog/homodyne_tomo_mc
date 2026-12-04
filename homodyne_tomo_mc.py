"""Quantum homodyne tomography and phase-stratified histogram bootstrap of homodyne quadratures.

Input: ./data/<stem>.npy, columns (phase in rad, quadrature).
Output: ./results/<stem>.log, <stem>_MC.npy, <stem>_exp.npy.
Run from the project directory: python -u homodyne_tomo_mc.py

POVM operators are evaluated using vectorized NumPy operations rather than
explicit Python loops over quadrature samples. Independent MC realizations
are parallelized across CPU cores using concurrent.futures.ProcessPoolExecutor.
Each worker performs POVM evaluation, ML reconstruction, and state analysis
independently, with numerical libraries restricted to a single thread
to avoid CPU oversubscription.
"""

import os
# Avoid numerical-library thread oversubscription on the cluster.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import logging
import sys
import time
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize_scalar
from scipy.special import comb
from scipy.stats import rv_histogram
from qutip import Qobj, wigner

# ========================= USER SETTINGS =========================
DATA_DIR = Path("./data")
RESULTS_DIR = Path("./results")
# None: process all NPY files in DATA_DIR. Or specify a list of filenames.
# DATA_FILES = ["23_06_06_run12_quadratures.npy"]
DATA_FILES = None
N_MC = 200
N_WORKERS = 24
SEED = 123
PHASE_BINS = 160           # number of phase bins: for example 160 for SPACS and 120 for TPACS and 3PACS
QUADRATURE_BINS = "auto"   # fixed number (int) or quadrature bins (for example 10) or "auto" using Sturges & Freedman-Diaconis rule
DIM = 12
ETA = 0.57
EPS = 1e-16                # Squared Frobenius distance between ML iterates.
MAX_ITER = int(1e8)        # Max number of maxlik iterations
W_MIN, W_MAX, W_POINTS = -6.0, 6.0, 601  # Wigner mesh
CUBIC_ANGLE_POINTS = 1440  # xi optimization over rotations, full 2*pi search, then refine every local minimum.
CUBIC_XTOL = 1e-12
Q_LOW, Q_HIGH = 0.15, 0.85  # percentiles of MC evaluation - confidence interval
PHYSICAL_TOL = 1e-10       # tolerance for checking physical soundness of density matrices
# ================================================================

W_GRID = np.linspace(W_MIN, W_MAX, W_POINTS)
NAMES = ("Mean photon number", "Purity", "Wigner minimum", "Negative volume",
         "Cubic nonlinear squeezing")
DIAG = np.arange(DIM)
I, J = np.triu_indices(DIM, 1)
SQRT2 = np.sqrt(2.0)


def make_loss_coefficients():
    loss = np.zeros((DIM, DIM, DIM))
    for k in range(DIM):
        n = np.arange(k, DIM)
        a = np.sqrt(comb(n, k)) * ETA**((n-k)/2)
        loss[k, k:, k:] = a[:, None] * a[None, :] * (1-ETA)**k
    return loss


LOSS = make_loss_coefficients()


def projectors(theta, x):
    # Exact vectorized evaluation of the same loss-corrected Hermite POVM
    # as maxlik_homodyne_loss_correction_lib_v4.py. No quadrature grid,
    # interpolation or phase wrapping is used.
    h = np.empty((len(x), DIM))
    h[:, 0] = np.exp(-x*x/2) * np.pi**(-0.25)
    if DIM > 1:
        h[:, 1] = SQRT2*x*h[:, 0]
    for n in range(2, DIM):
        h[:, n] = (np.sqrt(2/n)*x*h[:, n-1]
                   - np.sqrt((n-1)/n)*h[:, n-2])
    v = np.zeros((len(x), DIM, DIM))
    for k in range(DIM):
        v[:, k:, k:] += (h[:, :DIM-k, None]*h[:, None, :DIM-k]
                         * LOSS[k, k:, k:])
    return v*np.exp( 1j*theta[:, None, None]*(DIAG[:, None]-DIAG[None, :]) )


def pack(rho):
    # Orthonormal real coordinates of a Hermitian matrix:
    # Tr(A B) = pack(A) @ pack(B).
    return np.concatenate((rho[..., DIAG, DIAG].real,
                           SQRT2*rho[..., I, J].real,
                           SQRT2*rho[..., I, J].imag), axis=-1)


def unpack(v):
    rho = np.zeros((DIM, DIM), dtype=np.complex128)
    n = len(I)
    rho[DIAG, DIAG] = v[:DIM]
    rho[I, J] = (v[DIM:DIM+n]+1j*v[DIM+n:])/SQRT2
    rho[J, I] = rho[I, J].conj()
    return rho


def reconstruct(theta, x):
    # Same R rho R iteration as the original library, in real Hermitian coordinates for speed.
    # Jezek et al., Phys. Rev. A 68, 012305 (2003)
    # Lvovsky, J. Opt. B: Quantum Semiclass. Opt. 6 S556 (2004)
    A = np.ascontiguousarray(pack(projectors(theta, x)))
    AT = np.ascontiguousarray(A.T)
    rho = np.eye(DIM, dtype=np.complex128)/DIM
    v = pack(rho)
    for steps in range(1, MAX_ITER+1):
        prob = A @ v
        if np.any(prob <= 0) or not np.isfinite(prob).all():
            raise FloatingPointError("Invalid measurement probabilities during ML.")
        R = unpack(AT @ (1/prob))
        r = R @ rho @ R
        r /= np.trace(r)
        r = (r+r.conj().T)/2
        vnew = pack(r)
        dist = float(np.sum((vnew-v)**2))
        if not np.isfinite(dist):
            raise FloatingPointError("Nonfinite ML convergence criterion.")
        rho, v = r, vnew
        if dist <= EPS:
            break
    else:
        raise RuntimeError(f"ML did not converge in {MAX_ITER} updates (distance={dist:.6g}).")
    prob = A @ v
    if np.any(prob <= 0) or not np.isfinite(prob).all():
        raise FloatingPointError("Invalid final measurement probabilities.")
    R = unpack(AT @ (1/prob))
    # Glancy et al., NJP 14, 095017 (2012): upper bound on the
    # remaining log-likelihood improvement; not an extra stopping rule.
    gap = max(0.0, float(np.linalg.eigvalsh(R)[-1]-len(x)))
    min_eig = float(np.linalg.eigvalsh(rho)[0])
    trace_error = float(abs(np.trace(rho)-1))
    if (not np.isfinite(rho).all() or min_eig < -PHYSICAL_TOL
            or trace_error > PHYSICAL_TOL):
        raise FloatingPointError("Nonphysical reconstructed density matrix.")
    return rho, (steps, dist, gap, float(np.log(prob).sum()), min_eig, trace_error)


def cubic_nonlinear_squeezing(rho):
    # Cubic observable and Gaussian benchmark from Kala et al., npj Quantum Information (2026)
    # https://github.com/FadrnyJ/Genuine_quantumness/
    # General Gaussian optimization:
    # O = l*P + b*Q - Q**2/(sqrt(2)*l**2) + constant,
    # Q = cos(theta)*x + sin(theta)*p, P = -sin(theta)*x + cos(theta)*p.
    # l > 0 and theta in [0, 2*pi) cover all symplectic transformations;
    # b includes arbitrary shear and Q displacement. P displacement is a
    # constant in O and cannot affect its variance.
    d = rho.shape[0]
    # Two extra levels suffice for the exact variance of a quadratic operator
    # on a state supported on the original d Fock levels. No state truncation
    # or explicit finite-dimensional Gaussian unitary is used.
    a = np.diag(np.sqrt(np.arange(1, d + 2, dtype=float)), 1)
    x = (a.T + a) / np.sqrt(2)
    p = 1j * (a.T - a) / np.sqrt(2)
    I = np.eye(d + 2)
    # Centering is permitted by Gaussian displacement and improves conditioning.
    x = x - np.trace(rho @ x[:d, :d]).real * I
    p = p - np.trace(rho @ p[:d, :d]).real * I
    ops = np.array([x, p, x @ x, (x @ p + p @ x) / 2, p @ p])
    means = np.einsum('ij,kji->k', rho, ops[:, :d, :d]).real
    centered = ops - means[:, None, None] * I
    # Real symmetric covariance of the five Hermitian operators.
    cols = centered[:, :, :d]
    cov = np.einsum('ij,aki,bkj->ab', rho.T, cols.conj(), cols,
                    optimize=True).real
    cov = (cov + cov.T) / 2

    def objective(theta):
        c, s = np.cos(theta), np.sin(theta)
        z = np.zeros_like(c)
        q = np.stack((c, s, z, z, z), axis=-1)
        pp = np.stack((-s, c, z, z, z), axis=-1)
        q2 = np.stack((z, z, c*c, 2*c*s, s*s), axis=-1)

        def inner(u, v):
            return np.einsum('...i,ij,...j->...', u, cov, v)

        # Minimize analytically over the unrestricted linear coefficient b.
        vq = inner(q, q)
        p_res = pp - (inner(pp, q) / vq)[..., None] * q
        q2_res = q2 - (inner(q2, q) / vq)[..., None] * q
        A = inner(p_res, p_res)
        B = inner(q2_res, q2_res)
        C = inner(p_res, q2_res)
        # Remaining variance: A*l**2 - sqrt(2)*C/l + B/(2*l**4).
        # Its unique positive stationary point solves
        # 2*A*y**2 + sqrt(2)*C*y - 2*B = 0, with y = l**3.
        root = np.sqrt(C*C + 8*A*B)
        # Stable form of the positive root, including both signs of C.
        y = np.where(C >= 0, 2*np.sqrt(2)*B/(root + C),
                     (root - C)/(2*np.sqrt(2)*A))
        l = np.cbrt(y)
        v = l[..., None]*p_res - q2_res/(np.sqrt(2)*l[..., None]**2)
        return inner(v, v) / (3/4)

    # Search the full periodic angle domain and refine every detected minimum.
    # This is numerical angle optimization, not a certified global bound.
    angles = np.linspace(0, 2*np.pi, CUBIC_ANGLE_POINTS, endpoint=False)
    values = objective(angles)
    step = angles[1]
    candidates = np.flatnonzero((values <= np.roll(values, 1)) &
                                (values <= np.roll(values, -1)) &
                                ((values < np.roll(values, 1)) |
                                 (values < np.roll(values, -1))))
    best = float(values.min())
    for i in candidates:
        fit = minimize_scalar(objective, bounds=(angles[i]-step, angles[i]+step),
                              method='bounded', options={'xatol': CUBIC_XTOL})
        if fit.success:
            best = min(best, float(fit.fun))
    return best



def metrics(rho):
    W = wigner(Qobj(rho), W_GRID, W_GRID, g=np.sqrt(2), method="clenshaw")
    volume = trapezoid(trapezoid(np.maximum(-W, 0), W_GRID, axis=1), W_GRID)
    out = np.array([np.arange(DIM) @ rho.diagonal().real,
                    np.trace(rho @ rho).real, W.min(), volume,
                    cubic_nonlinear_squeezing(rho)])
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite state metrics.")
    return out


def histogram_model(theta, x):
    # Phase binning:
    # 0 to max(phase) for nonnegative phases; extend to min for negative phases.
    edges = np.linspace(min(0.0, float(theta.min())), theta.max(), PHASE_BINS+1)
    if edges[-1] <= edges[0] or np.ptp(theta) <= 0:
        raise ValueError("The data must cover a nonzero phase range.")
    labels = np.clip(np.digitize(theta, edges)-1, 0, PHASE_BINS-1)
    centers = (edges[:-1]+edges[1:])/2
    counts = np.bincount(labels, minlength=PHASE_BINS)
    groups = []
    for j in np.flatnonzero(counts):
        idx = np.flatnonzero(labels == j)
        hist, bin_edges = np.histogram(x[idx], bins=QUADRATURE_BINS, density=True)
        # Equal-width histogram intervals: the density integrates to one.
        groups.append((idx, rv_histogram((hist, bin_edges), density=True)))
    return centers[labels], groups, counts, edges


def generate_samples(x, groups):
    # Match the previous comparison: one RNG per input dataset, advancing
    # in realization order and then in ascending phase-bin order.
    rng = np.random.default_rng(SEED)
    for k in range(N_MC):
        xx = np.empty_like(x)
        for idx, rv in groups:
            xx[idx] = rv.rvs(size=len(idx), random_state=rng)
        yield k, xx


def init_worker(theta):
    global worker_theta
    worker_theta = theta


def run_mc(job):
    k, x = job
    try:
        rho, diag = reconstruct(worker_theta, x)
        return rho, metrics(rho), diag
    except Exception as exc:
        raise RuntimeError(f"MC realization {k+1} failed: {exc}") from exc


def report(log, original, values):
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    qlo, med, qhi = np.quantile(values, [Q_LOW, 0.5, Q_HIGH], axis=0)
    log.info("\nResults (SD = ensemble sample standard deviation):")
    log.info(f"{'Quantity':27s} {'Exp (raw)':>12s} {'MC mean':>12s} {'MC SD':>12s} "
             f"{'MC SEM':>12s} {'MC-exp':>12s}")
    for name, ref, mu, s in zip(NAMES, original, mean, sd):
        log.info(f"{name:27s} {ref:12.6f} {mu:12.6f} {s:12.6f} "
                 f"{s/np.sqrt(len(values)):12.6f} {mu-ref:12.6f}")
    log.info(f"\nMC percentiles (central {100*(Q_HIGH-Q_LOW):g}% interval; not coverage-calibrated):")
    log.info(f"{'Quantity':27s} {f'Q{100*Q_LOW:g}':>12s} {'MC median':>12s} "
             f"{f'Q{100*Q_HIGH:g}':>12s}")
    for name, lo, m, hi in zip(NAMES, qlo, med, qhi):
        log.info(f"{name:27s} {lo:12.6f} {m:12.6f} {hi:12.6f}")


def report_convergence(log, exp, mc):
    log.info("\nML convergence and physicality checks:")
    log.info(f"{'Quantity':27s} {'Exp (raw)':>12s} "
             f"{'MC min':>12s} {'MC median':>12s} {'MC max':>12s}")
    names = ("ML iterations", "Squared Frobenius distance", "Log-likelihood gap bound",
             "Log-likelihood", "Minimum eigenvalue", "Trace error")
    for j, name in enumerate(names):
        log.info(f"{name:27s} {exp[j]:12.5g} "
                 f"{mc[:, j].min():12.5g} {np.median(mc[:, j]):12.5g} {mc[:, j].max():12.5g}")
    log.info(f"All {len(mc)} MC reconstructions met EPS={EPS:g}.")


def process_file(path, log):
    start = time.perf_counter()
    data = np.load(path, allow_pickle=False)
    if (data.ndim != 2 or data.shape[1] != 2 or len(data) < 2
            or not np.isrealobj(data) or not np.isfinite(data).all()):
        raise ValueError("Expected finite real (phase, quadrature) pairs in an (N, 2) array.")
    theta, x = np.asarray(data, dtype=np.float64).T
    binned_theta, groups, counts, edges = histogram_model(theta, x)
    context = get_context("fork" if sys.platform.startswith("linux") else "spawn")
    log.info("Method: phase-stratified histogram bootstrap")
    log.info(f"Data: {path}")
    log.info(f"Samples per realization: {len(x)}; MC realizations: {N_MC}")
    log.info(f"Workers: {N_WORKERS}; start method: {context.get_start_method()}; one BLAS thread per worker")
    log.info(f"DIM: {DIM}; eta: {ETA}; EPS: {EPS:g}; max iterations: {MAX_ITER}; seed: {SEED}")
    log.info(f"Phase range: [{theta.min():.8f}, {theta.max():.8f}] rad; no wrapping")
    log.info(f"Phase bins: {PHASE_BINS}; width: {edges[1]-edges[0]:.8f} rad")
    log.info(f"Quadrature histogram bins per phase bin: {QUADRATURE_BINS}")
    log.info(f"Phase-bin occupancy: mean={counts.mean():.3f}, median={np.median(counts):.3f}, "
             f"min={counts.min()}, max={counts.max()}, empty={np.count_nonzero(counts == 0)}")
    log.info("Continuous histogram sampling; original bin occupancies; bin-center phase labels.")
    log.info("EM: R rho R; initial rho = I/d; no entropy regularization; no added noise.")
    log.info(f"Wigner grid: [{W_MIN:g}, {W_MAX:g}], {W_POINTS} points/axis; g=sqrt(2)")
    log.info(f"Cubic squeezing: full Gaussian optimization; {CUBIC_ANGLE_POINTS} angles, xatol={CUBIC_XTOL:g}")

    rho_exp, diag_exp = reconstruct(theta, x)
    original = metrics(rho_exp)
    exp_path = RESULTS_DIR / f"{path.stem}_exp.npy"
    mc_path = RESULTS_DIR / f"{path.stem}_MC.npy"
    np.save(exp_path, rho_exp)
    rho_mc = np.empty((N_MC, DIM, DIM), dtype=np.complex128)
    values = np.empty((N_MC, len(NAMES)))
    diagnostics = np.empty((N_MC, len(diag_exp)))
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=context,
                             initializer=init_worker, initargs=(binned_theta,)) as pool:
        for k, (rho, value, diag) in enumerate(pool.map(run_mc, generate_samples(x, groups), chunksize=1)):
            rho_mc[k], values[k], diagnostics[k] = rho, value, diag
    np.save(mc_path, rho_mc)
    report(log, original, values)
    report_convergence(log, diag_exp, diagnostics)
    log.info(f"Saved experimental density matrix: {exp_path}")
    log.info(f"Saved MC density matrices: {mc_path} ({rho_mc.shape})")
    log.info(f"Elapsed time: {time.perf_counter()-start:.2f} s")


def main():
    if (N_MC < 2 or N_WORKERS < 1 or DIM < 2 or not 0 < ETA <= 1
            or PHASE_BINS < 1
            or not (
                QUADRATURE_BINS == "auto"
                or (
                isinstance(QUADRATURE_BINS, (int, np.integer))
                and QUADRATURE_BINS >= 1
                )
            )
            or EPS <= 0 or MAX_ITER < 1
            or not 0 <= Q_LOW < Q_HIGH <= 1 or W_POINTS < 2 or W_MIN >= W_MAX
            or CUBIC_ANGLE_POINTS < 4 or CUBIC_XTOL <= 0):
        raise ValueError("Invalid settings in USER SETTINGS.")
    paths = (sorted(DATA_DIR.glob("*.npy")) if DATA_FILES is None
             else [DATA_DIR / name for name in DATA_FILES])
    if not paths:
        raise FileNotFoundError(f"No NPY files selected in {DATA_DIR}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for path in paths:
        log = logging.getLogger("histogram_bootstrap")
        log.setLevel(logging.INFO)
        log.propagate = False
        handlers = (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(RESULTS_DIR / f"{path.stem}.log", mode="w", encoding="utf-8"))
        for handler in handlers:
            handler.setFormatter(logging.Formatter("%(message)s"))
            log.addHandler(handler)
        try:
            process_file(path, log)
        except Exception:
            log.exception("Calculation failed.")
            raise
        finally:
            for handler in handlers:
                log.removeHandler(handler)
                handler.close()


if __name__ == "__main__":
    main()
