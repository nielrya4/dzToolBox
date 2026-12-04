"""Non-negative matrix factorization of detrital age distributions, after DZnmf.

Saylor, J.E., Sundell, K.E., and Sharman, G.R., 2019, Characterizing sediment sources by
non-negative matrix factorization of detrital geochronological data: Earth and Planetary
Science Letters, v. 512, p. 46-58.

The sink distributions (PDPs or KDEs, one per column) are factorized as X ~= A @ W, where
the columns of A are the source distributions and the columns of W are the mixing
proportions of each sink. X, A and W are all non-negative.

The algorithm is DZnmf's (Kim and Park, 2008, alternating non-negativity-constrained least
squares): solve for A given W, rescale each source to sum to 1, solve for W given A, rescale
each sink's proportions to sum to 1, and repeat until the fit stops changing. Each
least-squares step is a fast combinatorial NNLS (Van Benthem and Keenan, 2004; `kfcnnls.m`
in DZnmf), solved here with the same active-set strategy.

Deviations from the MATLAB code, none of which change the algorithm:
  * the random start is seeded when `seed` is given, so runs are reproducible;
  * the outer active-set loop of the NNLS solver is capped, so a degenerate problem
    cannot loop forever (the MATLAB loop has no cap);
  * there is no progress bar.
"""
import functools
import time
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dz_lib.univariate import metrics
from dz_lib.univariate.distributions import Distribution
from dz_lib.utils import fonts

try:
    from threadpoolctl import threadpool_limits
except ImportError:   # optional: only affects speed
    threadpool_limits = None

# Diagonal added to the normal equations, as in kfcnnls.m (tol = 2^-32)
_RIDGE = 2.0 ** -32


def _single_threaded(function):
    """Run `function` with BLAS limited to one thread.

    These factorizations are many small matrix products, where BLAS threading costs more than it
    saves (up to ~4x slower on 8 cores, and worse with several web workers). The limit is
    process-wide while the call runs, so overlapping calls from different threads can leave it
    at 1 afterwards; that only affects speed.
    """
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if threadpool_limits is None:
            return function(*args, **kwargs)
        with threadpool_limits(limits=1, user_api="blas"):
            return function(*args, **kwargs)
    return wrapper


# ----------------------------------------------------------------------
# Non-negative least squares (Van Benthem and Keenan, 2004; kfcnnls.m)
# ----------------------------------------------------------------------
def _cssls(CtC, CtA, passive=None):
    """Solve CtC @ K = CtA for the passive variables of each column (kfcnnls.m `cssls`).

    Columns that share a passive set are solved together, so each distinct set costs one
    small linear solve.
    """
    n_var = CtC.shape[0]
    if passive is None or passive.all():
        return np.linalg.solve(CtC + _RIDGE * np.eye(n_var), CtA)
    K = np.zeros(CtA.shape)
    if n_var <= 62:
        codes = (1 << np.arange(n_var - 1, -1, -1, dtype=np.int64)) @ passive.astype(np.int64)
        _, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(passive, axis=1, return_index=True, return_inverse=True)
    inverse = np.ravel(inverse)
    for group, column in enumerate(first):
        variables = passive[:, column]
        if not variables.any():
            continue
        columns = np.flatnonzero(inverse == group)
        sub = CtC[np.ix_(variables, variables)] + _RIDGE * np.eye(int(variables.sum()))
        K[np.ix_(variables, columns)] = np.linalg.solve(sub, CtA[np.ix_(variables, columns)])
    return K


def fcnnls(C, A):
    """Solve min ||A - C @ K|| subject to K >= 0 for every column of A.

    Port of `kfcnnls.m` with the linear kernel (C is n_obs x n_var, A is n_obs x n_rhs,
    K is n_var x n_rhs).
    """
    C = np.asarray(C, dtype=float)
    A = np.asarray(A, dtype=float)
    n_var, n_rhs = C.shape[1], A.shape[1]
    CtC = C.T @ C
    CtA = C.T @ A

    K = _cssls(CtC, CtA)
    passive = K > 0
    K[~passive] = 0.0
    D = K.copy()
    W = np.zeros((n_var, n_rhs))
    unsettled = np.flatnonzero(~passive.all(axis=0))
    inner_iterations, max_inner = 0, 3 * n_var
    outer_iterations, max_outer = 0, 10 * n_var + 10

    while unsettled.size and outer_iterations < max_outer:
        outer_iterations += 1
        K[:, unsettled] = _cssls(CtC, CtA[:, unsettled], passive[:, unsettled])
        infeasible = np.flatnonzero((K < 0).any(axis=0))
        # Make infeasible solutions feasible (the standard NNLS inner loop)
        while infeasible.size and inner_iterations < max_inner:
            inner_iterations += 1
            rows, cols = np.nonzero(passive[:, infeasible] & (K[:, infeasible] < 0))
            if rows.size == 0:
                break
            columns = infeasible[cols]
            alpha = np.full((n_var, infeasible.size), np.inf)
            alpha[rows, cols] = D[rows, columns] / (D[rows, columns] - K[rows, columns])
            min_rows = alpha.argmin(axis=0)
            alpha_min = alpha[min_rows, np.arange(infeasible.size)]
            D[:, infeasible] -= alpha_min[None, :] * (D[:, infeasible] - K[:, infeasible])
            D[min_rows, infeasible] = 0.0
            passive[min_rows, infeasible] = False
            K[:, infeasible] = _cssls(CtC, CtA[:, infeasible], passive[:, infeasible])
            infeasible = np.flatnonzero((K < 0).any(axis=0))
        # Check the solutions for optimality; add the best variable to the rest
        W[:, unsettled] = CtA[:, unsettled] - CtC @ K[:, unsettled]
        gradient = np.where(passive[:, unsettled], 0.0, W[:, unsettled])
        unsettled = unsettled[~(gradient <= 0).all(axis=0)]
        if unsettled.size:
            gradient = np.where(passive[:, unsettled], 0.0, W[:, unsettled])
            passive[gradient.argmax(axis=0), unsettled] = True
            D[:, unsettled] = K[:, unsettled]
    return K


# ----------------------------------------------------------------------
# DZnmf
# ----------------------------------------------------------------------
@dataclass
class NMFResult:
    """One factorization. `sources` is n_x by n_sources, `weights` is n_sources by n_sinks."""
    sources: np.ndarray
    weights: np.ndarray
    n_iter: int
    residual: float            # Frobenius norm of X - sources @ weights
    converged: bool            # False if the iteration cap was reached first
    seconds: float
    fit: pd.DataFrame = field(default=None)  # per-sink R^2, likeness, KS D and Kuiper V

    @property
    def n_sources(self):
        return self.sources.shape[1]

    @property
    def reconstruction(self):
        return self.sources @ self.weights


def _column_sum_normalise(M):
    return M / M.sum(axis=0, keepdims=True)


@_single_threaded
def dznmf(X, n_sources: int, max_iter: int = 10000, residual: float = 1e-8, tof: float = 2e-16,
          seed=None, init_weights=None) -> NMFResult:
    """Factorize X (n_x by n_sinks, one non-negative distribution per column) into sources.

    Stopping rules are DZnmf's, checked every 20 iterations: the change in the
    reconstruction is <= `tof`, or the residual is <= `residual`, or `max_iter` is reached.
    `init_weights` (n_sources by n_sinks) replaces the random starting proportions, which
    is how a run is made to match another implementation exactly.
    """
    start = time.perf_counter()
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array with one distribution per column")
    if (X < 0).any():
        raise ValueError("X must be non-negative")
    n_x, n_sinks = X.shape
    n_sources = int(n_sources)
    if not 1 <= n_sources <= n_sinks:
        raise ValueError(f"n_sources must be between 1 and the number of sinks ({n_sinks})")

    rng = np.random.default_rng(seed)
    if init_weights is None:
        weights = rng.random((n_sources, n_sinks))
    else:
        weights = np.array(init_weights, dtype=float)
        if weights.shape != (n_sources, n_sinks):
            raise ValueError(f"init_weights must have shape {(n_sources, n_sinks)}")
    previous_fit = None
    sources = None
    iterations, converged = 0, False
    for iterations in range(1, int(max_iter) + 1):
        sources = _column_sum_normalise(fcnnls(weights.T, X.T).T)
        weights = _column_sum_normalise(fcnnls(sources, X))
        if iterations % 20 == 0 or iterations == max_iter:
            fit = sources @ weights
            change = np.inf if previous_fit is None else np.linalg.norm(previous_fit - fit)
            previous_fit = fit
            current = np.linalg.norm(X - fit)
            if tof >= change or residual >= current:
                converged = True
                break
    final_residual = float(np.linalg.norm(X - sources @ weights))
    return NMFResult(sources, weights, iterations, final_residual, converged,
                     time.perf_counter() - start)


def fit_metrics(X, sources, weights) -> pd.DataFrame:
    """Compare each input sink with its reconstruction, as DZnmf does.

    R^2 and likeness use the distributions; KS D and Kuiper V use their cumulative sums
    (DZnmf compares the CDFs of the distributions, not of the raw ages).
    """
    X = np.asarray(X, dtype=float)
    fitted = sources @ weights
    rows = []
    for i in range(X.shape[1]):
        a, b = fitted[:, i], X[:, i]
        rows.append({
            "r2": metrics.r2(a, b),
            "likeness": metrics.likeness(a, b),
            "ks": metrics.ks(np.cumsum(a), np.cumsum(b)),
            "kuiper": metrics.kuiper(np.cumsum(a), np.cumsum(b)),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Hybrid engine: one fast solver that can be set up to follow DZnmf or a
# scikit-learn-style NMF
# ----------------------------------------------------------------------
# Both programs alternate between solving for the weights and for the sources. They differ in
# a handful of choices, which are the parameters of `hybrid_nmf`:
#
#   init            'random' starts from random weights (DZnmf); 'nndsvda' / 'nndsvd' start from the
#                   leading singular vectors (Boutsidis and Gallopoulos, 2008), which is
#                   deterministic.
#   update_first    which factor is solved first in each iteration.
#   inner_sweeps    coordinate-descent sweeps per factor update. 1 is one sweep (scikit-learn's "cd"
#                   solver, after Cichocki and Phan, 2009); a large number with `inner_tol` solves the
#                   non-negative least squares problem to convergence, as DZnmf's `kfcnnls` does.
#   normalize       rescale every source and every sink's proportions to sum to 1 after each update
#                   (DZnmf), or let the scale float and normalise once at the end.
#   stop            'dznmf': the change in the reconstruction or the residual is small, checked every
#                   20 iterations. 'violation': the projected-gradient violation has fallen to `tol`
#                   times its first value (scikit-learn).
#
# A coordinate-descent sweep updates one component at a time, but each update is a single vector
# operation over every age (or every sink), so there is no per-column active-set bookkeeping.
PRESETS = {
    # Follows DZnmf: random start, sources first, NNLS solved to convergence, simplex-normalised
    "dznmf": dict(init="random", update_first="sources", inner_sweeps=100, inner_tol=1e-12,
                  normalize=True, stop="dznmf", max_iter=10000, residual=1e-8, tof=2e-16, tol=1e-8),
    # DZnmf's model (sum-to-1 sources and proportions, sources solved first) on a deterministic
    # NNDSVD-a start with 10 coordinate-descent sweeps per update. Not step-for-step DZnmf, but on
    # the Grand Canyon data it reaches DZnmf's best-of-5-random-starts residual at every rank 2-8
    # from one run.
    "hybrid": dict(init="nndsvda", update_first="sources", inner_sweeps=10, inner_tol=None,
                   normalize=True, stop="dznmf", max_iter=10000, residual=1e-8, tof=2e-16, tol=1e-8),
    # Follows scikit-learn's cd solver with nndsvda: deterministic, one sweep per update
    "detritalpy": dict(init="nndsvda", update_first="weights", inner_sweeps=1, inner_tol=None,
                       normalize=False, stop="violation", max_iter=10000, residual=1e-8, tof=2e-16, tol=1e-8),
}


def _nndsvd(X, k, fill_zeros):
    """Non-negative double SVD initialisation. Returns sources (k, n_x) and weights (k, n_sinks)."""
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    sources = np.zeros((k, X.shape[0]))
    weights = np.zeros((k, X.shape[1]))
    sources[0] = np.sqrt(S[0]) * np.abs(U[:, 0])
    weights[0] = np.sqrt(S[0]) * np.abs(Vt[0])
    for j in range(1, k):
        y, x = U[:, j], Vt[j]                      # source-side and sink-side singular vectors
        x_p, y_p = np.maximum(x, 0), np.maximum(y, 0)
        x_n, y_n = np.abs(np.minimum(x, 0)), np.abs(np.minimum(y, 0))
        m_p = np.linalg.norm(x_p) * np.linalg.norm(y_p)
        m_n = np.linalg.norm(x_n) * np.linalg.norm(y_n)
        if m_p > m_n:
            u, v, sigma = x_p / np.linalg.norm(x_p), y_p / np.linalg.norm(y_p), m_p
        else:
            u, v, sigma = x_n / np.linalg.norm(x_n), y_n / np.linalg.norm(y_n), m_n
        scale = np.sqrt(S[j] * sigma)
        weights[j], sources[j] = scale * u, scale * v
    eps = np.finfo(float).eps
    sources[sources < eps] = 0.0
    weights[weights < eps] = 0.0
    if fill_zeros:
        mean = X.mean()
        sources[sources == 0] = mean
        weights[weights == 0] = mean
    return sources, weights


def _cd_update(F, BtB, DBt, sweeps, inner_tol):
    """Coordinate-descent update of F (k, n) in place for min ||D - B F||, F >= 0.

    BtB is B.T @ B and DBt is B.T @ D (both fixed during the update). Components are visited in
    order, each updated for every column at once. Returns the projected-gradient violation of the
    first sweep.
    """
    violation = 0.0
    for sweep in range(int(sweeps)):
        largest_change = 0.0
        for t in range(F.shape[0]):
            hess = BtB[t, t]
            if hess == 0:
                continue
            grad = BtB[t] @ F - DBt[t]
            if sweep == 0:
                violation += np.abs(np.where(F[t] == 0, np.minimum(grad, 0.0), grad)).sum()
            new = np.maximum(F[t] - grad / hess, 0.0)
            if inner_tol:
                largest_change = max(largest_change, float(np.abs(new - F[t]).max()))
            F[t] = new
        if inner_tol and largest_change <= inner_tol * max(float(F.max()), 1e-300):
            break
    return violation


def _normalise_rows(F):
    total = F.sum(axis=1, keepdims=True)
    np.divide(F, total, out=F, where=total > 0)


def _normalise_cols(F):
    total = F.sum(axis=0, keepdims=True)
    np.divide(F, total, out=F, where=total > 0)


@_single_threaded
def hybrid_nmf(X, n_sources: int, preset: str = "detritalpy", seed=None, init_weights=None,
               init_sources=None, **overrides) -> NMFResult:
    """Factorize X (n_x by n_sinks) with the hybrid engine.

    `preset` ('dznmf' or 'detritalpy', see PRESETS) sets every parameter; any of them can be
    overridden by keyword: init, update_first, inner_sweeps, inner_tol, normalize, stop, max_iter,
    residual, tof, tol. `init_weights` (n_sources, n_sinks) and `init_sources` (n_sources, n_x)
    replace the starting factors. Returns proportions and sources normalised to sum to 1; where the
    scale floated during the fit it is moved from the sources into the proportions first, so
    sources @ weights is still the fitted reconstruction.
    """
    start = time.perf_counter()
    try:
        p = {**PRESETS[preset], **overrides}
    except KeyError:
        raise ValueError(f"unknown preset '{preset}'; choose from {sorted(PRESETS)}")
    unknown = set(p) - set(PRESETS["dznmf"])
    if unknown:
        raise ValueError(f"unknown parameter(s): {sorted(unknown)}")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or (X < 0).any():
        raise ValueError("X must be a non-negative 2D array with one distribution per column")
    n_x, n_sinks = X.shape
    k = int(n_sources)
    if not 1 <= k <= n_sinks:
        raise ValueError(f"n_sources must be between 1 and the number of sinks ({n_sinks})")
    if p["init"] not in ("random", "nndsvd", "nndsvda"):
        raise ValueError("init must be 'random', 'nndsvd' or 'nndsvda'")
    if p["update_first"] not in ("sources", "weights"):
        raise ValueError("update_first must be 'sources' or 'weights'")
    if p["stop"] not in ("dznmf", "violation"):
        raise ValueError("stop must be 'dznmf' or 'violation'")

    # Starting factors, stored as (k, n) so each component is a contiguous row
    rng = np.random.default_rng(seed)
    if p["init"] == "random":
        weights = rng.random((k, n_sinks))                      # drawn first, as in dznmf
        sources = rng.random((k, n_x)) * np.sqrt(X.mean())      # only used when sources are not solved first
    else:
        sources, weights = _nndsvd(X, k, fill_zeros=p["init"] == "nndsvda")
    if init_weights is not None:
        weights = np.array(init_weights, dtype=float)
    if init_sources is not None:
        sources = np.array(init_sources, dtype=float)
    if weights.shape != (k, n_sinks) or sources.shape != (k, n_x):
        raise ValueError("init_weights and init_sources must have shapes (n_sources, n_sinks) and (n_sources, n_x)")

    XT = np.ascontiguousarray(X.T)
    previous_fit, violation_init, converged = None, None, False
    iterations = 0
    for iterations in range(1, int(p["max_iter"]) + 1):
        violation = 0.0
        for factor in ((("sources", "weights") if p["update_first"] == "sources" else ("weights", "sources"))):
            if factor == "weights":
                violation += _cd_update(weights, sources @ sources.T, sources @ X, p["inner_sweeps"], p["inner_tol"])
                if p["normalize"]:
                    _normalise_cols(weights)
            else:
                violation += _cd_update(sources, weights @ weights.T, weights @ XT, p["inner_sweeps"], p["inner_tol"])
                if p["normalize"]:
                    _normalise_rows(sources)
        if p["stop"] == "violation":
            if violation_init is None:
                violation_init = violation
            if violation_init == 0 or violation / violation_init <= p["tol"]:
                converged = True
                break
        elif iterations % 20 == 0 or iterations == p["max_iter"]:
            fit = sources.T @ weights
            change = np.inf if previous_fit is None else np.linalg.norm(previous_fit - fit)
            previous_fit = fit
            if p["tof"] >= change or p["residual"] >= np.linalg.norm(X - fit):
                converged = True
                break

    mass = sources.sum(axis=1)
    if (mass <= 0).any():
        raise ValueError("NMF produced an end member with zero total mass")
    sources = (sources / mass[:, None]).T
    weights = weights * mass[:, None]
    total = weights.sum(axis=0, keepdims=True)
    if (total <= 0).any():
        raise ValueError("NMF produced a sample with zero total weight")
    weights = weights / total
    return NMFResult(sources, weights, iterations, float(np.linalg.norm(X - sources @ weights)),
                     converged, time.perf_counter() - start)


def factorize(X, n_sources: int, n_starts: int = 1, seed=None, preset=None, **options) -> NMFResult:
    """Run the factorization from `n_starts` starts and keep the lowest residual.

    With `preset=None` this is `dznmf`, the line-by-line DZnmf port. With a preset name ('dznmf'
    or 'detritalpy') it is `hybrid_nmf`, which is much faster. Each start uses its own seed
    derived from `seed`, so the result is reproducible when `seed` is given. A deterministic
    preset gives the same answer from every start, so one start is enough.
    """
    seeds = np.random.SeedSequence(seed).spawn(max(int(n_starts), 1))
    best = None
    for child in seeds:
        if preset is None:
            result = dznmf(X, n_sources, seed=child, **options)
        else:
            result = hybrid_nmf(X, n_sources, preset=preset, seed=child, **options)
        if best is None or result.residual < best.residual:
            best = result
    best.fit = fit_metrics(X, best.sources, best.weights)
    return best


def rank_sweep(X, max_sources: int, min_sources: int = 2, **options) -> list:
    """Factorize at every rank from `min_sources` to `max_sources` (DZnmf's "optimal rank")."""
    return [factorize(X, k, **options) for k in range(int(min_sources), int(max_sources) + 1)]


def rank_summary(results: list) -> pd.DataFrame:
    """Mean and standard deviation of each fit metric by rank, plus residual and iterations."""
    rows = []
    for result in results:
        row = {"n_sources": result.n_sources, "residual": result.residual,
               "n_iter": result.n_iter, "converged": result.converged}
        for name in ("r2", "likeness", "ks", "kuiper"):
            row[f"mean_{name}"] = result.fit[name].mean()
            row[f"std_{name}"] = result.fit[name].std(ddof=1) if len(result.fit) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).set_index("n_sources")


def source_distributions(result: NMFResult, x_values) -> [Distribution]:
    """The sources of a result as Distributions named "Source 1", "Source 2", ..."""
    return [Distribution(f"Source {i + 1}", x_values, result.sources[:, i]) for i in range(result.n_sources)]


def proportions_frame(result: NMFResult, sink_names) -> pd.DataFrame:
    """Percent of each source in each sink (one row per sink, one column per source)."""
    return pd.DataFrame(result.weights.T * 100, index=list(sink_names),
                        columns=[f"Source {i + 1}" for i in range(result.n_sources)])


def factorize_distributions(sinks: [Distribution], n_sources: int, **options):
    """Factorize sink Distributions that share an x grid.

    Returns the source Distributions ("Source 1", ...), a DataFrame of mixing proportions
    (percent; one row per sink) and the NMFResult. `options` go to `factorize`
    (n_starts, seed, preset, and the engine's own parameters).
    """
    X = np.column_stack([np.asarray(d.y_values, dtype=float) for d in sinks])
    result = factorize(X, n_sources, **options)
    return (source_distributions(result, sinks[0].x_values),
            proportions_frame(result, [d.name for d in sinks]), result)


# ----------------------------------------------------------------------
# Tables and graphs
# ----------------------------------------------------------------------
def fit_table(result: NMFResult, sink_names, title: str = "NMF Fit Table") -> pd.DataFrame:
    """Per-sink agreement between each input and its reconstruction, with mean and standard deviation."""
    if result.fit is None:
        raise ValueError("result has no fit metrics; build it with factorize()")
    df = result.fit.copy()
    df.index = list(sink_names)
    df.columns = ["Cross-correlation (R²)", "Likeness", "KS D", "Kuiper V"]
    summary = pd.DataFrame({"Mean": df.mean(), "Std. Dev.": df.std(ddof=1) if len(df) > 1 else np.nan}).T
    df = pd.concat([df, summary]).round(4)
    df.style.set_table_attributes("style='display:inline'").set_caption(title)
    return df.rename_axis(columns="Sample Name")


def _font(font_path):
    return fonts.get_font(font_path) if font_path else fonts.get_default_font()


def proportions_graph(proportions: pd.DataFrame, title: str = "Source Proportions", font_path: str = None,
                      font_size: float = 12, fig_width: float = 9, fig_height: float = 7,
                      color_map: str = "plasma"):
    """Stacked bars of the percent of each source in each sink, coloured like the sources graph."""
    font = _font(font_path)
    n_sources = proportions.shape[1]
    colors = plt.cm.get_cmap(color_map, n_sources)(np.linspace(0, 1, n_sources))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=100)
    x = np.arange(len(proportions))
    bottom = np.zeros(len(proportions))
    for i, name in enumerate(proportions.columns):
        ax.bar(x, proportions[name].to_numpy(), bottom=bottom, color=colors[i], label=name, width=0.8)
        bottom += proportions[name].to_numpy()
    ax.set_ylim(0, 100)
    ax.set_ylabel("Proportion (%)", fontsize=font_size, fontproperties=font)
    ax.set_title(title, fontsize=font_size * 2, fontproperties=font)
    ax.set_xticks(x)
    ax.set_xticklabels(proportions.index, rotation=45, ha="right", fontsize=font_size, fontproperties=font)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), prop=font.copy())
    plt.tight_layout()
    plt.close()
    return fig


def rank_graph(summary: pd.DataFrame, title: str = "Fit versus Number of Sources", font_path: str = None,
               font_size: float = 12, fig_width: float = 9, fig_height: float = 7):
    """Mean fit metrics (± one standard deviation across sinks) against the number of sources,
    from `rank_summary`. Left: R² and likeness (higher is better). Right: KS D and Kuiper V (lower)."""
    font = _font(font_path)
    fig, (left, right) = plt.subplots(1, 2, figsize=(fig_width, fig_height), dpi=100, sharex=True)
    ranks = summary.index.to_numpy()
    for ax, columns in ((left, [("r2", "Cross-correlation (R²)"), ("likeness", "Likeness")]),
                        (right, [("ks", "KS D"), ("kuiper", "Kuiper V")])):
        for name, label in columns:
            ax.errorbar(ranks, summary[f"mean_{name}"], yerr=summary[f"std_{name}"].fillna(0), marker="o",
                        capsize=3, label=label)
        ax.set_xticks(ranks)
        ax.set_xlabel("Number of sources", fontsize=font_size, fontproperties=font)
        ax.legend(prop=font.copy())
    fig.suptitle(title, fontsize=font_size * 2, fontproperties=font)
    plt.tight_layout()
    plt.close()
    return fig
