"""
Hodge-theory test statistics for the Bradley-Terry hypothesis test.

Two statistics are implemented:

score_resid_rms (eq. 5)
    Global consistency: weighted RMS of pairwise residuals
    r_ij = (beta_i - beta_j) - Y_ij
    where beta = log(alpha_hat) and Y_ij = log((A[i,j]+eps)/(A[j,i]+eps)).
    Under BT, these residuals should be near zero.

triangle_curl_rms (eq. 6)
    Local consistency: RMS of triangle curl values
    curl_ijk = Y_ij + Y_jk + Y_ki
    Under BT, log-odds are additive so every triangle curl is exactly 0.

Reference
---------
Jiang et al. (2011), "Statistical Ranking and Combinatorial Hodge Theory"
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from .bt import spectral_bt_scores


def score_resid_rms(
    A: csr_matrix,
    alpha_hat: np.ndarray,
    eps: float = 0.5,
) -> float:
    """
    Global consistency statistic (eq. 5 in the paper).

    Computes the weighted root-mean-square of residuals
        r_ij = (beta_i - beta_j) - Y_ij
    where Y_ij = log((A[i,j] + eps) / (A[j,i] + eps)) is the empirical
    log-odds for the Largest Connected Component (LCC), and weights are
    n_ij = A[i,j] + A[j,i].

    Parameters
    ----------
    A         : sparse count matrix for the LCC (or larger graph—LCC is
                extracted internally)
    alpha_hat : BT scores for the nodes of the LCC, in the same node ordering
                as the LCC of A (i.e. the alpha_hat returned by
                spectral_bt_scores(A))
    eps       : Laplace smoothing constant (paper: 0.5)

    Returns
    -------
    float (nan if the LCC has no edges)
    """
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)

    _, _, nodes, _, edges = spectral_bt_scores(A)
    Ac = A[nodes][:, nodes].toarray()

    beta = np.log(np.maximum(alpha_hat, 1e-16))
    ei, ej, n_arr = edges["ei"], edges["ej"], edges["n"]

    if n_arr.size == 0 or n_arr.sum() == 0:
        return np.nan

    Y_ij = np.log((Ac[ei, ej] + eps) / (Ac[ej, ei] + eps))
    r = (beta[ei] - beta[ej]) - Y_ij
    return float(np.sqrt(np.sum(n_arr * r**2) / np.sum(n_arr)))


def triangle_curl_rms(
    A: np.ndarray | csr_matrix,
    eps: float = 0.5,
    max_triangles: int | None = 20_000,
    seed: int = 0,
) -> float:
    """
    Local consistency (triangle curl) statistic (eq. 6 in the paper).

    Computes the RMS of curl_ijk = Y_ij + Y_jk + Y_ki over all triangles
    {i,j,k} present in the comparison graph (i.e. all three pairs have at
    least one comparison).  Under BT, every curl value is 0.

    Parameters
    ----------
    A             : dense or sparse (n, n) count matrix (LCC already isolated)
    eps           : Laplace smoothing constant (paper: 0.5)
    max_triangles : randomly subsample this many triangles if the graph has
                    more (None = use all)
    seed          : RNG seed for triangle subsampling

    Returns
    -------
    float (nan if no triangle exists in the graph)
    """
    if hasattr(A, "toarray"):
        A = A.toarray()
    A = np.asarray(A, float)
    n = A.shape[0]
    K = A + A.T  # symmetric total-comparison matrix

    triangles = [
        (i, j, k)
        for i in range(n - 2)
        for j in range(i + 1, n - 1)
        for k in range(j + 1, n)
        if K[i, j] > 0 and K[j, k] > 0 and K[k, i] > 0
    ]

    if not triangles:
        return np.nan

    if max_triangles is not None and len(triangles) > max_triangles:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(triangles), size=max_triangles, replace=False)
        triangles = [triangles[i] for i in idx]

    curl_sq = np.empty(len(triangles))
    for t, (i, j, k) in enumerate(triangles):
        Y_ij = np.log((A[i, j] + eps) / (A[j, i] + eps))
        Y_jk = np.log((A[j, k] + eps) / (A[k, j] + eps))
        Y_ki = np.log((A[k, i] + eps) / (A[i, k] + eps))
        curl_sq[t] = (Y_ij + Y_jk + Y_ki) ** 2

    return float(np.sqrt(curl_sq.mean()))
