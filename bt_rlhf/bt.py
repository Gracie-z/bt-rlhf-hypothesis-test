"""
Bradley-Terry model: spectral score estimation and synthetic data simulation.

Score estimation uses the RankCentrality algorithm (Negahban et al., 2012),
which recovers BT scores from the stationary distribution of a canonical
random walk on the comparison graph.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, triu
from scipy.sparse.csgraph import connected_components
from numpy.random import Generator, default_rng
from typing import TypedDict


class EdgeData(TypedDict):
    ei: np.ndarray   # source node indices (i < j, within LCC)
    ej: np.ndarray   # target node indices
    n: np.ndarray    # total comparisons n_ij = A[i,j] + A[j,i]
    y: np.ndarray    # wins of i over j (A[i,j]) for i < j


def alpha_from_pi(pi: np.ndarray) -> np.ndarray:
    """Normalize a stationary distribution to BT scores with mean = 1."""
    pi = np.maximum(np.asarray(pi, float), 1e-16)
    return pi / pi.mean()


def bt_win_probs(alpha: np.ndarray) -> np.ndarray:
    """
    Full (n, n) BT win-probability matrix.
    P[i, j] = alpha_i / (alpha_i + alpha_j).  Diagonal = 0.5.
    """
    a = alpha[:, None]
    b = alpha[None, :]
    P = a / (a + b)
    np.fill_diagonal(P, 0.5)
    return P


def simulate_bt_counts(
    K: np.ndarray,
    alpha: np.ndarray,
    rng: Generator | None = None,
) -> np.ndarray:
    """
    Draw a synthetic win matrix W from the BT model with scores alpha.

    Parameters
    ----------
    K     : (n, n) symmetric matrix; K[i,j] = total comparisons for pair (i,j)
    alpha : (n,) positive BT scores
    rng   : numpy Generator; created with default_rng() if None

    Returns
    -------
    W : (n, n) int array; W[i,j] = # times i beat j (W + W.T == K)
    """
    if rng is None:
        rng = default_rng()
    n = len(alpha)
    P = bt_win_probs(alpha)
    W = np.zeros((n, n), int)
    for i, j in zip(*np.triu_indices(n, 1)):
        kij = int(K[i, j])
        if kij <= 0:
            continue
        w = rng.binomial(kij, P[i, j])
        W[i, j] = w
        W[j, i] = kij - w
    return W


def spectral_bt_scores(
    A: csr_matrix,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, EdgeData]:
    """
    Estimate Bradley-Terry scores via RankCentrality (Negahban et al., 2012).

    The algorithm builds a canonical row-stochastic Markov chain S on the
    Largest Connected Component (LCC) of the comparison graph, then returns
    its stationary distribution pi as the BT score estimate.

    Transition probabilities:
        P[i, j] = A[j, i] / (A[i, j] + A[j, i])   for i != j
    S is the lazy version normalised by d_max so that all rows sum to 1.

    Parameters
    ----------
    A        : (K, K) sparse matrix; A[i,j] = # times item i beat item j
    tol      : L1 convergence tolerance for power iteration
    max_iter : maximum power-iteration steps

    Returns
    -------
    alpha_hat : (Kc,) BT scores on the LCC, normalised so mean = 1
    pi        : (Kc,) stationary distribution (unnormalised alpha_hat)
    nodes     : (Kc,) node indices in the original K-dim space forming the LCC
    d_max     : float, row-sum normaliser used to build S
    edges     : EdgeData dict (ei, ej, n, y) for the LCC upper-triangle edges
    """
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    A = A.copy()
    A.setdiag(0)
    A.eliminate_zeros()

    # Largest Connected Component
    N = (A + A.T).tocsr()
    N.setdiag(0)
    N.eliminate_zeros()
    G = N.copy()
    G.data[:] = 1.0
    n_comp, labels = connected_components(G, directed=False)
    if n_comp > 1:
        nodes = np.where(labels == np.bincount(labels).argmax())[0]
    else:
        nodes = np.arange(A.shape[0])

    A = A[nodes][:, nodes].tocsr()
    N = (A + A.T).tocsr()
    N.setdiag(0)
    N.eliminate_zeros()
    Kc = A.shape[0]

    if Kc < 2:
        edges: EdgeData = {
            "ei": np.array([], int), "ej": np.array([], int),
            "n": np.array([], float), "y": np.array([], float),
        }
        return np.array([1.0]), np.array([1.0]), nodes, 1.0, edges

    # Upper-triangle edge lists
    Nu = triu(N, 1).tocoo()
    ei, ej, n_arr = Nu.row, Nu.col, Nu.data.astype(float)
    Au = triu(A, 1).tocoo()
    y_lookup = {(int(r), int(c)): float(v) for r, c, v in zip(Au.row, Au.col, Au.data)}
    y_ij = np.array([y_lookup.get((int(i), int(j)), 0.0) for i, j in zip(ei, ej)])

    # P[i,j] = prob j beats i  (for i<j in upper triangle)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_upper = np.nan_to_num((n_arr - y_ij) / n_arr)
        p_lower = np.nan_to_num(y_ij / n_arr)

    P_rows = np.concatenate([ei, ej])
    P_cols = np.concatenate([ej, ei])
    P_data = np.concatenate([p_upper, p_lower])

    row_sums = np.bincount(P_rows, weights=P_data, minlength=Kc).astype(float)
    d_max = float(row_sums.max()) if row_sums.size else 1.0

    # Canonical lazy Markov chain S = (off-diagonal P/d_max) + (1 - row_sum/d_max)*I
    S_off = coo_matrix((P_data / d_max, (P_rows, P_cols)), shape=(Kc, Kc)).tocsr()
    diag = 1.0 - row_sums / d_max
    S = (S_off + csr_matrix((diag, (np.arange(Kc), np.arange(Kc))), shape=(Kc, Kc))).tocsr()

    # Power iteration: pi @ S -> pi
    pi = np.full(Kc, 1.0 / Kc)
    for _ in range(max_iter):
        pi_next = pi @ S
        pi_next /= pi_next.sum()
        if np.linalg.norm(pi_next - pi, 1) < tol:
            pi = pi_next
            break
        pi = pi_next

    edges = {"ei": ei, "ej": ej, "n": n_arr, "y": y_ij}
    return alpha_from_pi(pi), pi, nodes, d_max, edges
