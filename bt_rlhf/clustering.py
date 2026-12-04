"""
BIC-guided k-means clustering and per-question-cluster count matrix construction.

Pipeline
--------
1. (Optional) PCA dimensionality reduction on embeddings.
2. BIC-guided MiniBatchKMeans to select k_ans (answer clusters) and k_q
   (question clusters).
3. Build sparse count matrices A^(b)[i,j] = # times answer cluster i was
   preferred over answer cluster j, for questions in question cluster b.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans


# ---------------------------------------------------------------------------
# BIC for k-means
# ---------------------------------------------------------------------------

def kmeans_bic(km: MiniBatchKMeans, X: np.ndarray) -> float:
    """
    Approximate BIC for a fitted MiniBatchKMeans model.

    BIC = n * d * log(SSE/n) + k * (d + 1) * log(n)

    This penalises model complexity (k) relative to the reconstruction error
    (SSE = km.inertia_), consistent with the formula used in the paper.
    """
    n, d = X.shape
    sse = km.inertia_
    return n * d * np.log(sse / n + 1e-12) + km.n_clusters * (d + 1) * np.log(n)


def select_k_by_bic(
    X: np.ndarray,
    k_values: list[int],
    random_state: int = 0,
    batch_size: int = 4096,
    verbose: bool = False,
) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Fit MiniBatchKMeans for each k in k_values and return the k with lowest BIC.

    Returns
    -------
    best_k   : int
    sse_arr  : SSE for each k
    bic_arr  : BIC for each k
    """
    sse_list, bic_list = [], []
    for k in k_values:
        km = MiniBatchKMeans(
            n_clusters=k, random_state=random_state, batch_size=batch_size, n_init="auto"
        )
        km.fit(X)
        sse = float(km.inertia_)
        bic = kmeans_bic(km, X)
        sse_list.append(sse)
        bic_list.append(bic)
        if verbose:
            print(f"  k={k:<4d}  SSE={sse:,.0f}  BIC={bic:,.2f}")

    bic_arr = np.array(bic_list)
    best_k = k_values[int(np.argmin(bic_arr))]
    return best_k, np.array(sse_list), bic_arr


# ---------------------------------------------------------------------------
# Count matrix construction
# ---------------------------------------------------------------------------

def build_count_matrices(
    emb_q: np.ndarray,
    emb_pref: np.ndarray,
    emb_disp: np.ndarray,
    k_q: int = 5,
    k_ans: int = 400,
    pca_q: int | None = 256,
    pca_a: int | None = 256,
    random_state: int = 0,
    batch_size: int = 4096,
) -> tuple[list[csr_matrix], np.ndarray, np.ndarray, np.ndarray]:
    """
    Cluster questions and answers, then build one count matrix per question
    cluster.

    Parameters
    ----------
    emb_q    : (N, D) question embeddings
    emb_pref : (N, D) preferred-answer embeddings
    emb_disp : (N, D) dispreferred-answer embeddings
    k_q      : number of question clusters (paper: 5)
    k_ans    : number of answer clusters  (paper: 400, chosen by BIC)
    pca_q    : reduce question embeddings to this many PCs before clustering;
               None = no reduction (paper: 256)
    pca_a    : reduce answer embeddings to this many PCs before clustering;
               None = no reduction (paper: 256)
    random_state : RNG seed
    batch_size   : MiniBatchKMeans batch size

    Returns
    -------
    A_list     : list of k_q sparse (k_ans, k_ans) count matrices.
                 A_list[b][i, j] = # times answer cluster i was preferred
                 over answer cluster j among comparisons in question cluster b.
                 Diagonal entries are zeroed out.
    q_labels   : (N,) question cluster assignments
    labels_pref: (N,) preferred-answer cluster assignments
    labels_disp: (N,) dispreferred-answer cluster assignments
    """
    N = emb_q.shape[0]

    # Optional PCA on questions
    if pca_q is not None:
        Zq = PCA(
            n_components=min(pca_q, emb_q.shape[1]),
            svd_solver="randomized",
            random_state=random_state,
        ).fit_transform(emb_q)
    else:
        Zq = emb_q

    # Optional PCA on answers (fit on preferred + dispreferred pooled)
    if pca_a is not None:
        Xa = np.vstack([emb_pref, emb_disp])
        Xa_pca = PCA(
            n_components=min(pca_a, Xa.shape[1]),
            svd_solver="randomized",
            random_state=random_state,
        ).fit_transform(Xa)
        Zpref, Zdisp = Xa_pca[:N], Xa_pca[N:]
    else:
        Zpref, Zdisp = emb_pref, emb_disp

    # Cluster questions
    q_km = MiniBatchKMeans(
        n_clusters=k_q, random_state=random_state, batch_size=batch_size, n_init="auto"
    )
    q_labels = q_km.fit_predict(Zq)

    # Cluster answers (preferred + dispreferred jointly)
    Xa_all = np.vstack([Zpref, Zdisp])
    a_km = MiniBatchKMeans(
        n_clusters=k_ans, random_state=random_state, batch_size=batch_size, n_init="auto"
    )
    a_km.fit(Xa_all)
    labels_pref = a_km.predict(Zpref)
    labels_disp = a_km.predict(Zdisp)

    # Build sparse count matrices
    rows_per_q: list[list[int]] = [[] for _ in range(k_q)]
    cols_per_q: list[list[int]] = [[] for _ in range(k_q)]
    for r in range(N):
        q = int(q_labels[r])
        rows_per_q[q].append(int(labels_pref[r]))
        cols_per_q[q].append(int(labels_disp[r]))

    A_list: list[csr_matrix] = []
    for q in range(k_q):
        if rows_per_q[q]:
            A_q = csr_matrix(
                (np.ones(len(rows_per_q[q]), dtype=np.int32),
                 (rows_per_q[q], cols_per_q[q])),
                shape=(k_ans, k_ans),
                dtype=np.int32,
            )
        else:
            A_q = csr_matrix((k_ans, k_ans), dtype=np.int32)
        A_q.setdiag(0)
        A_q.eliminate_zeros()
        A_list.append(A_q)

    return A_list, q_labels, labels_pref, labels_disp
