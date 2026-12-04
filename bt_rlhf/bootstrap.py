"""
Parametric bootstrap test for the Bradley-Terry model.

Procedure (Efron 1992; Davison & Hinkley 1997)
------------------------------------------------
1. Estimate BT scores alpha_hat from the observed count matrix A under H_0.
2. Draw B synthetic count matrices W^(b) from BT(alpha_hat) with the same
   comparison totals K = A + A.T.
3. For each replicate compute T^(b) (global residual and curl statistics).
4. Estimate the one-sided right p-value:
       p_hat = (1 + #{b : T^(b) >= T_obs}) / (B + 1)
   Under H_0, both statistics should be near 0, so large observed values
   are evidence against H_0.

Reference: Makur & Singh (2025) for the testing framework; Jiang et al. (2011)
for the Hodge-theory statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from numpy.random import default_rng
from scipy.sparse import csr_matrix

from .bt import spectral_bt_scores, simulate_bt_counts, alpha_from_pi
from .statistics import score_resid_rms, triangle_curl_rms


@dataclass
class BootstrapResult:
    """Results for a single test statistic."""
    name: str
    obs: float
    pval_right: float          # one-sided right p-value (eq. 3 in paper)
    boot_mean: float
    boot_std: float
    boot_samples: np.ndarray   # (B,) bootstrap draws (finite only)
    n_eff: int                 # number of finite bootstrap replicates


@dataclass
class TestResult:
    """Full result of the parametric bootstrap test on one count matrix."""
    lcc_size: int
    alpha_hat: np.ndarray
    results: dict[str, BootstrapResult] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"LCC size: {self.lcc_size}"]
        for name, r in self.results.items():
            lines.append(
                f"  {name}: obs={r.obs:.4f}  p_right={r.pval_right:.4f}"
                f"  (boot mean={r.boot_mean:.4f}, std={r.boot_std:.4f},"
                f" n_eff={r.n_eff})"
            )
        return "\n".join(lines)


def parametric_bootstrap_test(
    A: csr_matrix,
    B: int = 100,
    seed: int = 0,
    eps: float = 0.5,
    max_triangles: int | None = 20_000,
    verbose: bool = False,
) -> TestResult:
    """
    Parametric bootstrap test of H_0: A ~ Bradley-Terry model.

    Parameters
    ----------
    A             : (K, K) sparse count matrix; A[i,j] = # times i beat j
    B             : number of bootstrap replicates (paper: 100)
    seed          : RNG seed for reproducibility
    eps           : Laplace smoothing for log-odds (paper: 0.5)
    max_triangles : subsample cap for triangle_curl_rms (paper: 20 000)
    verbose       : print progress

    Returns
    -------
    TestResult with per-statistic BootstrapResult entries
    """
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    A = A.copy()
    A.setdiag(0)
    A.eliminate_zeros()

    # Step 1: estimate alpha_hat on the LCC
    alpha_hat, pi, nodes, d_max, edges = spectral_bt_scores(A)
    Ac = A[nodes][:, nodes].tocsr()
    K_mat = (Ac + Ac.T).toarray()  # comparison totals on LCC
    Kc = len(nodes)

    # Step 2: observed statistics
    obs_global = score_resid_rms(Ac, alpha_hat, eps=eps)
    obs_curl = triangle_curl_rms(Ac.toarray(), eps=eps, max_triangles=max_triangles)
    T_obs = {"score_resid_rms": obs_global, "curl_rms": obs_curl}

    # Step 3: bootstrap draws
    rng = default_rng(seed)
    boot: dict[str, list[float]] = {"score_resid_rms": [], "curl_rms": []}

    for b in range(B):
        if verbose and (b + 1) % 10 == 0:
            print(f"  Bootstrap replicate {b+1}/{B}")
        Wb = simulate_bt_counts(K_mat, alpha_hat, rng=rng)
        Ab = csr_matrix(Wb)

        # Use the same alpha_hat (fixed under H_0) but restrict to LCC of Ab
        _, _, nodes_b, _, _ = spectral_bt_scores(Ab)
        alpha_b = alpha_hat[nodes_b]   # project to bootstrap LCC
        Ab_lcc = Ab[nodes_b][:, nodes_b].tocsr()

        boot["score_resid_rms"].append(score_resid_rms(Ab_lcc, alpha_b, eps=eps))
        boot["curl_rms"].append(
            triangle_curl_rms(Ab_lcc.toarray(), eps=eps, max_triangles=max_triangles)
        )

    # Step 4: p-values (eq. 3)
    results: dict[str, BootstrapResult] = {}
    for name in ("score_resid_rms", "curl_rms"):
        T_b = np.asarray(boot[name], float)
        T_b_fin = T_b[np.isfinite(T_b)]
        n_eff = int(T_b_fin.size)
        T_o = float(T_obs[name])

        if not np.isfinite(T_o) or n_eff == 0:
            results[name] = BootstrapResult(
                name=name, obs=T_o, pval_right=np.nan,
                boot_mean=np.nan, boot_std=np.nan,
                boot_samples=T_b_fin, n_eff=n_eff,
            )
        else:
            p_right = (1.0 + np.sum(T_b_fin >= T_o)) / (n_eff + 1.0)
            results[name] = BootstrapResult(
                name=name,
                obs=T_o,
                pval_right=float(p_right),
                boot_mean=float(T_b_fin.mean()),
                boot_std=float(T_b_fin.std(ddof=1)) if n_eff > 1 else 0.0,
                boot_samples=T_b_fin,
                n_eff=n_eff,
            )

    return TestResult(lcc_size=Kc, alpha_hat=alpha_hat, results=results)
