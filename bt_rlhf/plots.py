"""Figures from the paper (all functions save to disk and/or display inline)."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_pca_variance(
    ev_dict: dict[str, np.ndarray],
    save_path: str | Path | None = None,
) -> None:
    """
    Cumulative explained-variance curves (Figure 1a style).

    Parameters
    ----------
    ev_dict   : {'Question': ev_q, 'Preferred': ev_pref, 'Dispreferred': ev_disp}
                where each value is an array of per-component explained variance ratios
    save_path : if given, save the figure there
    """
    fig, ax = plt.subplots()
    alphas = [0.9, 0.65, 0.4]
    for (label, ev), a in zip(ev_dict.items(), alphas):
        ax.plot(np.cumsum(ev), marker="o", markersize=2, label=label, alpha=a)
    ax.set_xlabel("# Principal Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("PCA Cumulative Explained Variance")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()


def plot_bic_curves(
    k_values_q: list[int],
    bic_q: np.ndarray,
    k_values_a: list[int],
    bic_a: np.ndarray,
    save_path: str | Path | None = None,
) -> None:
    """
    BIC selection curves for question and answer clusters (Figure 1b,c).

    Parameters
    ----------
    k_values_q : k values tested for question clusters
    bic_q      : corresponding BIC values
    k_values_a : k values tested for answer clusters
    bic_a      : corresponding BIC values
    save_path  : if given, save the figure there
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(k_values_q, bic_q, marker="o")
    axes[0].set_title("BIC — Questions")
    axes[0].set_xlabel("k_q")
    axes[0].set_ylabel("BIC")
    axes[0].grid(True)

    axes[1].plot(k_values_a, bic_a, marker="o")
    best_k = k_values_a[int(np.argmin(bic_a))]
    axes[1].axvline(best_k, linestyle="--", color="red", label=f"best k={best_k}")
    axes[1].set_title("BIC — Answers")
    axes[1].set_xlabel("k_ans")
    axes[1].set_ylabel("BIC")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()


def plot_sparsity(
    A,
    title: str = "Sparsity pattern",
    save_path: str | Path | None = None,
) -> None:
    """
    Spy plot of a count matrix (Figure 2a).

    Parameters
    ----------
    A         : sparse or dense count matrix
    title     : figure title
    save_path : if given, save the figure there
    """
    fig, ax = plt.subplots()
    ax.spy(A, markersize=1)
    ax.set_title(title)
    ax.set_xlabel("j (dispreferred answer cluster)")
    ax.set_ylabel("i (preferred answer cluster)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()


def plot_bootstrap(
    result,
    save_path: str | Path | None = None,
) -> None:
    """
    Bootstrap null distributions with observed value (Figure 2b,c).

    Parameters
    ----------
    result    : TestResult from parametric_bootstrap_test()
    save_path : base path; '_<stat_name>.pdf' is appended for each statistic
    """
    stat_labels = {
        "score_resid_rms": "Global residual (score_resid_rms)",
        "curl_rms": "Triangle curl (curl_rms)",
    }
    for name, r in result.results.items():
        if not np.isfinite(r.obs):
            continue
        fig, ax = plt.subplots()
        ax.hist(r.boot_samples, bins=30, edgecolor="white")
        ax.axvline(r.obs, linestyle="--", color="red",
                   label=f"obs={r.obs:.4f}")
        ax.set_title(
            f"Bootstrap null: {stat_labels.get(name, name)}\n"
            f"obs={r.obs:.4f}  p_right={r.pval_right:.4f}"
        )
        ax.set_xlabel(name)
        ax.set_ylabel("Count")
        ax.legend()
        fig.tight_layout()
        if save_path:
            sp = Path(save_path)
            fig.savefig(sp.parent / f"{sp.stem}_{name}{sp.suffix}", dpi=150)
        plt.show()
