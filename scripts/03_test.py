"""
Step 3 — Parametric bootstrap hypothesis test for the Bradley-Terry model.

Loads the count matrices built in Step 2 and runs the parametric bootstrap
test on each question-cluster matrix using the global residual (score_resid_rms)
and triangle curl (curl_rms) statistics derived from Hodge theory.

Results are printed to stdout and saved as JSON.  Bootstrap null-distribution
histograms are saved as PNG files.

Usage
-----
    python scripts/03_test.py [--matrices data/matrices/count_matrices.pkl]
                              [--q_idx 0]
                              [--B 100] [--seed 0] [--out_dir results]
"""

import argparse
import json
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from bt_rlhf.bootstrap import parametric_bootstrap_test
from bt_rlhf.plots import plot_sparsity, plot_bootstrap


def main():
    parser = argparse.ArgumentParser(
        description="Parametric bootstrap BT hypothesis test"
    )
    parser.add_argument("--matrices", default="data/matrices/count_matrices.pkl")
    parser.add_argument("--q_idx", type=int, default=0,
                        help="Which question-cluster matrix to test (paper: 0)")
    parser.add_argument("--all", action="store_true",
                        help="Run the test on all question-cluster matrices")
    parser.add_argument("--B", type=int, default=100,
                        help="Number of bootstrap replicates (paper: 100)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eps", type=float, default=0.5,
                        help="Laplace smoothing for log-odds (paper: 0.5)")
    parser.add_argument("--max_triangles", type=int, default=20_000)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading matrices from {args.matrices}...")
    with open(args.matrices, "rb") as f:
        data = pickle.load(f)
    A_list = data["A_list"]
    print(f"  {len(A_list)} question-cluster matrices")

    indices = list(range(len(A_list))) if args.all else [args.q_idx]

    all_results = {}
    for q_idx in indices:
        A = A_list[q_idx]
        print(f"\n{'='*60}")
        print(f"Question cluster {q_idx}  (nnz={A.nnz})")
        print(f"{'='*60}")

        # Sparsity figure
        plot_sparsity(
            A,
            title=f"Sparsity pattern — question cluster {q_idx}",
            save_path=out_dir / f"sparsity_q{q_idx}.png",
        )
        plt.close("all")

        print(f"Running bootstrap test (B={args.B}, seed={args.seed})...")
        result = parametric_bootstrap_test(
            A,
            B=args.B,
            seed=args.seed,
            eps=args.eps,
            max_triangles=args.max_triangles,
            verbose=True,
        )

        print("\n" + result.summary())

        # Bootstrap histogram figures
        plot_bootstrap(result, save_path=out_dir / f"bootstrap_q{q_idx}.png")
        plt.close("all")

        # Collect JSON-serialisable results
        all_results[f"q{q_idx}"] = {
            "lcc_size": result.lcc_size,
            "statistics": {
                name: {
                    "obs": r.obs,
                    "pval_right": r.pval_right,
                    "boot_mean": r.boot_mean,
                    "boot_std": r.boot_std,
                    "n_eff": r.n_eff,
                }
                for name, r in result.results.items()
            },
        }

    results_path = out_dir / "bootstrap_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Decision summary
    print("\nDecision summary (alpha = 0.05)")
    print("-" * 50)
    for key, res in all_results.items():
        for stat, vals in res["statistics"].items():
            pval = vals["pval_right"]
            decision = "REJECT H0" if (np.isfinite(pval) and pval < 0.05) else "fail to reject"
            print(f"  {key} / {stat}: p={pval:.4f}  -> {decision}")


if __name__ == "__main__":
    main()
