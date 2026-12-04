"""
Step 2 — BIC-guided clustering and count matrix construction.

Loads cached embeddings, runs BIC selection for the number of answer clusters
and a fixed number of question clusters, builds one sparse count matrix per
question cluster, and saves everything to disk.

Usage
-----
    python scripts/02_cluster.py [--emb_dir data/embeddings] [--out_dir data/matrices]
"""

import argparse
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from bt_rlhf.clustering import select_k_by_bic, build_count_matrices
from bt_rlhf.plots import plot_bic_curves


# Paper hyper-parameters
K_Q = 5
K_ANS_CANDIDATES = [100, 200, 400, 600, 800]
PCA_Q = 256
PCA_A = 256


def main():
    parser = argparse.ArgumentParser(description="Cluster and build count matrices")
    parser.add_argument("--emb_dir", default="data/embeddings")
    parser.add_argument("--out_dir", default="data/matrices")
    parser.add_argument("--k_q", type=int, default=K_Q,
                        help="Number of question clusters (paper: 5)")
    parser.add_argument("--bic_candidates", nargs="+", type=int,
                        default=K_ANS_CANDIDATES,
                        help="Answer cluster counts to evaluate with BIC")
    parser.add_argument("--pca_q", type=int, default=PCA_Q)
    parser.add_argument("--pca_a", type=int, default=PCA_A)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading embeddings...")
    emb_q    = np.load(emb_dir / "emb_q.npy",    mmap_mode="r")
    emb_pref = np.load(emb_dir / "emb_pref.npy", mmap_mode="r")
    emb_disp = np.load(emb_dir / "emb_disp.npy", mmap_mode="r")
    print(f"  Shapes: q={emb_q.shape}, pref={emb_pref.shape}, disp={emb_disp.shape}")

    # BIC to select k_ans
    print("\nRunning BIC for answer cluster count...")
    Xa = np.vstack([emb_pref, emb_disp])
    best_k_ans, sse_a, bic_a = select_k_by_bic(
        Xa, args.bic_candidates, random_state=args.seed, verbose=True
    )
    print(f"  Best k_ans = {best_k_ans}")

    print("\nRunning BIC for question cluster count (informational)...")
    k_q_candidates = [2, 3, 5, 8, 12, 20]
    _, sse_q, bic_q = select_k_by_bic(
        emb_q, k_q_candidates, random_state=args.seed, verbose=True
    )

    # Save BIC plot
    bic_fig_path = out_dir / "bic_curves.png"
    plot_bic_curves(k_q_candidates, bic_q, args.bic_candidates, bic_a,
                    save_path=bic_fig_path)
    plt.close("all")
    print(f"  BIC figure saved to {bic_fig_path}")

    # Build count matrices with paper's settings
    print(f"\nBuilding count matrices (k_q={args.k_q}, k_ans={best_k_ans})...")
    A_list, q_labels, labels_pref, labels_disp = build_count_matrices(
        emb_q=emb_q,
        emb_pref=emb_pref,
        emb_disp=emb_disp,
        k_q=args.k_q,
        k_ans=best_k_ans,
        pca_q=args.pca_q,
        pca_a=args.pca_a,
        random_state=args.seed,
    )
    print(f"  Built {len(A_list)} matrices of shape {A_list[0].shape}")
    for b, A in enumerate(A_list):
        density = A.nnz / (A.shape[0] * A.shape[1])
        print(f"  A_list[{b}]: nnz={A.nnz}, density={density:.6f}")

    # Save
    matrices_path = out_dir / "count_matrices.pkl"
    with open(matrices_path, "wb") as f:
        pickle.dump(
            {
                "A_list": A_list,
                "q_labels": q_labels,
                "labels_pref": labels_pref,
                "labels_disp": labels_disp,
                "k_q": args.k_q,
                "k_ans": best_k_ans,
            },
            f,
        )
    print(f"\nSaved count matrices to {matrices_path}")
    print("Done.")


if __name__ == "__main__":
    main()
