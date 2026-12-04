"""
Step 1 — Compute and cache sentence embeddings.

Loads the OpenAI/WebGPT comparisons dataset (human judgements only),
encodes questions, preferred answers, and dispreferred answers with
BAAI/bge-large-en-v1.5, and saves the three embedding arrays to disk.

Usage
-----
    python scripts/01_embed.py [--out_dir data/embeddings]
"""

import argparse
import numpy as np
from pathlib import Path

from bt_rlhf.data import load_webgpt_comparisons
from bt_rlhf.embeddings import embed_texts


def main():
    parser = argparse.ArgumentParser(description="Compute sentence embeddings")
    parser.add_argument("--out_dir", default="data/embeddings",
                        help="Directory to save .npy embedding files")
    parser.add_argument("--model", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = load_webgpt_comparisons(human_only=True)
    print(f"  {len(df)} human-annotated comparisons")

    texts = {
        "q":    df["question"].fillna("").tolist(),
        "pref": df["preferred"].fillna("").tolist(),
        "disp": df["dispreferred"].fillna("").tolist(),
    }

    for key, lst in texts.items():
        out_path = out_dir / f"emb_{key}.npy"
        if out_path.exists():
            print(f"  {out_path} already exists, skipping")
            continue
        print(f"Embedding {key} ({len(lst)} texts)...")
        emb = embed_texts(lst, model_name=args.model, batch_size=args.batch_size)
        np.save(out_path, emb)
        print(f"  Saved {emb.shape} -> {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
