"""Compute BAAI/bge-large-en-v1.5 sentence embeddings."""

from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def embed_texts(
    texts: list[str],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 64,
    device: str | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Encode a list of strings with a SentenceTransformer model.

    Parameters
    ----------
    texts      : list of strings
    model_name : HuggingFace model ID (default: BAAI/bge-large-en-v1.5, 1024-d)
    batch_size : encoding batch size
    device     : 'cuda', 'mps', or 'cpu'; auto-detected if None
    normalize  : L2-normalize embeddings (matches paper setup)

    Returns
    -------
    (N, D) float32 array
    """
    if device is None:
        device = _get_device()
    model = SentenceTransformer(model_name, device=device)
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=True,
    )
