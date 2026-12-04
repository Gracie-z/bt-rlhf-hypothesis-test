"""
bt_rlhf: Hypothesis testing for the Bradley-Terry model on RLHF preference data.

Modules
-------
data        : load and preprocess the OpenAI/WebGPT comparisons dataset
embeddings  : compute BAAI/bge-large-en-v1.5 sentence embeddings
clustering  : BIC-guided k-means; build per-question-cluster count matrices
bt          : spectral BT score estimation (RankCentrality) and simulation
statistics  : Hodge-theory test statistics (global residual, triangle curl)
bootstrap   : parametric bootstrap hypothesis test
plots       : figures from the paper
"""
