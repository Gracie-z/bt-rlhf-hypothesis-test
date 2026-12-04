# Is Bradley-Terry a Good Fit for Alignment?

A hypothesis-testing framework that rigorously evaluates whether human
preference data used in RLHF actually follows the Bradley-Terry (BT)
distribution — the statistical assumption underlying virtually every reward
model trained with RLHF today.

---

## Motivation

Reinforcement Learning from Human Feedback (RLHF) trains reward models under
the Bradley-Terry assumption: that each response has a latent quality score,
and the probability of preferring response A over response B depends only on
the difference in those scores.  This assumption is almost never validated
against real human data.  If human preferences are intransitive or otherwise
violate BT, the resulting reward models are fundamentally misspecified.

This project fills that gap by applying a **parametric bootstrap test** with
**Hodge-theory test statistics** to the OpenAI/WebGPT comparisons dataset.

---

## Method Overview

### 1. Data
We use the [OpenAI/WebGPT Comparisons](https://huggingface.co/datasets/openai/webgpt_comparisons)
dataset, retaining only human-annotated pairwise comparisons (~19k rows after
filtering).

### 2. Embedding and Clustering
Each question and its two candidate answers are encoded with
**BAAI/bge-large-en-v1.5** (1024-d sentence embeddings).  We then:

- Apply PCA to 256 dimensions.
- Use **BIC-guided MiniBatchKMeans** to select the number of answer clusters
  (`k_ans = 400`, chosen from {100, 200, 400, 600, 800}) and fix
  `k_q = 5` question clusters.

For each question cluster `b`, we build a sparse `k_ans × k_ans` count matrix
`A^(b)` where `A^(b)[i, j]` counts how many times answer cluster `i` was
preferred over answer cluster `j`.

### 3. BT Score Estimation (RankCentrality)
BT scores are estimated via the **spectral RankCentrality** algorithm
(Negahban et al., 2012).  A canonical lazy Markov chain is built on the
Largest Connected Component (LCC) of the comparison graph, and the **stationary
distribution** is taken as the BT score estimate — no MLE required.

Transition probability from `i` to `j`:
```
P[i, j] = A[j, i] / (A[i, j] + A[j, i])
```

### 4. Test Statistics (Hodge Theory)
Two statistics measure deviations from the BT structure (Jiang et al., 2011):

**Global residual** (`score_resid_rms`): weighted RMS of pairwise residuals
```
r_ij = (β_i − β_j) − Y_ij
```
where `β = log(α̂)` and `Y_ij = log((A[i,j] + ε) / (A[j,i] + ε))`.
Small values indicate the data is well-explained by a single BT score vector.

**Triangle curl** (`curl_rms`): RMS of curl values over all triangles
```
curl_ijk = Y_ij + Y_jk + Y_ki
```
Under BT, log-odds are additive so every triangle curl is exactly 0.  Large
values indicate non-transitivity.

### 5. Parametric Bootstrap
To obtain valid p-values without asymptotic assumptions:

1. Estimate `α̂` from the observed data under H₀ (BT model).
2. Draw `B = 100` synthetic count matrices from `BT(α̂)` with the same
   comparison totals.
3. Compute each statistic on every replicate to approximate the null
   distribution.
4. One-sided right p-value:  `p̂ = (1 + #{b : T^(b) ≥ T_obs}) / (B + 1)`

### 6. Results
On the first question-cluster count matrix (`B = 100`, `ε = 0.5`):

| Statistic | Observed | p-value | Decision (α=0.05) |
|-----------|----------|---------|-------------------|
| `curl_rms` | 1.805 | 0.347 | Fail to reject H₀ |
| `score_resid_rms` | 6.186 | 0.030 | **Reject H₀** |

We can reject **global** consistency but not **local** consistency.  This is
consistent with Jiang et al. (2011): on an incomplete comparison graph,
being curl-free on every triangle is not sufficient to guarantee that the flow
is a gradient flow (globally consistent).

---

## Repository Structure

```
bt_rlhf/          Main Python package
  data.py         Load/preprocess OpenAI/WebGPT comparisons dataset
  embeddings.py   BAAI/bge-large-en-v1.5 sentence embedding
  clustering.py   BIC-guided k-means + count matrix construction
  bt.py           Spectral BT score estimation (RankCentrality) + simulation
  statistics.py   Hodge-theory test statistics (global residual, curl)
  bootstrap.py    Parametric bootstrap hypothesis test
  plots.py        Figures (PCA variance, BIC curves, sparsity, histograms)

scripts/
  01_embed.py     Compute and cache sentence embeddings → data/embeddings/
  02_cluster.py   BIC selection + count matrices      → data/matrices/
  03_test.py      Run bootstrap test + save results   → results/
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Compute embeddings  (~20–40 min on CPU, much faster on GPU)
python scripts/01_embed.py

# 3. BIC-guided clustering + count matrices  (~5 min)
python scripts/02_cluster.py

# 4. Parametric bootstrap test  (~10 min for B=100)
python scripts/03_test.py --B 100

# To test all 5 question-cluster matrices:
python scripts/03_test.py --B 100 --all
```

All intermediate files are saved under `data/` and results under `results/`.
Large `.npy` and `.pkl` files are excluded from git (see `.gitignore`).

---

## References

- Bradley & Terry (1952). *Rank analysis of incomplete block designs.*
- Negahban, Oh & Shah (2012). *Iterative ranking from pair-wise comparisons.* NeurIPS.
- Jiang, Lim, Yao & Ye (2011). *Statistical ranking and combinatorial Hodge theory.* Mathematical Programming.
- Makur & Singh (2025). *Minimax hypothesis testing for the Bradley-Terry-Luce model.* IEEE Trans. Information Theory.
- Efron (1992). *Bootstrap methods: another look at the jackknife.*
- Davison & Hinkley (1997). *Bootstrap methods and their application.*
