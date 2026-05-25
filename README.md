# Two-Tower Neural Recommendation System

A production-grade neural retrieval and ranking pipeline built on MovieLens 1M, implementing the exact architecture used at YouTube, Pinterest, and large-scale industrial recommendation systems.

## Results

| Metric | Retrieval Only | Retrieve + Rank | Improvement |
|--------|---------------|-----------------|-------------|
| Recall@10 | 0.0244 | 0.0451 | **+85%** |
| Recall@20 | 0.0463 | 0.0767 | **+66%** |
| Recall@50 | 0.1039 | 0.1409 | **+36%** |
| NDCG@10   | 0.0244 | 0.0513 | **+110%** |
| MRR       | 0.0645 | 0.1191 | **+85%** |

FAISS retrieval latency: **0.03ms/query** (FlatIP) → **0.006ms/query** (IVFFlat, 5x speedup).

Best validation loss: **7.4076** (0.2171 nats improvement over random baseline of log 2048 = 7.625).

---

## Architecture

### Two-Stage Pipeline

```
ALL ITEMS (3,706)
      │
      ▼  FAISS ANN (0.006 ms/query)
  TOP-100 CANDIDATES  ← Two-Tower Retrieval
      │
      ▼  MLP Scoring (~1 ms for 100 items)
  TOP-10 RESULTS      ← Ranking Stage
```

### Two-Tower Model

```
USER TOWER                          ITEM TOWER
──────────────────────────────      ──────────────────────────────────
user_id  → Embed(64)   ┐            item_id   → Embed(64)   ┐
gender   → Embed(8)    ├─► concat   genre_vec (18-d multi-hot) ├─► concat
age      → Embed(8)    │            year_norm (scalar)         │
occupation→ Embed(16) ┘            ────────────────────────────────
         (96-d input)                       (83-d input)
              │                                  │
    Linear(256)→BN→ReLU→Dropout       Linear(256)→BN→ReLU→Dropout
    Linear(128)→BN→ReLU→Dropout       Linear(128)→BN→ReLU→Dropout
    Linear(64)                         Linear(64)
    L2-normalise                       L2-normalise
         │                                  │
         └──────────── dot product ─────────┘
                    cosine similarity
```

**Total parameters:** 754,328

### Training Objective: In-Batch InfoNCE

For a batch of B = 2048 (user, item) pairs, all other items in the batch serve as negatives:

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(u_i \cdot v_i / \tau)}{\sum_{j=1}^{B} \exp(u_i \cdot v_j / \tau)}, \quad \tau = 0.07$$

Each positive gets **2,047 negatives** per step — far stronger signal than random negative sampling.

### Ranking MLP

Cross-feature MLP that scores each candidate:

```
Input: [user_emb | item_emb | user_emb ⊙ item_emb]  (192-d)
  → Linear(256) → BN → ReLU → Dropout
  → Linear(128) → BN → ReLU → Dropout
  → Linear(64)  → BN → ReLU → Dropout
  → Linear(1)  → relevance score
```

Trained on **hard negatives**: items retrieved by FAISS that the user *didn't* interact with look similar in embedding space, forcing fine-grained discrimination.

---

## Key Design Decisions

| Decision | Reason |
|----------|--------|
| **Separate towers** (not cross-encoder) | Cross-encoders can't pre-compute item embeddings → O(N) forward passes per query at inference |
| **L2-normalised embeddings** | Inner product = cosine similarity → `IndexFlatIP` gives cosine-ranked results |
| **In-batch negatives** over random | Random negatives are too easy (dissimilar items); in-batch negatives are semantically hard |
| **Hard negatives in ranker** | Retrieved-but-not-clicked items force fine-grained discrimination |
| **Element-wise cross-feature u⊙v** | Captures user–item feature interactions without explicit pairwise expansion |
| **Temporal train/val/test split** | Splits by timestamp per user — simulates real deployment (train on past, evaluate on future) |
| **Implicit feedback framing** | Discards rating values; any interaction = positive signal — mirrors YouTube/Netflix |

---

## Project Structure

```
├── src/
│   ├── data_utils.py    # Download/load ML-1M, encode features, Dataset class
│   ├── model.py         # UserTower, ItemTower, TwoTowerModel
│   ├── losses.py        # in_batch_softmax_loss (InfoNCE), hard_negative_loss
│   ├── metrics.py       # Recall@K, NDCG@K, MRR
│   ├── retrieval.py     # FAISS flat/IVF index, embedding computation
│   └── ranking.py       # RankingMLP, RankingDataset, prepare_ranking_data
│
├── notebooks/
│   ├── 01_EDA_and_Data_Preparation.ipynb     # EDA, preprocessing, temporal split
│   ├── 02_Two_Tower_Training.ipynb           # Train model, save embeddings to .npy
│   ├── 03_FAISS_Retrieval_and_Evaluation.ipynb  # FAISS index, Recall/NDCG/MRR
│   └── 04_Ranking_Layer.ipynb               # Ranking MLP, before/after comparison
│
├── data/
│   ├── ml-1m/                  # Raw dataset (auto-downloaded)
│   ├── processed/              # Parquet splits, pickled features, .npy embeddings
│   ├── checkpoints/            # two_tower_best.pt, ranker_best.pt
│   ├── training_curves.png
│   ├── retrieval_metrics.png
│   ├── ranker_training_curves.png
│   └── ranking_comparison.png
│
└── requirements.txt
```

---

## Setup and Usage

```bash
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Register Jupyter kernel
python -m ipykernel install --user --name two-tower-venv --display-name "Two Tower (venv)"

# 4. Launch Jupyter
cd notebooks
jupyter notebook
```

Run notebooks **in order**: 01 → 02 → 03 → 04.
Notebook 01 auto-downloads MovieLens 1M (~25 MB).

> **macOS note:** PyTorch (OpenMP) and FAISS (BLAS threads) conflict on macOS when loaded in the same process. The notebooks handle this by separating concerns: NB02 computes embeddings with PyTorch and saves them as `.npy` files; NB03 loads those files and uses only FAISS (no torch); NB04 uses only PyTorch (no FAISS). This separation also mirrors real production architectures where these are separate services.

---

## Dataset

**MovieLens 1M** — 1,000,209 ratings from 6,040 users on 3,706 movies.

| Feature | Encoding |
|---------|----------|
| User ID | Embedding (64-d) |
| Gender  | Embedding (8-d), 2 categories |
| Age     | Embedding (8-d), 7 buckets |
| Occupation | Embedding (16-d), 21 categories |
| Item ID | Embedding (64-d) |
| Genres  | Multi-hot vector (18-d) |
| Release year | Normalised scalar |

**Split:** Temporal per-user — last 10% of each user's interactions go to test, next 10% to val, rest to train.

---

## Training Details

| Hyperparameter | Value |
|----------------|-------|
| Embedding dim  | 64 |
| Hidden dims    | [256, 128] |
| Output dim     | 64 |
| Batch size     | 2048 |
| Temperature τ  | 0.07 |
| Optimizer      | AdamW (lr=3e-4, wd=1e-4) |
| LR schedule    | Warmup (3 ep) + CosineAnnealing |
| Epochs         | 50 |
| Negatives/positive | 2,047 (in-batch) + hard negatives every 5 epochs |
| Hard neg mining | numpy matmul on full item catalog (~0.4s per pass) |
