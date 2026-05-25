import numpy as np
import torch
import faiss


def build_flat_index(item_embeddings: np.ndarray) -> faiss.Index:
    """Exact inner-product search (valid since embeddings are L2-normalised → cosine sim)."""
    d = item_embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(item_embeddings.astype(np.float32))
    return index


def build_ivf_index(item_embeddings: np.ndarray, n_lists: int = None, n_probe: int = 10) -> faiss.Index:
    """Approximate IVF index — much faster at catalog scale.
    FAISS requires >= 39 * n_lists training points; n_lists auto-derived if not given.
    """
    n = item_embeddings.shape[0]
    d = item_embeddings.shape[1]
    if n_lists is None:
        # sqrt heuristic; FAISS needs >= 39 * n_lists training vectors
        n_lists = max(4, min(int(n ** 0.5), n // 39))
    n_lists = min(n_lists, n // 39) if n // 39 > 0 else 4
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, n_lists, faiss.METRIC_INNER_PRODUCT)
    index.train(item_embeddings.astype(np.float32))
    index.add(item_embeddings.astype(np.float32))
    index.nprobe = min(n_probe, n_lists)
    return index


def retrieve_top_k(user_embeddings: np.ndarray, index: faiss.Index, k: int = 100):
    """Returns (distances [N,k], indices [N,k]) for each user."""
    return index.search(user_embeddings.astype(np.float32), k)


def compute_all_item_embeddings(model, item_features: dict, n_genres: int, device, batch_size=512):
    model.eval()
    item_indices = sorted(item_features.keys())
    all_embs = []

    for start in range(0, len(item_indices), batch_size):
        batch = item_indices[start: start + batch_size]
        item_idx = torch.tensor(batch, dtype=torch.long, device=device)
        genre_vecs = np.stack([item_features[i]["genre_vec"] for i in batch])
        year_norms = np.array([item_features[i]["year_norm"] for i in batch], dtype=np.float32)
        genre_vec = torch.tensor(genre_vecs, dtype=torch.float, device=device)
        year_norm = torch.tensor(year_norms, dtype=torch.float, device=device)

        with torch.no_grad():
            emb = model.get_item_embedding(item_idx, genre_vec, year_norm)
        all_embs.append(emb.cpu().numpy())

    return np.vstack(all_embs), item_indices


def compute_all_user_embeddings(model, user_features: dict, device, batch_size=512):
    model.eval()
    user_indices = sorted(user_features.keys())
    all_embs = []

    for start in range(0, len(user_indices), batch_size):
        batch = user_indices[start: start + batch_size]
        user_idx = torch.tensor(batch, dtype=torch.long, device=device)
        genders = torch.tensor([user_features[i]["gender"] for i in batch], dtype=torch.long, device=device)
        ages = torch.tensor([user_features[i]["age"] for i in batch], dtype=torch.long, device=device)
        occupations = torch.tensor([user_features[i]["occupation"] for i in batch], dtype=torch.long, device=device)

        with torch.no_grad():
            emb = model.get_user_embedding(user_idx, genders, ages, occupations)
        all_embs.append(emb.cpu().numpy())

    return np.vstack(all_embs), user_indices
