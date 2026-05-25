import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class RankingMLP(nn.Module):
    """
    Point-wise reranker for the second stage of retrieve-then-rank.
    Input features: [user_emb | item_emb | user_emb ⊙ item_emb]
    The element-wise product captures cross-feature interactions cheaply.
    """

    def __init__(self, embedding_dim=64, hidden_dims=(256, 128, 64), dropout=0.2):
        super().__init__()
        input_dim = embedding_dim * 3
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(input_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            input_dim = h
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, user_emb, item_emb):
        cross = user_emb * item_emb
        x = torch.cat([user_emb, item_emb, cross], dim=-1)
        return self.mlp(x).squeeze(-1)


class RankingDataset(Dataset):
    def __init__(self, user_embs, item_embs, labels):
        self.user_embs = torch.tensor(user_embs, dtype=torch.float)
        self.item_embs = torch.tensor(item_embs, dtype=torch.float)
        self.labels = torch.tensor(labels, dtype=torch.float)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.user_embs[idx], self.item_embs[idx], self.labels[idx]


def prepare_ranking_data(
    user_emb_map: dict,
    item_emb_map: dict,
    train_interactions,
    retrieved_candidates_per_user: dict,
    neg_per_pos: int = 4,
):
    """
    Build (user_emb, item_emb, label) triples for ranking training.
    Positives: items the user interacted with that were retrieved.
    Negatives: retrieved items not interacted with (hard negatives).
    """
    user_positives = train_interactions.groupby("user_idx")["item_idx"].apply(set).to_dict()
    user_embs, item_embs, labels = [], [], []

    for uid, candidates in retrieved_candidates_per_user.items():
        if uid not in user_emb_map:
            continue
        u_emb = user_emb_map[uid]
        positives = user_positives.get(uid, set())

        pos_candidates = [i for i in candidates if i in positives and i in item_emb_map]
        neg_candidates = [i for i in candidates if i not in positives and i in item_emb_map]

        for item_idx in pos_candidates:
            user_embs.append(u_emb)
            item_embs.append(item_emb_map[item_idx])
            labels.append(1.0)

        for item_idx in neg_candidates[: neg_per_pos * max(len(pos_candidates), 1)]:
            user_embs.append(u_emb)
            item_embs.append(item_emb_map[item_idx])
            labels.append(0.0)

    return np.array(user_embs), np.array(item_embs), np.array(labels)
