import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(input_dim, hidden_dims, output_dim, dropout):
    layers = []
    for h in hidden_dims:
        layers += [nn.Linear(input_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        input_dim = h
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class UserTower(nn.Module):
    def __init__(self, n_users, n_genders, n_ages, n_occupations,
                 embed_dim=64, hidden_dims=(256, 128), output_dim=64, dropout=0.2):
        super().__init__()
        self.user_embed = nn.Embedding(n_users, embed_dim)
        self.gender_embed = nn.Embedding(n_genders, 8)
        self.age_embed = nn.Embedding(n_ages, 8)
        self.occupation_embed = nn.Embedding(n_occupations, 16)
        input_dim = embed_dim + 8 + 8 + 16
        self.mlp = _mlp(input_dim, list(hidden_dims), output_dim, dropout)

    def forward(self, user_idx, gender, age, occupation):
        x = torch.cat([
            self.user_embed(user_idx),
            self.gender_embed(gender),
            self.age_embed(age),
            self.occupation_embed(occupation),
        ], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


class ItemTower(nn.Module):
    def __init__(self, n_items, n_genres,
                 embed_dim=64, hidden_dims=(256, 128), output_dim=64, dropout=0.2):
        super().__init__()
        self.item_embed = nn.Embedding(n_items, embed_dim)
        input_dim = embed_dim + n_genres + 1  # item embed + genre multi-hot + year scalar
        self.mlp = _mlp(input_dim, list(hidden_dims), output_dim, dropout)

    def forward(self, item_idx, genre_vec, year_norm):
        x = torch.cat([
            self.item_embed(item_idx),
            genre_vec,
            year_norm.unsqueeze(-1),
        ], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


class TwoTowerModel(nn.Module):
    """
    Two-tower retrieval model.
    Both towers output L2-normalized embeddings so cosine similarity = dot product.
    """

    def __init__(self, n_users, n_items, n_genres,
                 n_genders=2, n_ages=7, n_occupations=21,
                 embed_dim=64, hidden_dims=(256, 128), output_dim=64,
                 dropout=0.2, temperature=0.07):
        super().__init__()
        self.user_tower = UserTower(
            n_users, n_genders, n_ages, n_occupations,
            embed_dim, hidden_dims, output_dim, dropout,
        )
        self.item_tower = ItemTower(
            n_items, n_genres, embed_dim, hidden_dims, output_dim, dropout,
        )
        self.temperature = temperature

    def forward(self, user_idx, gender, age, occupation, item_idx, genre_vec, year_norm):
        user_emb = self.user_tower(user_idx, gender, age, occupation)
        item_emb = self.item_tower(item_idx, genre_vec, year_norm)
        return user_emb, item_emb

    def get_user_embedding(self, user_idx, gender, age, occupation):
        return self.user_tower(user_idx, gender, age, occupation)

    def get_item_embedding(self, item_idx, genre_vec, year_norm):
        return self.item_tower(item_idx, genre_vec, year_norm)
