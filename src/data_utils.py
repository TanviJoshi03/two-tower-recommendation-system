import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset

MOVIELENS_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_movielens_1m(data_dir="data/"):
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "ml-1m.zip")
    if not os.path.exists(os.path.join(data_dir, "ml-1m")):
        print("Downloading MovieLens 1M...")
        urllib.request.urlretrieve(MOVIELENS_1M_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(data_dir)
        print("Done.")
    return os.path.join(data_dir, "ml-1m")


def load_movielens_1m(data_dir="data/"):
    ml_dir = download_movielens_1m(data_dir)

    ratings = pd.read_csv(
        os.path.join(ml_dir, "ratings.dat"),
        sep="::", names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python",
    )
    users = pd.read_csv(
        os.path.join(ml_dir, "users.dat"),
        sep="::", names=["user_id", "gender", "age", "occupation", "zip_code"],
        engine="python",
    )
    movies = pd.read_csv(
        os.path.join(ml_dir, "movies.dat"),
        sep="::", names=["movie_id", "title", "genres"],
        engine="python", encoding="latin-1",
    )
    return ratings, users, movies


def preprocess_data(ratings, users, movies):
    # Extract release year from title
    movies = movies.copy()
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)").astype(float)
    movies["year"] = movies["year"].fillna(movies["year"].median())
    year_min, year_max = movies["year"].min(), movies["year"].max()
    movies["year_norm"] = (movies["year"] - year_min) / (year_max - year_min)

    # Genre multi-hot encoding
    all_genres = sorted({g for genres in movies["genres"] for g in genres.split("|")})
    genre_to_idx = {g: i for i, g in enumerate(all_genres)}
    n_genres = len(all_genres)

    def genre_vector(genres_str):
        vec = np.zeros(n_genres, dtype=np.float32)
        for g in genres_str.split("|"):
            if g in genre_to_idx:
                vec[genre_to_idx[g]] = 1.0
        return vec

    movies["genre_vec"] = movies["genres"].apply(genre_vector)

    # User feature encoding
    users = users.copy()
    users["gender_enc"] = users["gender"].map({"M": 0, "F": 1})
    age_values = sorted(users["age"].unique())
    users["age_enc"] = users["age"].map({a: i for i, a in enumerate(age_values)})
    users["occupation_enc"] = users["occupation"]  # already 0-20

    # Re-index user_id and movie_id to contiguous 0-based indices
    user_enc = LabelEncoder()
    item_enc = LabelEncoder()
    ratings = ratings.copy()
    ratings["user_idx"] = user_enc.fit_transform(ratings["user_id"])
    ratings["item_idx"] = item_enc.fit_transform(ratings["movie_id"])

    # Only keep users/movies that appear in ratings
    valid_user_ids = set(user_enc.classes_)
    valid_movie_ids = set(item_enc.classes_)
    users = users[users["user_id"].isin(valid_user_ids)].copy()
    movies = movies[movies["movie_id"].isin(valid_movie_ids)].copy()
    users["user_idx"] = user_enc.transform(users["user_id"])
    movies["item_idx"] = item_enc.transform(movies["movie_id"])

    n_users = len(user_enc.classes_)
    n_items = len(item_enc.classes_)
    n_genders = 2
    n_ages = len(age_values)
    n_occupations = 21

    meta = dict(
        n_users=n_users, n_items=n_items, n_genres=n_genres,
        n_genders=n_genders, n_ages=n_ages, n_occupations=n_occupations,
        all_genres=all_genres,
    )
    return ratings, users, movies, user_enc, item_enc, meta


def temporal_train_val_test_split(ratings, val_ratio=0.1, test_ratio=0.1):
    """Per-user temporal split: last interactions go to val/test."""
    ratings = ratings.sort_values("timestamp")
    train_list, val_list, test_list = [], [], []

    for _, group in ratings.groupby("user_idx"):
        n = len(group)
        if n < 5:
            train_list.append(group)
            continue
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        split1 = n - n_val - n_test
        split2 = n - n_test
        train_list.append(group.iloc[:split1])
        val_list.append(group.iloc[split1:split2])
        test_list.append(group.iloc[split2:])

    train = pd.concat(train_list).reset_index(drop=True)
    val = pd.concat(val_list).reset_index(drop=True)
    test = pd.concat(test_list).reset_index(drop=True)
    return train, val, test


def build_feature_dicts(users, movies):
    user_features = {
        int(r["user_idx"]): {
            "gender": int(r["gender_enc"]),
            "age": int(r["age_enc"]),
            "occupation": int(r["occupation_enc"]),
        }
        for _, r in users.iterrows()
    }
    item_features = {
        int(r["item_idx"]): {
            "genre_vec": r["genre_vec"],
            "year_norm": float(r["year_norm"]),
        }
        for _, r in movies.iterrows()
    }
    return user_features, item_features


class ImplicitFeedbackDataset(Dataset):
    def __init__(self, interactions_df, user_features, item_features, n_genres):
        self.interactions = interactions_df.reset_index(drop=True)
        self.user_features = user_features
        self.item_features = item_features
        self.n_genres = n_genres
        self._zero_genre = np.zeros(n_genres, dtype=np.float32)

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        row = self.interactions.iloc[idx]
        user_idx = int(row["user_idx"])
        item_idx = int(row["item_idx"])

        uf = self.user_features.get(user_idx, {"gender": 0, "age": 0, "occupation": 0})
        itf = self.item_features.get(item_idx, {"genre_vec": self._zero_genre, "year_norm": 0.5})

        return {
            "user_idx": torch.tensor(user_idx, dtype=torch.long),
            "gender": torch.tensor(uf["gender"], dtype=torch.long),
            "age": torch.tensor(uf["age"], dtype=torch.long),
            "occupation": torch.tensor(uf["occupation"], dtype=torch.long),
            "item_idx": torch.tensor(item_idx, dtype=torch.long),
            "genre_vec": torch.tensor(itf["genre_vec"], dtype=torch.float),
            "year_norm": torch.tensor(itf["year_norm"], dtype=torch.float),
        }
