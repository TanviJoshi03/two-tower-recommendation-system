import numpy as np


def recall_at_k(recommended, relevant, k):
    recommended_k = set(recommended[:k])
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(recommended_k & relevant_set) / len(relevant_set)


def ndcg_at_k(recommended, relevant, k):
    relevant_set = set(relevant)
    dcg = sum(
        1.0 / np.log2(i + 2)
        for i, item in enumerate(recommended[:k])
        if item in relevant_set
    )
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_set), k)))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(recommended, relevant):
    relevant_set = set(relevant)
    for i, item in enumerate(recommended):
        if item in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_recommendations(user_recommendations, user_relevant_items, k_values=(10, 20, 50)):
    """
    Args:
        user_recommendations: {user_idx: [ranked item_idxs]}
        user_relevant_items:  {user_idx: [relevant item_idxs]}
    Returns:
        dict of metric -> float
    """
    results = {}
    all_mrrs = []

    for k in k_values:
        recalls, ndcgs = [], []
        for uid, recs in user_recommendations.items():
            relevant = user_relevant_items.get(uid, [])
            if not relevant:
                continue
            recalls.append(recall_at_k(recs, relevant, k))
            ndcgs.append(ndcg_at_k(recs, relevant, k))
        results[f"Recall@{k}"] = float(np.mean(recalls)) if recalls else 0.0
        results[f"NDCG@{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0

    for uid, recs in user_recommendations.items():
        relevant = user_relevant_items.get(uid, [])
        if relevant:
            all_mrrs.append(mrr(recs, relevant))
    results["MRR"] = float(np.mean(all_mrrs)) if all_mrrs else 0.0

    return results
