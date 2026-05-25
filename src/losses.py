import torch
import torch.nn.functional as F


def in_batch_softmax_loss(user_emb, item_emb, temperature=0.07):
    """
    InfoNCE / in-batch negatives loss.
    For each (user_i, item_i) pair, all other items in the batch serve as negatives.
    This is mathematically equivalent to the NT-Xent loss used in SimCLR.
    """
    logits = torch.matmul(user_emb, item_emb.T) / temperature  # [B, B]
    labels = torch.arange(len(user_emb), device=user_emb.device)
    return F.cross_entropy(logits, labels)


def hard_negative_loss(user_emb, pos_item_emb, neg_item_embs, temperature=0.07, margin=0.0):
    """
    BPR-style loss with explicit hard negatives.
    neg_item_embs: [B, n_neg, D]
    """
    pos_score = (user_emb * pos_item_emb).sum(-1) / temperature  # [B]
    # user_emb: [B, D] -> [B, 1, D]; neg: [B, n_neg, D]
    neg_scores = torch.bmm(neg_item_embs, user_emb.unsqueeze(-1)).squeeze(-1) / temperature  # [B, n_neg]
    # Loss: -log(exp(pos) / (exp(pos) + sum(exp(neg))))
    all_scores = torch.cat([pos_score.unsqueeze(1), neg_scores], dim=1)  # [B, 1+n_neg]
    labels = torch.zeros(len(user_emb), dtype=torch.long, device=user_emb.device)
    return F.cross_entropy(all_scores, labels)
