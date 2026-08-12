"""
Personalized Content Recommendation System
==========================================
Evaluator: Precision@K, Recall@K, NDCG@K, MRR, Hit Rate.
"""

import numpy as np
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


def precision_at_k(recommended: List, relevant: List, k: int) -> float:
    """
    Precision@K — fraction of top-K recommendations that are relevant.

    Args:
        recommended: Ordered list of recommended item IDs
        relevant: Set of ground-truth relevant item IDs
        k: Cutoff rank

    Returns:
        Precision@K score in [0, 1]
    """
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = len(set(top_k) & set(relevant))
    return hits / k


def recall_at_k(recommended: List, relevant: List, k: int) -> float:
    """
    Recall@K — fraction of relevant items captured in top-K.

    Returns:
        Recall@K score in [0, 1]
    """
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = len(set(top_k) & set(relevant))
    return hits / len(relevant)


def ndcg_at_k(recommended: List, relevant: List, k: int) -> float:
    """
    Normalized Discounted Cumulative Gain @K.
    Penalizes relevant items appearing lower in the ranked list.

    Returns:
        NDCG@K score in [0, 1]
    """
    relevant_set = set(relevant)

    def _dcg(items: List) -> float:
        gain = 0.0
        for rank, item in enumerate(items[:k], start=1):
            if item in relevant_set:
                gain += 1.0 / np.log2(rank + 1)
        return gain

    ideal = sorted([1] * min(k, len(relevant_set)) + [0] * max(0, k - len(relevant_set)), reverse=True)
    ideal_dcg = sum(
        ideal[i] / np.log2(i + 2) for i in range(min(k, len(ideal)))
    )
    actual_dcg = _dcg(recommended)
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def mean_reciprocal_rank(recommended: List, relevant: List) -> float:
    """
    MRR — reciprocal rank of the first relevant item in the list.
    """
    relevant_set = set(relevant)
    for rank, item in enumerate(recommended, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(recommended: List, relevant: List, k: int) -> float:
    """Hit Rate@K — 1 if at least one relevant item appears in top-K."""
    return float(bool(set(recommended[:k]) & set(relevant)))


class RecommenderEvaluator:
    """
    Batch evaluator over all test users.

    Usage:
        evaluator = RecommenderEvaluator(k_values=[5, 10, 20])
        results = evaluator.evaluate(all_recommendations, all_ground_truths)
        print(results)
    """

    def __init__(self, k_values: List[int] = [5, 10, 20]):
        self.k_values = k_values

    def evaluate(
        self,
        recommendations: Dict[str, List],
        ground_truths: Dict[str, List],
    ) -> Dict[str, float]:
        """
        Compute mean metrics across all users.

        Args:
            recommendations: {user_id: [item_id, ...]} ordered list
            ground_truths:   {user_id: [item_id, ...]} relevant items

        Returns:
            Dict of metric_name → mean score across all users
        """
        users = list(recommendations.keys())
        agg: Dict[str, List[float]] = {}

        for user in users:
            rec = recommendations.get(user, [])
            rel = ground_truths.get(user, [])
            if not rel:
                continue

            agg.setdefault("mrr", []).append(mean_reciprocal_rank(rec, rel))
            for k in self.k_values:
                agg.setdefault(f"precision@{k}", []).append(precision_at_k(rec, rel, k))
                agg.setdefault(f"recall@{k}", []).append(recall_at_k(rec, rel, k))
                agg.setdefault(f"ndcg@{k}", []).append(ndcg_at_k(rec, rel, k))
                agg.setdefault(f"hit_rate@{k}", []).append(hit_rate_at_k(rec, rel, k))

        results = {metric: float(np.mean(values)) for metric, values in agg.items()}
        self._log_results(results)
        return results

    def _log_results(self, results: Dict[str, float]) -> None:
        logger.info("Evaluation Results:")
        for metric, score in sorted(results.items()):
            logger.info(f"  {metric:<20}: {score:.4f}")
