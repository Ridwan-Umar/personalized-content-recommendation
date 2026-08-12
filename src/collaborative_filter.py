"""
Personalized Content Recommendation System
==========================================
Collaborative filtering: user-based and item-based CF
using cosine similarity on the user-item interaction matrix.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class CollaborativeFilter:
    """
    Memory-based Collaborative Filtering using cosine similarity.

    Supports:
    - User-based CF: find similar users → recommend their top items
    - Item-based CF: find similar items → surface items co-engaged with
    - Sparse matrix representation for 100K+ interaction scale
    """

    def __init__(self, mode: str = "user", k_neighbors: int = 20):
        """
        Args:
            mode: "user" for user-based CF, "item" for item-based CF
            k_neighbors: Number of nearest neighbors to use for scoring
        """
        if mode not in ("user", "item"):
            raise ValueError(f"mode must be 'user' or 'item', got '{mode}'")
        self.mode = mode
        self.k = k_neighbors
        self.interaction_matrix: Optional[csr_matrix] = None
        self.similarity_matrix: Optional[np.ndarray] = None
        self.user_index: Optional[pd.Index] = None
        self.item_index: Optional[pd.Index] = None

    def fit(self, interactions: pd.DataFrame, user_col: str, item_col: str, rating_col: str) -> "CollaborativeFilter":
        """
        Build the interaction matrix and pre-compute similarity.

        Args:
            interactions: DataFrame with one row per (user, item) interaction
            user_col: Column name for user IDs
            item_col: Column name for item IDs
            rating_col: Column name for implicit/explicit feedback values
        """
        logger.info(f"Fitting {self.mode}-based CF on {len(interactions):,} interactions...")

        pivot = interactions.pivot_table(
            index=user_col,
            columns=item_col,
            values=rating_col,
            aggfunc="sum",
            fill_value=0,
        )
        self.user_index = pivot.index
        self.item_index = pivot.columns
        self.interaction_matrix = csr_matrix(pivot.values)

        matrix = self.interaction_matrix if self.mode == "user" else self.interaction_matrix.T
        self.similarity_matrix = cosine_similarity(matrix)
        np.fill_diagonal(self.similarity_matrix, 0)

        logger.info(f"CF fitted — {self.mode} similarity matrix: {self.similarity_matrix.shape}")
        return self

    def recommend(self, user_id, top_k: int = 10) -> List[Tuple]:
        """
        Generate top-K item recommendations for a given user.

        Returns:
            List of (item_id, score) tuples sorted by predicted score.
        """
        if self.interaction_matrix is None:
            raise RuntimeError("Call fit() before recommend().")

        # TODO: implement neighborhood-based recommendation scoring
        raise NotImplementedError("Recommendation scoring under development.")

    def get_similar_users(self, user_id, top_k: int = 10) -> List[Tuple]:
        """Return top-K most similar users by cosine similarity."""
        # TODO: implement user similarity lookup
        raise NotImplementedError("User similarity lookup under development.")

    def get_similar_items(self, item_id, top_k: int = 10) -> List[Tuple]:
        """Return top-K most similar items by cosine similarity."""
        # TODO: implement item similarity lookup
        raise NotImplementedError("Item similarity lookup under development.")

    @property
    def n_users(self) -> int:
        return len(self.user_index) if self.user_index is not None else 0

    @property
    def n_items(self) -> int:
        return len(self.item_index) if self.item_index is not None else 0
