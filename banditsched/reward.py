"""Composite reward computation for BANDITSCHED.

r_t(x_i) = α · |Ā_{i,t}| / max_j |Ā_{j,t}|     (normalized advantage)
          + β · I[pˆ_{i,t} ∈ (p_l, p_h)]          (edge-of-competence)
          + γ · Div(x_i, t)                        (diversity bonus)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_distances


class CompositeReward:
    """Computes the composite reward signal for BANDITSCHED."""

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.3,
        gamma: float = 0.2,
        pass_rate_low: float = 0.2,
        pass_rate_high: float = 0.8,
    ):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.p_l = pass_rate_low
        self.p_h = pass_rate_high

        # Accumulate embeddings of selected problems in current epoch for diversity
        self._epoch_embeddings: list[np.ndarray] = []
        self._epoch_centroid: np.ndarray | None = None

    def compute(
        self,
        advantage_magnitudes: dict[int, float],
        pass_rates: dict[int, float],
        embeddings: dict[int, np.ndarray],
    ) -> dict[int, float]:
        """Compute composite rewards for a batch of problems.

        Args:
            advantage_magnitudes: {problem_idx: |Ā_{i,t}|} for the batch.
            pass_rates: {problem_idx: pˆ_{i,t}} current EMA pass rates.
            embeddings: {problem_idx: e_i} reasoning-pattern embeddings.

        Returns:
            {problem_idx: r_t(x_i)} composite rewards in [0, 1].
        """
        indices = list(advantage_magnitudes.keys())

        # --- Component 1: Normalized advantage ---
        adv_values = np.array([advantage_magnitudes[i] for i in indices])
        max_adv = adv_values.max() if adv_values.max() > 0 else 1.0
        norm_adv = adv_values / max_adv

        # --- Component 2: Edge-of-competence indicator ---
        edge_indicator = np.array([
            1.0 if self.p_l < pass_rates[i] < self.p_h else 0.0
            for i in indices
        ])

        # --- Component 3: Diversity bonus ---
        diversity = self._compute_diversity(indices, embeddings)

        # --- Composite ---
        rewards = self.alpha * norm_adv + self.beta * edge_indicator + self.gamma * diversity

        # Clamp to [0, 1]
        rewards = np.clip(rewards, 0.0, 1.0)

        # Update epoch centroid with selected embeddings
        for i in indices:
            if embeddings.get(i) is not None:
                self._epoch_embeddings.append(embeddings[i])
        self._update_centroid()

        return {idx: float(r) for idx, r in zip(indices, rewards)}

    def _compute_diversity(
        self,
        indices: list[int],
        embeddings: dict[int, np.ndarray],
    ) -> np.ndarray:
        """Cosine distance between each problem's embedding and the epoch centroid.

        Div(x_i, t) = cosine_distance(e_i, centroid_t)
        """
        if self._epoch_centroid is None or all(embeddings.get(i) is None for i in indices):
            return np.ones(len(indices))  # max diversity when no history

        div_scores = np.zeros(len(indices))
        for j, idx in enumerate(indices):
            emb = embeddings.get(idx)
            if emb is not None:
                # cosine_distance returns values in [0, 2]; normalize to [0, 1]
                dist = cosine_distances(
                    emb.reshape(1, -1),
                    self._epoch_centroid.reshape(1, -1),
                )[0, 0]
                div_scores[j] = min(dist, 1.0)
            else:
                div_scores[j] = 0.5  # neutral default

        return div_scores

    def _update_centroid(self) -> None:
        """Update the running centroid of selected problems' embeddings."""
        if self._epoch_embeddings:
            self._epoch_centroid = np.mean(self._epoch_embeddings, axis=0)

    def reset_epoch(self) -> None:
        """Reset diversity tracking for a new epoch."""
        self._epoch_embeddings = []
        self._epoch_centroid = None