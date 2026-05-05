"""Context feature construction for BANDITSCHED.

For each prompt x_i at step t, constructs:
    c_{i,t} = [pˆ_{i,t}, Δpˆ_{i,t}, σ̂²_{i,t}, d_i, e_i^T]^T ∈ R^d

where:
    - pˆ_{i,t}       : EMA of pass rate
    - Δpˆ_{i,t}      : rate of mastery acquisition
    - σ̂²_{i,t}      : EMA variance of pass-rate estimates
    - d_i             : normalized difficulty level
    - e_i ∈ R^{d_e}  : reasoning-pattern embedding (fixed)
"""

from __future__ import annotations

import numpy as np

from banditsched.data import ProblemDataset


class ContextBuilder:
    """Builds context vectors for all problems at a given training step."""

    def __init__(self, embed_dim: int = 64):
        self.embed_dim = embed_dim
        self._context_dim = 3 + 1 + embed_dim  # competence + difficulty + embedding

    @property
    def context_dim(self) -> int:
        return self._context_dim

    def build(
        self,
        dataset: ProblemDataset,
        indices: list[int] | None = None,
    ) -> np.ndarray:
        """Construct context matrix for a set of problems.

        Args:
            dataset: The problem dataset with current state.
            indices: Problem indices to build context for. If None, all problems.

        Returns:
            C: np.ndarray of shape (len(indices), d) — context vectors.
        """
        if indices is None:
            indices = dataset.indices

        n = len(indices)
        C = np.zeros((n, self._context_dim), dtype=np.float64)

        for row, idx in enumerate(indices):
            prob = dataset[idx]

            # Competence features (3 dims)
            C[row, 0] = prob.pass_rate_ema
            C[row, 1] = dataset.get_pass_rate_delta(idx)
            C[row, 2] = prob.pass_rate_var

            # Difficulty feature (1 dim, normalized to [0, 1])
            C[row, 3] = prob.difficulty / 5.0

            # Reasoning-pattern embedding (d_e dims)
            if prob.embedding is not None:
                C[row, 4:] = prob.embedding
            # else: zeros (handles missing embeddings gracefully)

        return C

    def build_single(self, dataset: ProblemDataset, idx: int) -> np.ndarray:
        """Build context for a single problem. Returns (d,) vector."""
        return self.build(dataset, [idx])[0]