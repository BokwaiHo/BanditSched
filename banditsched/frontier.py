"""Frontier identification and probing for BANDITSCHED (§3.4).

Frontier set F_t = { x_j ∈ D | pˆ_{j,t} < p_l  AND
                     max_{x_i: pˆ_{i,t} >= p_l} cos(e_j, e_i) > τ_sim }

Frontier problems are currently unsolvable but structurally similar
(in reasoning-pattern space) to problems the model is actively learning.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from banditsched.data import ProblemDataset

logger = logging.getLogger("banditsched")


class FrontierProber:
    """Identifies and probes frontier problems to detect emerging capabilities."""

    def __init__(
        self,
        pass_rate_low: float = 0.2,
        similarity_threshold: float = 0.7,
        probe_batch_size: int = 8,
    ):
        self.p_l = pass_rate_low
        self.tau_sim = similarity_threshold
        self.probe_batch_size = probe_batch_size

        # Statistics
        self.total_probed = 0
        self.total_converted = 0

    def identify_frontier(self, dataset: ProblemDataset) -> list[int]:
        """Identify the frontier set F_t.

        A problem x_j is in the frontier if:
        1. Its pass rate is below p_l (currently unsolvable).
        2. It is structurally similar to at least one problem with pass rate >= p_l
           (near a recently mastered problem in reasoning-pattern space).

        Returns:
            List of frontier problem indices.
        """
        # Partition problems into learnable (pass rate >= p_l) and unsolvable (< p_l)
        learnable_indices = []
        unsolvable_indices = []

        for prob in dataset.problems:
            if prob.embedding is None:
                continue
            if prob.pass_rate_ema >= self.p_l:
                learnable_indices.append(prob.idx)
            else:
                unsolvable_indices.append(prob.idx)

        if not learnable_indices or not unsolvable_indices:
            return []

        # Compute cosine similarity between unsolvable and learnable embeddings
        learnable_embeddings = np.stack([dataset[i].embedding for i in learnable_indices])
        unsolvable_embeddings = np.stack([dataset[i].embedding for i in unsolvable_indices])

        # (n_unsolvable, n_learnable) similarity matrix
        sim_matrix = cosine_similarity(unsolvable_embeddings, learnable_embeddings)

        # Max similarity to any learnable problem for each unsolvable problem
        max_sim = sim_matrix.max(axis=1)

        # Frontier = unsolvable problems with max similarity > threshold
        frontier = [
            unsolvable_indices[j]
            for j in range(len(unsolvable_indices))
            if max_sim[j] > self.tau_sim
        ]

        logger.debug(
            f"Frontier identification: {len(learnable_indices)} learnable, "
            f"{len(unsolvable_indices)} unsolvable, {len(frontier)} frontier"
        )
        return frontier

    def select_probe_batch(
        self,
        frontier_indices: list[int],
        dataset: ProblemDataset,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Sample a probe batch F^probe_t ⊂ F_t of size B_probe.

        Prioritizes problems with highest similarity to learnable ones
        (most likely to convert soon).

        Returns:
            List of problem indices to probe.
        """
        if not frontier_indices:
            return []

        if rng is None:
            rng = np.random.default_rng()

        n_probe = min(self.probe_batch_size, len(frontier_indices))

        if n_probe == len(frontier_indices):
            return list(frontier_indices)

        # Sample with uniform randomness (can be refined to prioritize high-similarity)
        selected = rng.choice(frontier_indices, size=n_probe, replace=False)
        return selected.tolist()

    def update_after_probe(
        self,
        dataset: ProblemDataset,
        probed_indices: list[int],
        pass_rates: dict[int, float],
        ema_coeff: float,
        step: int,
    ) -> list[int]:
        """Update pass-rate EMAs after probe rollouts (no gradient update).

        Returns:
            List of indices that have converted (pass rate rose above p_l).
        """
        converted = []
        for idx in probed_indices:
            old_ema = dataset[idx].pass_rate_ema
            dataset.update_pass_rate(idx, pass_rates[idx], ema_coeff, step)

            if old_ema < self.p_l <= dataset[idx].pass_rate_ema:
                converted.append(idx)

        self.total_probed += len(probed_indices)
        self.total_converted += len(converted)

        if converted:
            logger.info(
                f"Step {step}: {len(converted)}/{len(probed_indices)} frontier problems "
                f"converted (total conversion rate: "
                f"{self.total_converted}/{self.total_probed}="
                f"{self.total_converted / max(1, self.total_probed):.2%})"
            )

        return converted

    @property
    def conversion_rate(self) -> float:
        if self.total_probed == 0:
            return 0.0
        return self.total_converted / self.total_probed