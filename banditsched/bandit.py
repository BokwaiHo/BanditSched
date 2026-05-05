"""Thompson Sampling bandit with sliding-window Bayesian linear regression.

Implements the Bayesian posterior update and Thompson Sampling
selection for prompt-level RLVR data scheduling.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import linalg

logger = logging.getLogger("banditsched")


@dataclass
class Observation:
    """A single bandit observation: (context, reward) at step t."""

    context: np.ndarray    # c_{i,t} ∈ R^d
    reward: float          # r_t(x_i) ∈ [0, 1]
    step: int
    problem_idx: int


class ThompsonSamplingBandit:
    """Sliding-window Bayesian linear Thompson Sampling.

    Maintains posterior N(μ̂_t, Σ̂_t) over the reward parameter θ*_t
    using only the most recent W steps of observations, tracking
    non-stationarity in the RLVR reward landscape.
    """

    def __init__(
        self,
        context_dim: int,
        window_size: int = 50,
        regularization: float = 1.0,
    ):
        self.d = context_dim
        self.W = window_size
        self.lam = regularization

        # Sliding window buffer
        self._buffer: deque[list[Observation]] = deque(maxlen=window_size)

        # Cached posterior — recomputed from buffer when needed
        self._posterior_dirty = True
        self._mu: np.ndarray = np.zeros(self.d)
        self._Sigma: np.ndarray = np.eye(self.d) / regularization

    def add_observations(self, observations: list[Observation]) -> None:
        """Record observations from one training step.

        Args:
            observations: List of (context, reward) pairs from the batch.
        """
        self._buffer.append(observations)
        self._posterior_dirty = True

    def _recompute_posterior(self) -> None:
        """Recompute (μ̂_t, Σ̂_t) from the sliding window (Eqs. 6-7).

        Σ̂_t = (λI + Σ_{s in window} Σ_{x_i ∈ B_s} c_{i,s} c_{i,s}^T)^{-1}
        μ̂_t = Σ̂_t (Σ_{s in window} Σ_{x_i ∈ B_s} r_s(x_i) c_{i,s})
        """
        # Precision matrix: Λ = λI + Σ c c^T
        Lambda = self.lam * np.eye(self.d)
        # Weighted context sum: b = Σ r * c
        b = np.zeros(self.d)

        for step_obs in self._buffer:
            for obs in step_obs:
                c = obs.context
                Lambda += np.outer(c, c)
                b += obs.reward * c

        # Σ̂ = Λ^{-1}
        try:
            self._Sigma = linalg.inv(Lambda)
        except linalg.LinAlgError:
            # Fallback: add jitter for numerical stability
            self._Sigma = linalg.inv(Lambda + 1e-6 * np.eye(self.d))

        # μ̂ = Σ̂ b
        self._mu = self._Sigma @ b
        self._posterior_dirty = False

    @property
    def posterior_mean(self) -> np.ndarray:
        if self._posterior_dirty:
            self._recompute_posterior()
        return self._mu.copy()

    @property
    def posterior_covariance(self) -> np.ndarray:
        if self._posterior_dirty:
            self._recompute_posterior()
        return self._Sigma.copy()

    def sample_theta(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw θ̃_t ~ N(μ̂_t, Σ̂_t) for Thompson Sampling."""
        if self._posterior_dirty:
            self._recompute_posterior()

        if rng is None:
            rng = np.random.default_rng()

        return rng.multivariate_normal(self._mu, self._Sigma)

    def select_batch(
        self,
        contexts: np.ndarray,
        candidate_indices: list[int],
        batch_size: int,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Thompson Sampling batch selection (§3.3, steps 1-3).

        1. Draw θ̃_t ~ N(μ̂_t, Σ̂_t)
        2. Compute r̃_t(x_i) = c_{i,t}^T θ̃_t for all candidates
        3. Select top-B by predicted reward

        Args:
            contexts: (N_candidates, d) context matrix for candidate problems.
            candidate_indices: Problem indices corresponding to rows of contexts.
            batch_size: B — number of prompts to select.
            rng: Random number generator.

        Returns:
            Selected problem indices (list of length B).
        """
        assert len(contexts) == len(candidate_indices)

        if len(candidate_indices) <= batch_size:
            return list(candidate_indices)

        # Step 1: sample from posterior
        theta_sample = self.sample_theta(rng)

        # Step 2: predicted rewards
        predicted_rewards = contexts @ theta_sample  # (N_candidates,)

        # Step 3: top-B selection
        top_b_positions = np.argpartition(predicted_rewards, -batch_size)[-batch_size:]
        top_b_positions = top_b_positions[np.argsort(predicted_rewards[top_b_positions])[::-1]]

        return [candidate_indices[i] for i in top_b_positions]

    def get_uncertainty(self, context: np.ndarray) -> float:
        """Return posterior uncertainty for a context: c^T Σ̂ c."""
        if self._posterior_dirty:
            self._recompute_posterior()
        return float(context @ self._Sigma @ context)

    def reset(self) -> None:
        """Reset the bandit state."""
        self._buffer.clear()
        self._mu = np.zeros(self.d)
        self._Sigma = np.eye(self.d) / self.lam
        self._posterior_dirty = True