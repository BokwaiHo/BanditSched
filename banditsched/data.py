"""Dataset loading and management for BANDITSCHED."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger("banditsched")


@dataclass
class Problem:
    """A single training problem with metadata."""

    idx: int
    prompt: str
    answer: str
    difficulty: int = 3          # 1-5, default middle
    topic: str = ""
    embedding: Optional[np.ndarray] = field(default=None, repr=False)

    # --- Mutable state tracked during training ---
    pass_rate_ema: float = 0.5   # ˆp_{i,t} — initialized to max uncertainty
    pass_rate_prev: float = 0.5  # ˆp_{i,t-τ} for Δˆp computation
    pass_rate_var: float = 0.25  # σ̂²_{i,t}
    last_selected_step: int = -1
    selection_count: int = 0


class ProblemDataset:
    """Manages the full training problem set D = {x_1, ..., x_N}.

    Handles loading, embedding attachment, and pass-rate state tracking.
    """

    def __init__(self, problems: list[Problem]):
        self.problems = problems
        self._idx_map = {p.idx: p for p in problems}

    def __len__(self) -> int:
        return len(self.problems)

    def __getitem__(self, idx: int) -> Problem:
        return self._idx_map[idx]

    @property
    def indices(self) -> list[int]:
        return [p.idx for p in self.problems]

    @classmethod
    def from_jsonl(cls, path: str) -> "ProblemDataset":
        """Load from JSONL with fields: prompt, answer, difficulty (optional), topic (optional)."""
        problems = []
        with open(path) as f:
            for i, line in enumerate(f):
                entry = json.loads(line.strip())
                problems.append(Problem(
                    idx=i,
                    prompt=entry["prompt"],
                    answer=entry["answer"],
                    difficulty=entry.get("difficulty", 3),
                    topic=entry.get("topic", ""),
                ))
        logger.info(f"Loaded {len(problems)} problems from {path}")
        return cls(problems)

    def attach_embeddings(self, path: str) -> None:
        """Load pre-computed reasoning-pattern embeddings and attach to problems.

        Expects a .pt file containing a tensor of shape (N, embed_dim).
        """
        embeddings = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.numpy()
        assert len(embeddings) == len(self.problems), (
            f"Embedding count {len(embeddings)} != problem count {len(self.problems)}"
        )
        for prob, emb in zip(self.problems, embeddings):
            prob.embedding = emb
        logger.info(f"Attached {embeddings.shape[1]}-dim embeddings to {len(self.problems)} problems")

    def update_pass_rate(
        self,
        idx: int,
        empirical_pass_rate: float,
        ema_coeff: float,
        step: int,
        tau: int = 10,
    ) -> None:
        """Update the EMA pass rate for a problem after rollout.

        pˆ_{i,t+1} = (1 - η_p) * pˆ_{i,t} + η_p * r̄_{i,t}
        """
        p = self._idx_map[idx]
        old_ema = p.pass_rate_ema
        p.pass_rate_ema = (1 - ema_coeff) * p.pass_rate_ema + ema_coeff * empirical_pass_rate

        # Update variance EMA
        delta = empirical_pass_rate - old_ema
        p.pass_rate_var = (1 - ema_coeff) * p.pass_rate_var + ema_coeff * (delta ** 2)

        # Snapshot for Δp computation every τ steps
        if step % tau == 0:
            p.pass_rate_prev = old_ema

        p.last_selected_step = step
        p.selection_count += 1

    def get_pass_rate_delta(self, idx: int) -> float:
        """Δˆp_{i,t} = pˆ_{i,t} - pˆ_{i,t-τ}."""
        p = self._idx_map[idx]
        return p.pass_rate_ema - p.pass_rate_prev

    def get_embedding_matrix(self) -> np.ndarray:
        """Return (N, d_e) matrix of all problem embeddings."""
        return np.stack([p.embedding for p in self.problems])

    def reset_state(self) -> None:
        """Reset all mutable training state."""
        for p in self.problems:
            p.pass_rate_ema = 0.5
            p.pass_rate_prev = 0.5
            p.pass_rate_var = 0.25
            p.last_selected_step = -1
            p.selection_count = 0