"""Shared utilities for BANDITSCHED."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import yaml


logger = logging.getLogger("banditsched")


@dataclass
class BanditSchedConfig:
    """Central configuration for BANDITSCHED.

    All hyperparameters from Algorithm 1 and the paper's experimental setup.
    """

    # --- Model & training ---
    model_name: str = "Qwen/Qwen2.5-3B"
    learning_rate: float = 1e-6
    warmup_steps: int = 20
    total_steps: int = 400
    batch_size: int = 128          # B — prompts per gradient step
    group_size: int = 16           # G — rollouts per prompt
    max_gen_length: int = 8192

    # --- GRPO clipping (DAPO-style) ---
    clip_low: float = 0.2          # ε_l
    clip_high: float = 0.28        # ε_h

    # --- Bandit ---
    window_size: int = 50          # W — sliding window
    regularization: float = 1.0    # λ

    # --- Context features ---
    embed_dim: int = 64            # d_e — reasoning-pattern embedding dim
    ema_coeff: float = 0.3         # η_p — pass-rate EMA coefficient

    # --- Composite reward ---
    alpha: float = 0.5             # advantage weight
    beta: float = 0.3              # edge-of-competence weight
    gamma: float = 0.2             # diversity weight
    pass_rate_low: float = 0.2     # p_l
    pass_rate_high: float = 0.8    # p_h

    # --- Frontier probing ---
    probe_interval: int = 10       # K
    probe_batch_size: int = 8      # B_probe
    similarity_threshold: float = 0.7  # τ_sim

    # --- Paths ---
    dataset_path: str = ""
    embedding_path: str = ""
    output_dir: str = "checkpoints/banditsched"
    log_dir: str = "logs"

    # --- Hardware ---
    num_gpus: int = 8
    seed: int = 42

    # --- Extra ---
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> "BanditSchedConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def to_yaml(self, path: str) -> None:
        from dataclasses import asdict
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)

    @property
    def context_dim(self) -> int:
        """d = 3 (competence) + 1 (difficulty) + embed_dim (reasoning-pattern)."""
        return 3 + 1 + self.embed_dim


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )