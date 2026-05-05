"""GRPO trainer with BANDITSCHED integration.

Implements GRPO with DAPO-style decoupled clipping and
token-level loss, integrated with the bandit scheduler for data selection.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("banditsched")


class GRPOLoss(nn.Module):
    """GRPO clipped surrogate loss with DAPO-style decoupled clipping.

    L_GRPO(θ) = -E[ min(ρ^(g)_i Â^(g)_i, clip(ρ^(g)_i, 1-ε_l, 1+ε_h) Â^(g)_i) ]
    """

    def __init__(self, clip_low: float = 0.2, clip_high: float = 0.28):
        super().__init__()
        self.clip_low = clip_low
        self.clip_high = clip_high

    def forward(
        self,
        log_probs: torch.Tensor,         # (B*G, seq_len)
        ref_log_probs: torch.Tensor,      # (B*G, seq_len)
        advantages: torch.Tensor,         # (B*G,)
        attention_mask: torch.Tensor,     # (B*G, seq_len)
    ) -> torch.Tensor:
        """Compute GRPO loss.

        Args:
            log_probs: Log probabilities under current policy π_θ.
            ref_log_probs: Log probabilities under reference policy π_{θ_old}.
            advantages: Group-relative advantages Â^(g)_i.
            attention_mask: Mask for valid tokens (response only).

        Returns:
            Scalar loss value.
        """
        # Per-token importance ratio
        log_ratio = log_probs - ref_log_probs  # (B*G, seq_len)
        ratio = torch.exp(log_ratio)           # ρ^(g)_i per token

        # Clipped ratio with decoupled bounds (DAPO-style)
        clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_low, 1.0 + self.clip_high)

        # Expand advantages to match token dimension
        adv = advantages.unsqueeze(-1)  # (B*G, 1)

        # Surrogate objectives
        surr1 = ratio * adv             # (B*G, seq_len)
        surr2 = clipped_ratio * adv     # (B*G, seq_len)

        # Take minimum (pessimistic bound)
        loss_per_token = -torch.min(surr1, surr2)  # (B*G, seq_len)

        # Token-level loss: average over valid tokens
        masked_loss = loss_per_token * attention_mask
        loss = masked_loss.sum() / attention_mask.sum().clamp(min=1)

        return loss


class GRPOTrainer:
    """Manages the GRPO policy update step.

    Handles:
    - Computing log probabilities under current and reference policies.
    - Computing the GRPO loss.
    - Performing the gradient update.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        clip_low: float = 0.2,
        clip_high: float = 0.28,
        max_grad_norm: float = 1.0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = GRPOLoss(clip_low, clip_high)
        self.max_grad_norm = max_grad_norm

        # Reference model (frozen copy for importance ratio)
        self._ref_model: nn.Module | None = None

    def set_reference_model(self, ref_model: nn.Module) -> None:
        """Set the reference model π_{θ_old} (should be a frozen copy)."""
        self._ref_model = ref_model
        for param in self._ref_model.parameters():
            param.requires_grad = False

    def train_step(
        self,
        input_ids: torch.Tensor,          # (B*G, seq_len)
        attention_mask: torch.Tensor,     # (B*G, seq_len)
        response_mask: torch.Tensor,      # (B*G, seq_len) — 1 for response tokens
        advantages: torch.Tensor,         # (B*G,)
    ) -> dict[str, float]:
        """Execute one GRPO gradient update step.

        Args:
            input_ids: Tokenized [prompt + response].
            attention_mask: Standard attention mask.
            response_mask: Mask that is 1 only for response tokens.
            advantages: Pre-computed GRPO advantages.

        Returns:
            Dictionary of training metrics.
        """
        self.model.train()

        # Forward pass: current policy log probs
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]  # shift
        target_ids = input_ids[:, 1:]
        shifted_mask = response_mask[:, 1:]

        log_probs = self._get_per_token_log_probs(logits, target_ids)

        # Reference policy log probs
        with torch.no_grad():
            if self._ref_model is not None:
                ref_outputs = self._ref_model(input_ids=input_ids, attention_mask=attention_mask)
                ref_logits = ref_outputs.logits[:, :-1, :]
            else:
                ref_logits = logits.detach()
            ref_log_probs = self._get_per_token_log_probs(ref_logits, target_ids)

        # GRPO loss
        loss = self.loss_fn(log_probs, ref_log_probs, advantages, shifted_mask)

        # Backward + step
        self.optimizer.zero_grad()
        loss.backward()
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        # Metrics
        with torch.no_grad():
            ratio = torch.exp(log_probs - ref_log_probs)
            approx_kl = ((ratio - 1) - (log_probs - ref_log_probs)).mean()

        return {
            "loss": loss.item(),
            "approx_kl": approx_kl.item(),
            "mean_advantage": advantages.mean().item(),
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    @staticmethod
    def _get_per_token_log_probs(
        logits: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-token log probabilities."""
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    def save_checkpoint(self, path: str, step: int) -> None:
        """Save model checkpoint."""
        torch.save(
            {
                "step": step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        logger.info(f"Saved checkpoint to {path} at step {step}")