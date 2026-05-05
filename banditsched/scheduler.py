"""Main BANDITSCHED scheduler.

Orchestrates the full training loop:
1. Context construction
2. Thompson Sampling batch selection
3. Rollout execution & GRPO update
4. Composite reward computation
5. Frontier probing (periodic)
6. Posterior & EMA updates
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from banditsched.bandit import Observation, ThompsonSamplingBandit
from banditsched.context import ContextBuilder
from banditsched.data import ProblemDataset
from banditsched.frontier import FrontierProber
from banditsched.reward import CompositeReward
from banditsched.rollout import RolloutEngine, RolloutResult
from banditsched.utils import BanditSchedConfig

logger = logging.getLogger("banditsched")


class TrainingMetrics:
    """Accumulates and logs training metrics."""

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.history: list[dict] = []

    def log(self, step: int, metrics: dict) -> None:
        metrics["step"] = step
        self.history.append(metrics)
        logger.info(
            f"Step {step}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                          for k, v in metrics.items() if k != "step")
        )

    def save(self) -> None:
        path = os.path.join(self.log_dir, "training_metrics.jsonl")
        with open(path, "w") as f:
            for m in self.history:
                f.write(json.dumps(m) + "\n")
        logger.info(f"Saved training metrics to {path}")


class BanditScheduler:
    """BANDITSCHED: The main scheduler implementing Algorithm 1.

    Coordinates the contextual bandit, frontier prober, and composite reward
    to select training batches for GRPO at each step.
    """

    def __init__(self, config: BanditSchedConfig):
        self.config = config

        # Core components
        self.context_builder = ContextBuilder(embed_dim=config.embed_dim)
        self.bandit = ThompsonSamplingBandit(
            context_dim=self.context_builder.context_dim,
            window_size=config.window_size,
            regularization=config.regularization,
        )
        self.reward_fn = CompositeReward(
            alpha=config.alpha,
            beta=config.beta,
            gamma=config.gamma,
            pass_rate_low=config.pass_rate_low,
            pass_rate_high=config.pass_rate_high,
        )
        self.frontier_prober = FrontierProber(
            pass_rate_low=config.pass_rate_low,
            similarity_threshold=config.similarity_threshold,
            probe_batch_size=config.probe_batch_size,
        )

        self.rng = np.random.default_rng(config.seed)
        self.metrics = TrainingMetrics(config.log_dir)

        # Statistics
        self._step = 0
        self._total_rollouts = 0
        self._total_gradient_updates = 0

    def select_batch(self, dataset: ProblemDataset) -> list[int]:
        """Select a batch of B prompts using Thompson Sampling.

        Args:
            dataset: Problem dataset with current state.

        Returns:
            List of B problem indices to train on.
        """
        self._step += 1
        all_indices = dataset.indices

        # Construct context c_{i,t} for all x_i ∈ D
        all_contexts = self.context_builder.build(dataset, all_indices)

        # Thompson Sampling selection
        selected = self.bandit.select_batch(
            contexts=all_contexts,
            candidate_indices=all_indices,
            batch_size=self.config.batch_size,
            rng=self.rng,
        )

        logger.debug(f"Step {self._step}: selected {len(selected)} problems via Thompson Sampling")
        return selected

    def process_rollout_results(
        self,
        dataset: ProblemDataset,
        rollout_results: list[RolloutResult],
    ) -> dict[int, float]:
        """Process rollout results: compute rewards and update bandit.

        Args:
            dataset: Problem dataset.
            rollout_results: Rollout results from the current batch.

        Returns:
            Composite rewards {problem_idx: reward}.
        """
        # Compute composite rewards
        advantage_magnitudes = {r.problem_idx: r.mean_advantage_magnitude for r in rollout_results}
        pass_rates = {r.problem_idx: r.pass_rate for r in rollout_results}
        embeddings = {
            r.problem_idx: dataset[r.problem_idx].embedding
            for r in rollout_results
            if dataset[r.problem_idx].embedding is not None
        }

        composite_rewards = self.reward_fn.compute(advantage_magnitudes, pass_rates, embeddings)

        # Update pass-rate EMAs
        for result in rollout_results:
            dataset.update_pass_rate(
                idx=result.problem_idx,
                empirical_pass_rate=result.pass_rate,
                ema_coeff=self.config.ema_coeff,
                step=self._step,
            )

        # Update sliding-window posterior
        selected_indices = [r.problem_idx for r in rollout_results]
        contexts = self.context_builder.build(dataset, selected_indices)

        observations = [
            Observation(
                context=contexts[i],
                reward=composite_rewards[idx],
                step=self._step,
                problem_idx=idx,
            )
            for i, idx in enumerate(selected_indices)
        ]
        self.bandit.add_observations(observations)

        # Track statistics
        self._total_rollouts += len(rollout_results) * self.config.group_size
        self._total_gradient_updates += 1

        # Log metrics
        edge_count = sum(
            1 for r in rollout_results
            if self.config.pass_rate_low < r.pass_rate < self.config.pass_rate_high
        )
        self.metrics.log(self._step, {
            "mean_advantage_mag": float(np.mean(list(advantage_magnitudes.values()))),
            "mean_pass_rate": float(np.mean(list(pass_rates.values()))),
            "mean_reward": float(np.mean(list(composite_rewards.values()))),
            "edge_fraction": edge_count / len(rollout_results),
            "total_rollouts": self._total_rollouts,
        })

        return composite_rewards

    def maybe_probe_frontier(
        self,
        dataset: ProblemDataset,
        rollout_fn: Callable[[list[int]], dict[int, float]],
    ) -> list[int]:
        """Frontier probing at every K-th step.

        Args:
            dataset: Problem dataset.
            rollout_fn: Function that takes problem indices and returns
                        {idx: empirical_pass_rate} from probe rollouts.

        Returns:
            List of frontier problems that converted (entered trainable band).
        """
        if self._step % self.config.probe_interval != 0:
            return []

        # Identify frontier set F_t
        frontier_indices = self.frontier_prober.identify_frontier(dataset)
        if not frontier_indices:
            logger.debug(f"Step {self._step}: No frontier problems found")
            return []

        # Sample probe batch
        probe_indices = self.frontier_prober.select_probe_batch(
            frontier_indices, dataset, rng=self.rng
        )

        if not probe_indices:
            return []

        # Execute probe rollouts (no gradient update)
        probe_pass_rates = rollout_fn(probe_indices)
        self._total_rollouts += len(probe_indices) * self.config.group_size

        # Update pass-rate EMAs from probes
        converted = self.frontier_prober.update_after_probe(
            dataset, probe_indices, probe_pass_rates, self.config.ema_coeff, self._step
        )

        self.metrics.log(self._step, {
            "frontier_size": len(frontier_indices),
            "probed": len(probe_indices),
            "converted": len(converted),
            "conversion_rate": self.frontier_prober.conversion_rate,
        })

        return converted

    @property
    def step(self) -> int:
        return self._step

    def reset(self) -> None:
        """Reset all scheduler state for a new training run."""
        self._step = 0
        self._total_rollouts = 0
        self._total_gradient_updates = 0
        self.bandit.reset()
        self.reward_fn.reset_epoch()
        self.metrics = TrainingMetrics(self.config.log_dir)


def run_training_loop(
    config: BanditSchedConfig,
    dataset: ProblemDataset,
    rollout_engine: RolloutEngine,
    grpo_trainer,
    tokenizer=None,
    verifier_fn=None,
) -> None:
    """Full BANDITSCHED training loop (Algorithm 1).

    This is the main entry point that orchestrates all components.

    Args:
        config: BANDITSCHED configuration.
        dataset: Training problem dataset with embeddings attached.
        rollout_engine: Engine for generating rollouts.
        grpo_trainer: GRPO trainer for policy updates.
        tokenizer: Tokenizer for the policy model (for GRPO input prep).
        verifier_fn: Reward verifier function.
    """
    scheduler = BanditScheduler(config)

    logger.info(
        f"Starting BANDITSCHED training: {config.total_steps} steps, "
        f"B={config.batch_size}, G={config.group_size}, W={config.window_size}, "
        f"K={config.probe_interval}, |D|={len(dataset)}"
    )

    for t in range(1, config.total_steps + 1):
        # ---- Select batch via Thompson Sampling ----
        selected_indices = scheduler.select_batch(dataset)

        # Prepare batch data
        prompts = [dataset[i].prompt for i in selected_indices]
        answers = [dataset[i].answer for i in selected_indices]

        # ---- Execute rollouts ----
        rollout_results = rollout_engine.generate(
            prompts=prompts,
            problem_indices=selected_indices,
            answers=answers,
            verifier_fn=verifier_fn,
        )

        # ---- GRPO policy update ----
        # (This involves tokenizing rollouts, computing log probs, etc.
        #  The exact implementation depends on the training framework, e.g., verl.)
        if grpo_trainer is not None and tokenizer is not None:
            _do_grpo_update(grpo_trainer, tokenizer, rollout_results)

        # ---- Process results & update bandit ----
        scheduler.process_rollout_results(dataset, rollout_results)

        # ---- Frontier probing ----
        def _probe_rollout_fn(probe_indices: list[int]) -> dict[int, float]:
            probe_prompts = [dataset[i].prompt for i in probe_indices]
            probe_answers = [dataset[i].answer for i in probe_indices]
            probe_results = rollout_engine.generate(
                prompts=probe_prompts,
                problem_indices=probe_indices,
                answers=probe_answers,
                verifier_fn=verifier_fn,
            )
            return {r.problem_idx: r.pass_rate for r in probe_results}

        scheduler.maybe_probe_frontier(dataset, _probe_rollout_fn)

        # ---- Periodic logging & checkpointing ----
        if t % 50 == 0:
            _log_data_utilization(dataset, t)

        if t % 100 == 0 and grpo_trainer is not None:
            ckpt_path = os.path.join(config.output_dir, f"checkpoint_step{t}.pt")
            grpo_trainer.save_checkpoint(ckpt_path, t)

    # Save final metrics
    scheduler.metrics.save()
    logger.info(
        f"Training complete. Total rollouts: {scheduler._total_rollouts}, "
        f"Frontier conversion rate: {scheduler.frontier_prober.conversion_rate:.2%}"
    )


def _do_grpo_update(grpo_trainer, tokenizer, rollout_results: list[RolloutResult]):
    """Prepare tokenized inputs from rollout results and run GRPO update.

    This is a simplified version — production implementations should handle:
    - Proper prompt/response splitting
    - Token-level loss masking
    - Multi-GPU gradient sync
    """
    import torch

    all_texts = []
    all_advantages = []

    for result in rollout_results:
        for g, (response, advantage) in enumerate(zip(result.responses, result.advantages)):
            full_text = result.prompt + response
            all_texts.append(full_text)
            all_advantages.append(advantage)

    # Tokenize
    encodings = tokenizer(
        all_texts,
        max_length=8192,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    # Create response mask (simplified: mask everything after prompt length)
    prompt_encodings = tokenizer(
        [r.prompt for r in rollout_results for _ in r.responses],
        max_length=8192,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    response_mask = encodings["attention_mask"].clone()
    for i in range(len(all_texts)):
        prompt_len = prompt_encodings["attention_mask"][i].sum().item()
        response_mask[i, :prompt_len] = 0

    advantages = torch.tensor(all_advantages, dtype=torch.float32)

    device = next(grpo_trainer.model.parameters()).device
    metrics = grpo_trainer.train_step(
        input_ids=encodings["input_ids"].to(device),
        attention_mask=encodings["attention_mask"].to(device),
        response_mask=response_mask.to(device),
        advantages=advantages.to(device),
    )

    logger.debug(f"GRPO update: {metrics}")


def _log_data_utilization(dataset: ProblemDataset, step: int):
    """Log data utilization statistics."""
    selected = [p for p in dataset.problems if p.selection_count > 0]
    mastered = [p for p in dataset.problems if p.pass_rate_ema > 0.85]
    edge = [
        p for p in dataset.problems
        if 0.2 < p.pass_rate_ema < 0.8
    ]

    logger.info(
        f"Step {step} data utilization: "
        f"{len(selected)}/{len(dataset)} selected ({len(selected)/len(dataset):.1%}), "
        f"{len(mastered)} mastered, {len(edge)} at edge"
    )