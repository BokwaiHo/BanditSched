#!/usr/bin/env python3
"""Main training script for BANDITSCHED.

Usage:
    python scripts/train.py --config configs/math_qwen25_3b.yaml
    python scripts/train.py --config configs/default.yaml --model_name Qwen/Qwen2.5-7B
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from banditsched.data import ProblemDataset
from banditsched.grpo import GRPOTrainer
from banditsched.rollout import RolloutEngine
from banditsched.scheduler import BanditScheduler, run_training_loop
from banditsched.utils import BanditSchedConfig, set_seed, setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description="BANDITSCHED Training")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    # Allow overriding any config field via CLI
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--embedding_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_gpus", type=int, default=None)
    parser.add_argument("--rollout_backend", type=str, default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--no_grpo", action="store_true", help="Skip GRPO updates (bandit-only mode)")
    return parser.parse_args()


def main():
    setup_logging()
    logger = logging.getLogger("banditsched")

    args = parse_args()

    # Load config
    config = BanditSchedConfig.from_yaml(args.config)

    # Override with CLI args
    for field in ["model_name", "dataset_path", "embedding_path", "output_dir",
                  "total_steps", "batch_size", "seed", "num_gpus"]:
        val = getattr(args, field, None)
        if val is not None:
            setattr(config, field, val)

    set_seed(config.seed)
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    # Save config for reproducibility
    config.to_yaml(os.path.join(config.output_dir, "config.yaml"))

    logger.info(f"Config: model={config.model_name}, steps={config.total_steps}, "
                f"B={config.batch_size}, G={config.group_size}")

    # ---- Load dataset ----
    logger.info(f"Loading dataset from {config.dataset_path}")
    dataset = ProblemDataset.from_jsonl(config.dataset_path)

    # ---- Attach embeddings ----
    if config.embedding_path and os.path.exists(config.embedding_path):
        dataset.attach_embeddings(config.embedding_path)
    else:
        logger.warning(
            "No embedding file found. Using random embeddings. "
            "Run scripts/extract_embeddings.py first for best results."
        )
        import numpy as np
        for prob in dataset.problems:
            prob.embedding = np.random.randn(config.embed_dim).astype(np.float32)
            prob.embedding /= np.linalg.norm(prob.embedding)

    # ---- Initialize rollout engine ----
    rollout_engine = RolloutEngine(
        model_name_or_path=config.model_name,
        group_size=config.group_size,
        max_gen_length=config.max_gen_length,
        backend=args.rollout_backend,
        tensor_parallel_size=config.num_gpus,
    )

    # ---- Initialize GRPO trainer ----
    grpo_trainer = None
    tokenizer = None

    if not args.no_grpo:
        logger.info(f"Loading policy model {config.model_name} for GRPO training")
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=0.01,
        )

        # Linear warmup scheduler
        from torch.optim.lr_scheduler import LambdaLR
        def lr_lambda(step):
            if step < config.warmup_steps:
                return step / max(1, config.warmup_steps)
            return 1.0

        scheduler = LambdaLR(optimizer, lr_lambda)

        grpo_trainer = GRPOTrainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            clip_low=config.clip_low,
            clip_high=config.clip_high,
        )

        # Set up reference model (frozen copy)
        import copy
        ref_model = copy.deepcopy(model)
        grpo_trainer.set_reference_model(ref_model)

    # ---- Run training ----
    run_training_loop(
        config=config,
        dataset=dataset,
        rollout_engine=rollout_engine,
        grpo_trainer=grpo_trainer,
        tokenizer=tokenizer,
    )

    logger.info("Training finished successfully!")


if __name__ == "__main__":
    main()