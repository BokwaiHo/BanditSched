#!/usr/bin/env python3
"""Extract reasoning-pattern embeddings for BANDITSCHED.

Pre-computes e_i for each problem x_i using the base model's hidden states
projected through a learned linear head (Appendix C).

Usage:
    # Extract with random projection (quick start):
    python scripts/extract_embeddings.py \
        --model_name Qwen/Qwen2.5-3B \
        --dataset_path data/dapo_math_17k.jsonl \
        --output_path embeddings/qwen25_3b_math.pt

    # Train projection head first, then extract:
    python scripts/extract_embeddings.py \
        --model_name Qwen/Qwen2.5-3B \
        --dataset_path data/dapo_math_17k.jsonl \
        --output_path embeddings/qwen25_3b_math.pt \
        --train_projection \
        --projection_epochs 10
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from banditsched.embeddings import extract_embeddings, train_projection_head
from banditsched.utils import setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description="Extract reasoning-pattern embeddings")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--train_projection", action="store_true",
                        help="Train projection head on proxy task before extracting")
    parser.add_argument("--projection_epochs", type=int, default=10)
    parser.add_argument("--projection_path", type=str, default=None)
    return parser.parse_args()


def main():
    setup_logging()
    logger = logging.getLogger("banditsched")

    args = parse_args()
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    # Load prompts from dataset
    prompts = []
    difficulties = []
    topics = []
    with open(args.dataset_path) as f:
        for line in f:
            entry = json.loads(line.strip())
            prompts.append(entry["prompt"])
            difficulties.append(entry.get("difficulty", 3))
            topics.append(entry.get("topic", "general"))

    logger.info(f"Loaded {len(prompts)} problems from {args.dataset_path}")

    # Optionally train projection head on proxy task
    projection_path = args.projection_path
    if args.train_projection:
        proj_save = projection_path or args.output_path.replace(".pt", "_projection.pt")
        logger.info("Training projection head on proxy task (difficulty + topic prediction)...")
        train_projection_head(
            model_name=args.model_name,
            prompts=prompts,
            difficulties=difficulties,
            topics=topics,
            embed_dim=args.embed_dim,
            epochs=args.projection_epochs,
            batch_size=args.batch_size,
            device=args.device,
            save_path=proj_save,
        )
        projection_path = proj_save

    # Extract embeddings
    logger.info("Extracting embeddings...")
    embeddings = extract_embeddings(
        model_name=args.model_name,
        prompts=prompts,
        embed_dim=args.embed_dim,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        projection_path=projection_path,
    )

    # Save
    torch.save(torch.from_numpy(embeddings), args.output_path)
    logger.info(f"Saved embeddings of shape {embeddings.shape} to {args.output_path}")


if __name__ == "__main__":
    main()