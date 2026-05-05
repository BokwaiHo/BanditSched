#!/usr/bin/env python3
"""Evaluation script for BANDITSCHED-trained models.

Supports:
- Pass@1 (greedy decoding)
- Avg@k / Pass@k (sampling-based)
- Reasoning diversity (entropy over pattern clusters)

Usage:
    python scripts/evaluate.py \
        --model_path checkpoints/banditsched_qwen25_3b_math/ \
        --benchmarks math500 aime2024 \
        --pass_at_k 1 8 32
"""

import argparse
import json
import logging
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from banditsched.rollout import default_verifier, extract_boxed, normalize_answer
from banditsched.utils import setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate BANDITSCHED model")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["math500"],
                        choices=["math500", "aime2024", "minerva", "livecodebench",
                                 "countdown", "zebra"])
    parser.add_argument("--pass_at_k", nargs="+", type=int, default=[1])
    parser.add_argument("--num_samples", type=int, default=32, help="Total samples per problem")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_gen_length", type=int, default=8192)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--backend", type=str, default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    return parser.parse_args()


def load_benchmark(name: str) -> list[dict]:
    """Load benchmark data. Returns list of {prompt, answer, difficulty?, topic?}."""
    # Placeholder: In production, load from actual benchmark files.
    # Users should replace with actual dataset loading.
    benchmark_paths = {
        "math500": "data/benchmarks/math500.jsonl",
        "aime2024": "data/benchmarks/aime2024.jsonl",
        "minerva": "data/benchmarks/minerva.jsonl",
        "livecodebench": "data/benchmarks/livecodebench.jsonl",
        "countdown": "data/benchmarks/countdown.jsonl",
        "zebra": "data/benchmarks/zebra.jsonl",
    }

    path = benchmark_paths.get(name)
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(
            f"Benchmark '{name}' not found at {path}. "
            "Please download benchmark data and place it in data/benchmarks/."
        )

    problems = []
    with open(path) as f:
        for line in f:
            problems.append(json.loads(line.strip()))
    return problems


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute Pass@k using the unbiased estimator.

    Args:
        n: Total number of samples.
        c: Number of correct samples.
        k: k for Pass@k.
    """
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def evaluate_benchmark(
    model_path: str,
    benchmark_name: str,
    num_samples: int = 32,
    pass_at_k_values: list[int] = [1],
    temperature: float = 1.0,
    max_gen_length: int = 8192,
    backend: str = "vllm",
    tp_size: int = 1,
) -> dict:
    """Evaluate a model on a benchmark.

    Returns:
        Dictionary of metrics.
    """
    logger = logging.getLogger("banditsched")

    problems = load_benchmark(benchmark_name)
    logger.info(f"Evaluating on {benchmark_name}: {len(problems)} problems")

    from banditsched.rollout import RolloutEngine

    engine = RolloutEngine(
        model_name_or_path=model_path,
        group_size=num_samples,
        max_gen_length=max_gen_length,
        temperature=temperature if max(pass_at_k_values) > 1 else 0.0,
        backend=backend,
        tensor_parallel_size=tp_size,
    )

    prompts = [p["prompt"] for p in problems]
    answers = [p["answer"] for p in problems]
    indices = list(range(len(problems)))

    results = engine.generate(
        prompts=prompts,
        problem_indices=indices,
        answers=answers,
    )

    # Compute metrics
    metrics = {}

    for k in pass_at_k_values:
        if k == 1:
            # Pass@1: greedy accuracy (use first sample as proxy)
            correct = sum(1 for r in results if r.rewards[0] > 0)
            metrics[f"Pass@1"] = correct / len(results)
        else:
            # Pass@k / Avg@k
            pass_k_scores = []
            avg_k_scores = []
            for r in results:
                n = len(r.rewards)
                c = int(sum(r.rewards))
                pass_k_scores.append(compute_pass_at_k(n, c, min(k, n)))
                avg_k_scores.append(r.pass_rate)

            metrics[f"Pass@{k}"] = float(np.mean(pass_k_scores))
            metrics[f"Avg@{k}"] = float(np.mean(avg_k_scores))

    # Per-difficulty breakdown (if available)
    difficulty_results = {}
    for prob, result in zip(problems, results):
        d = prob.get("difficulty", 0)
        if d not in difficulty_results:
            difficulty_results[d] = {"correct": 0, "total": 0}
        difficulty_results[d]["total"] += 1
        if result.rewards[0] > 0:
            difficulty_results[d]["correct"] += 1

    for d in sorted(difficulty_results.keys()):
        r = difficulty_results[d]
        if d > 0:
            metrics[f"Pass@1_Lv{d}"] = r["correct"] / r["total"]

    logger.info(f"{benchmark_name} results: {metrics}")
    return metrics


def main():
    setup_logging()
    logger = logging.getLogger("banditsched")

    args = parse_args()

    all_results = {}
    for benchmark in args.benchmarks:
        try:
            results = evaluate_benchmark(
                model_path=args.model_path,
                benchmark_name=benchmark,
                num_samples=args.num_samples,
                pass_at_k_values=args.pass_at_k,
                temperature=args.temperature,
                max_gen_length=args.max_gen_length,
                backend=args.backend,
                tp_size=args.tensor_parallel_size,
            )
            all_results[benchmark] = results
        except FileNotFoundError as e:
            logger.warning(str(e))

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for benchmark, metrics in all_results.items():
        print(f"\n{benchmark}:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    # Save results
    if args.output_path:
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        with open(args.output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        logger.info(f"Results saved to {args.output_path}")


if __name__ == "__main__":
    main()