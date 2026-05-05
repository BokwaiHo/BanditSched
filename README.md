# BANDITSCHED: Contextual Bandits for Data Scheduling in Reasoning Reinforcement Learning

Implementation of the BANDITSCHED framework, which casts RLVR (Reinforcement Learning with Verifiable Rewards) data selection as a non-stationary contextual bandit problem solved via Thompson Sampling with frontier probing.

## Overview

BANDITSCHED dynamically selects training problems whose current pass rates indicate maximum learning potential. It consists of three key components:

1. **Contextual Bandit Formulation** — Each training problem is modeled as an arm with context features encoding pass-rate dynamics, difficulty, and reasoning-pattern embeddings.
2. **Thompson Sampling Selection** — A sliding-window Bayesian linear regression posterior drives exploration-exploitation.
3. **Frontier Probing** — Periodically probes currently-unsolvable but structurally-adjacent problems to detect emerging capabilities early.

## Installation

```bash
pip install -e .
```

### Requirements

- Python >= 3.10
- PyTorch >= 2.1
- Transformers >= 4.40
- vLLM >= 0.4 (for rollout generation)
- numpy, scipy, scikit-learn

## Project Structure

```
banditsched/
├── banditsched/
│   ├── __init__.py
│   ├── bandit.py              # Core Thompson Sampling bandit
│   ├── context.py             # Context feature construction (Eq. 3)
│   ├── reward.py              # Composite reward computation (Eq. 4)
│   ├── frontier.py            # Frontier identification & probing (Eq. 8)
│   ├── scheduler.py           # Main BANDITSCHED scheduler (Algorithm 1)
│   ├── grpo.py                # GRPO trainer with bandit integration
│   ├── embeddings.py          # Reasoning-pattern embedding extraction
│   ├── rollout.py             # Rollout generation utilities
│   ├── utils.py               # Shared utilities
│   └── data.py                # Dataset loading and management
├── configs/
│   ├── default.yaml           # Default hyperparameters
│   └── math_qwen25_3b.yaml   # Example config for Qwen2.5-3B on MATH
├── scripts/
│   ├── train.py               # Main training entry point
│   ├── extract_embeddings.py  # Pre-compute reasoning-pattern embeddings
│   └── evaluate.py            # Evaluation script
├── setup.py
└── README.md
```

## Quick Start

### 1. Extract reasoning-pattern embeddings (one-time)

```bash
python scripts/extract_embeddings.py \
    --model_name Qwen/Qwen2.5-3B \
    --dataset_path data/dapo_math_17k.jsonl \
    --output_path embeddings/qwen25_3b_math.pt \
    --embed_dim 64
```

### 2. Train with BANDITSCHED

```bash
python scripts/train.py --config configs/math_qwen25_3b.yaml
```

### 3. Evaluate

```bash
python scripts/evaluate.py \
    --model_path checkpoints/banditsched_qwen25_3b/ \
    --benchmarks math500 aime2024
```

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_size` (W) | 50 | Sliding window for Bayesian posterior |
| `probe_interval` (K) | 10 | Steps between frontier probes |
| `probe_batch_size` | 8 | Number of frontier problems to probe |
| `similarity_threshold` (τ_sim) | 0.7 | Cosine similarity for frontier ID |
| `pass_rate_low` (p_l) | 0.2 | Lower edge-of-competence threshold |
| `pass_rate_high` (p_h) | 0.8 | Upper edge-of-competence threshold |
| `ema_coeff` (η_p) | 0.3 | Pass-rate EMA coefficient |
| `alpha` (α) | 0.5 | Advantage reward weight |
| `beta` (β) | 0.3 | Edge-of-competence reward weight |
| `gamma` (γ) | 0.2 | Diversity reward weight |
| `regularization` (λ) | 1.0 | Bayesian regression regularization |
