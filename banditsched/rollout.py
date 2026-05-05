"""Rollout generation utilities for BANDITSCHED.

Wraps vLLM (or a fallback HuggingFace generate) for sampling G responses
per prompt and computing binary rewards via verifiers.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("banditsched")


@dataclass
class RolloutResult:
    """Result of rolling out G responses for a single prompt."""

    problem_idx: int
    prompt: str
    responses: list[str]
    rewards: list[float]       # Binary: 0 or 1
    pass_rate: float           # r̄_i = mean(rewards)
    advantages: list[float]    # Â^(g)_i per response
    mean_advantage_magnitude: float  # |Ā_i|

    @property
    def num_correct(self) -> int:
        return int(sum(self.rewards))


def compute_grpo_advantages(rewards: list[float], epsilon: float = 1e-6) -> list[float]:
    """Compute group-relative advantages.

    Â^(g)_i = (r^(g)_i - r̄_i) / max(σ(r_i), ε)
    """
    r = np.array(rewards)
    r_mean = r.mean()
    r_std = r.std()
    advantages = (r - r_mean) / max(r_std, epsilon)
    return advantages.tolist()


def compute_mean_advantage_magnitude(advantages: list[float]) -> float:
    """Compute |Ā_i| — the mean absolute advantage."""
    return float(np.mean(np.abs(advantages)))


class RolloutEngine:
    """Generates rollouts for a batch of prompts.

    Supports two backends:
    - vLLM (fast, recommended for training)
    - HuggingFace generate (fallback)
    """

    def __init__(
        self,
        model_name_or_path: str,
        group_size: int = 16,
        max_gen_length: int = 8192,
        temperature: float = 1.0,
        top_p: float = 0.95,
        backend: str = "vllm",
        tensor_parallel_size: int = 1,
    ):
        self.group_size = group_size
        self.max_gen_length = max_gen_length
        self.temperature = temperature
        self.top_p = top_p
        self.backend = backend

        if backend == "vllm":
            self._init_vllm(model_name_or_path, tensor_parallel_size)
        else:
            self._init_hf(model_name_or_path)

    def _init_vllm(self, model_name_or_path: str, tp_size: int):
        try:
            from vllm import LLM, SamplingParams
            self._llm = LLM(
                model=model_name_or_path,
                tensor_parallel_size=tp_size,
                trust_remote_code=True,
                max_model_len=self.max_gen_length + 512,
            )
            self._sampling_params = SamplingParams(
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_gen_length,
                n=self.group_size,
            )
            logger.info(f"Initialized vLLM with {model_name_or_path}, tp={tp_size}")
        except ImportError:
            logger.warning("vLLM not available, falling back to HF generate")
            self.backend = "hf"
            self._init_hf(model_name_or_path)

    def _init_hf(self, model_name_or_path: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, trust_remote_code=True, torch_dtype="auto", device_map="auto"
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        logger.info(f"Initialized HF model {model_name_or_path}")

    def generate(
        self,
        prompts: list[str],
        problem_indices: list[int],
        answers: list[str],
        verifier_fn=None,
    ) -> list[RolloutResult]:
        """Generate G rollouts per prompt and compute rewards.

        Args:
            prompts: List of prompt strings.
            problem_indices: Corresponding problem indices.
            answers: Ground-truth answers for verification.
            verifier_fn: Optional custom verifier. Defaults to exact-match.

        Returns:
            List of RolloutResult, one per prompt.
        """
        if verifier_fn is None:
            verifier_fn = default_verifier

        # Generate responses
        if self.backend == "vllm":
            all_responses = self._generate_vllm(prompts)
        else:
            all_responses = self._generate_hf(prompts)

        # Compute rewards and advantages
        results = []
        for i, (prompt, idx, answer) in enumerate(zip(prompts, problem_indices, answers)):
            responses = all_responses[i]
            rewards = [verifier_fn(resp, answer) for resp in responses]
            advantages = compute_grpo_advantages(rewards)
            mag = compute_mean_advantage_magnitude(advantages)

            results.append(RolloutResult(
                problem_idx=idx,
                prompt=prompt,
                responses=responses,
                rewards=rewards,
                pass_rate=float(np.mean(rewards)),
                advantages=advantages,
                mean_advantage_magnitude=mag,
            ))

        return results

    def _generate_vllm(self, prompts: list[str]) -> list[list[str]]:
        outputs = self._llm.generate(prompts, self._sampling_params)
        return [[o.text for o in output.outputs] for output in outputs]

    def _generate_hf(self, prompts: list[str]) -> list[list[str]]:
        import torch
        all_responses = []
        for prompt in prompts:
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            responses = []
            for _ in range(self.group_size):
                with torch.no_grad():
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=self.max_gen_length,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        do_sample=True,
                    )
                text = self._tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                responses.append(text)
            all_responses.append(responses)
        return all_responses

    def update_model(self, model_name_or_path: str) -> None:
        """Reload the model after a checkpoint save (for vLLM weight sync)."""
        if self.backend == "vllm":
            self._init_vllm(model_name_or_path, self._llm.llm_engine.parallel_config.tensor_parallel_size)
        else:
            self._init_hf(model_name_or_path)


def default_verifier(response: str, answer: str) -> float:
    """Simple exact-match verifier with basic normalization.

    For production, replace with math-specific (e.g., sympy-based) or
    code-specific (e.g., test-case execution) verifiers.
    """
    # Extract boxed answer if present
    boxed = extract_boxed(response)
    if boxed is not None:
        response_answer = normalize_answer(boxed)
    else:
        response_answer = normalize_answer(response.strip().split("\n")[-1])

    target = normalize_answer(answer)
    return 1.0 if response_answer == target else 0.0


def extract_boxed(text: str) -> str | None:
    """Extract content from \\boxed{...}."""
    pattern = r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
    matches = re.findall(pattern, text)
    return matches[-1] if matches else None


def normalize_answer(text: str) -> str:
    """Normalize an answer string for comparison."""
    text = text.strip()
    text = text.replace(" ", "")
    text = text.lower()
    # Remove trailing period
    if text.endswith("."):
        text = text[:-1]
    return text