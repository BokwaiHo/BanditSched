"""Reasoning-pattern embedding extraction.

Extracts e_i for each problem x_i:
1. Encode x_i with the base model to obtain the final hidden state.
2. Apply mean pooling across token positions.
3. Project through a learned linear layer R^h -> R^{d_e}.

The projection is trained once on a proxy task (difficulty + topic prediction)
and frozen throughout RLVR.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

logger = logging.getLogger("banditsched")


class ProjectionHead(nn.Module):
    """Linear projection from model hidden dim to embedding dim."""

    def __init__(self, hidden_dim: int, embed_dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TextDataset(Dataset):
    """Simple dataset wrapping text prompts for embedding extraction."""

    def __init__(self, texts: list[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}


def extract_embeddings(
    model_name: str,
    prompts: list[str],
    embed_dim: int = 64,
    batch_size: int = 32,
    max_length: int = 512,
    device: str = "cuda",
    projection_path: str | None = None,
) -> np.ndarray:
    """Extract reasoning-pattern embeddings for a list of prompts.

    Args:
        model_name: HuggingFace model name (e.g., "Qwen/Qwen2.5-3B").
        prompts: List of problem prompt strings.
        embed_dim: Output embedding dimension (d_e).
        batch_size: Batch size for inference.
        max_length: Max tokenization length.
        device: Device for inference.
        projection_path: Optional path to a pre-trained projection head.

    Returns:
        embeddings: np.ndarray of shape (len(prompts), embed_dim).
    """
    from transformers import AutoModel, AutoTokenizer

    logger.info(f"Loading model {model_name} for embedding extraction...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    hidden_dim = model.config.hidden_size

    # Projection head
    proj = ProjectionHead(hidden_dim, embed_dim).to(device)
    if projection_path and Path(projection_path).exists():
        proj.load_state_dict(torch.load(projection_path, map_location=device, weights_only=True))
        logger.info(f"Loaded projection head from {projection_path}")
    else:
        logger.info("Using randomly initialized projection head (train with proxy task for best results)")
    proj.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = TextDataset(prompts, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_embeddings = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting embeddings"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            hidden_states = outputs.last_hidden_state  # (B, seq_len, hidden_dim)

            # Mean pooling over non-padding tokens
            mask_expanded = attention_mask.unsqueeze(-1).float()  # (B, seq_len, 1)
            summed = (hidden_states * mask_expanded).sum(dim=1)   # (B, hidden_dim)
            counts = mask_expanded.sum(dim=1).clamp(min=1)        # (B, 1)
            pooled = summed / counts                               # (B, hidden_dim)

            # Project to embedding dim
            embeddings = proj(pooled.float())  # (B, embed_dim)
            # L2 normalize
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)

            all_embeddings.append(embeddings.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


def train_projection_head(
    model_name: str,
    prompts: list[str],
    difficulties: list[int],
    topics: list[str],
    embed_dim: int = 64,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: str = "cuda",
    save_path: str = "projection_head.pt",
) -> ProjectionHead:
    """Train the projection head on a proxy task: predicting difficulty and topic.

    This is done once before RLVR training and the projection is frozen.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()  # Freeze the base model

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    hidden_dim = model.config.hidden_size
    proj = ProjectionHead(hidden_dim, embed_dim).to(device)

    # Simple proxy heads on top of the projection
    unique_topics = sorted(set(topics))
    topic_to_idx = {t: i for i, t in enumerate(unique_topics)}
    difficulty_head = nn.Linear(embed_dim, 5).to(device)   # 5 difficulty levels
    topic_head = nn.Linear(embed_dim, len(unique_topics)).to(device)

    optimizer = torch.optim.Adam(
        list(proj.parameters()) + list(difficulty_head.parameters()) + list(topic_head.parameters()),
        lr=lr,
    )
    ce_loss = nn.CrossEntropyLoss()

    dataset = TextDataset(prompts, tokenizer, max_length=512)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    diff_tensor = torch.tensor([d - 1 for d in difficulties], dtype=torch.long)  # 0-indexed
    topic_tensor = torch.tensor([topic_to_idx[t] for t in topics], dtype=torch.long)

    for epoch in range(epochs):
        total_loss = 0.0
        n_batches = 0
        for batch_idx, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            start = batch_idx * batch_size
            end = min(start + batch_size, len(prompts))

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                hidden = outputs.last_hidden_state
                mask_exp = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask_exp).sum(1) / mask_exp.sum(1).clamp(min=1)

            emb = proj(pooled.float())

            d_labels = diff_tensor[start:end].to(device)
            t_labels = topic_tensor[start:end].to(device)

            actual_bs = emb.size(0)
            d_labels = d_labels[:actual_bs]
            t_labels = t_labels[:actual_bs]

            loss = ce_loss(difficulty_head(emb), d_labels) + ce_loss(topic_head(emb), t_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        logger.info(f"Projection training epoch {epoch + 1}/{epochs}, loss={total_loss / max(1, n_batches):.4f}")

    torch.save(proj.state_dict(), save_path)
    logger.info(f"Saved projection head to {save_path}")

    return proj