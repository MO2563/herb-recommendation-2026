"""Final neural recommender: binary symptom multi-hot -> 805 herb logits."""
from __future__ import annotations

import torch
import torch.nn as nn


class SymptomMLP(nn.Module):
    """A compact symptom-set encoder followed by a multi-label classification head.

    The input is a 390-dimensional binary symptom indicator. The hidden layers
    learn symptom interactions; the output contains independent logits for all
    805 candidate herbs. Input features are never changed by the model.
    """

    def __init__(
        self,
        n_in: int = 390,
        n_out: int = 805,
        hidden: tuple[int, ...] = (768, 512),
        dropout: float = 0.35,
        norm: str = "layernorm",
        input_dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if norm == "layernorm":
                layers.append(nn.LayerNorm(h))
            elif norm == "batchnorm":
                layers.append(nn.BatchNorm1d(h))
            elif norm != "none":
                raise ValueError(f"unknown norm: {norm}")
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        self.input_dropout = float(input_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.input_dropout > 0:
            # Feature-level (whole-symptom) dropout for sparse binary inputs.
            keep = (torch.rand_like(x) >= self.input_dropout).float()
            x = x * keep / (1.0 - self.input_dropout)
        return self.net(x)
