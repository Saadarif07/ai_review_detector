"""
model.py
--------
PyTorch Multi-Layer Perceptron (ANN) definition for ReviewGuard AI.

Architecture (Regularized mode):
    Input (TF-IDF + 7 Behavioral Features)
      -> Linear(input_dim, 128) -> BatchNorm1d -> ReLU -> Dropout(0.35)
      -> Linear(128, 64)        -> BatchNorm1d -> ReLU -> Dropout(0.25)
      -> Linear(64, 1)          -> Sigmoid (Probability of Suspicious/Fake)
"""

from typing import Sequence
import torch
import torch.nn as nn


class ReviewGuardANN(nn.Module):
    """Feed-forward Artificial Neural Network (MLP) for binary review authenticity classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout_rates: Sequence[float] = (0.35, 0.25),
        use_batchnorm: bool = True,
        use_dropout: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = list(hidden_dims)
        self.dropout_rates = list(dropout_rates)
        self.use_batchnorm = bool(use_batchnorm)
        self.use_dropout = bool(use_dropout)

        layers: list[nn.Module] = []
        in_features = self.input_dim

        for idx, out_features in enumerate(self.hidden_dims):
            layers.append(nn.Linear(in_features, out_features))
            if self.use_batchnorm:
                layers.append(nn.BatchNorm1d(out_features))
            layers.append(nn.ReLU())
            if self.use_dropout:
                rate = self.dropout_rates[idx] if idx < len(self.dropout_rates) else 0.2
                if rate > 0.0:
                    layers.append(nn.Dropout(p=float(rate)))
            in_features = out_features

        # Output layer maps hidden representation to probability in (0, 1)
        layers.append(nn.Linear(in_features, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning probabilities of shape (batch_size, 1)."""
        return self.network(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters in the network."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
