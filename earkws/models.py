"""Model registry: name -> network. Every network maps its input to ``(logits, stats)``."""
from __future__ import annotations

import torch.nn as nn

from .baselines import CNNBaseline, LSTMBaseline
from .config import NetConfig
from .snn import DeepSNN, MediumSNN, ShallowSNN

DESCRIPTIONS = {
    "shallow": "Model 1 - auditory nerve (shallow SNN)",
    "medium": "Model 2 - primary cortex (medium SNN)",
    "deep": "Model 3 - cortical hierarchy (deep SNN)",
    "cnn": "non-spiking CNN baseline",
    "lstm": "non-spiking BiLSTM baseline (diagram Path C)",
}


def build_model(name: str, n_in: int, n_classes: int, cfg: NetConfig) -> nn.Module:
    if name == "shallow":
        return ShallowSNN(n_in, n_classes, cfg)
    if name == "medium":
        return MediumSNN(n_in, n_classes, cfg)
    if name == "deep":
        return DeepSNN(n_in, n_classes, cfg)
    if name == "cnn":
        return CNNBaseline(n_in, n_classes, cfg.cnn_channels, cfg.baseline_dropout)
    if name == "lstm":
        return LSTMBaseline(n_in, n_classes, cfg.lstm_hidden, cfg.lstm_layers, cfg.baseline_dropout)
    raise ValueError(f"unknown model {name!r}; choose from {list(DESCRIPTIONS)}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
