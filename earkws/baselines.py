"""Non-spiking reference models, fed the same normalised features the spike encoders start from.

- ``CNNBaseline``: the slides' "non-spiking CNN" (a small 2-D CNN over the 32 x 100 log-mel image).
- ``LSTMBaseline``: Path C of the architecture diagram: MelSpectrogram -> 2-layer BiLSTM -> linear.

They return the same ``(logits, stats)`` pair as the SNNs, with empty stats since nothing spikes.
``count_macs`` gives multiply-accumulates per clip, the dense-compute counterpart of SynOps.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class CNNBaseline(nn.Module):
    def __init__(self, n_in: int, n_classes: int, channels=(16, 32, 64, 64), dropout: float = 0.2):
        super().__init__()
        layers, prev = [], 1
        for i, ch in enumerate(channels):
            layers += [nn.Conv2d(prev, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(2))
            prev = ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(prev, n_classes))

    def forward(self, feats: torch.Tensor):            # feats: (B, C, T)
        return self.head(self.features(feats.unsqueeze(1))), {}


class LSTMBaseline(nn.Module):
    def __init__(self, n_in: int, n_classes: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, feats: torch.Tensor):            # feats: (B, C, T)
        h, _ = self.lstm(feats.transpose(1, 2))        # (B, T, 2H)
        return self.fc(self.drop(h.mean(dim=1))), {}


@torch.no_grad()
def count_macs(model: nn.Module, n_in: int, num_steps: int) -> int:
    """Multiply-accumulates for one clip (Conv2d, Linear and LSTM layers; norms/activations ignored)."""
    total = 0

    def conv_hook(m, inp, out):
        nonlocal total
        total += out[0].numel() * (m.in_channels // m.groups) * math.prod(m.kernel_size)

    def linear_hook(m, inp, out):
        nonlocal total
        total += out[0].numel() * m.in_features

    def lstm_hook(m, inp, out):
        nonlocal total
        steps, d, h = inp[0].shape[1], (2 if m.bidirectional else 1), m.hidden_size
        for layer in range(m.num_layers):
            width = m.input_size if layer == 0 else h * d
            total += steps * d * 4 * h * (width + h)

    hooks = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, nn.LSTM):
            hooks.append(mod.register_forward_hook(lstm_hook))
    was_training = model.training
    model.eval()
    model(torch.zeros(1, n_in, num_steps, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return int(total)
