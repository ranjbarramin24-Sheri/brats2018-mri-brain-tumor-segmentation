"""Standalone, checkpoint-compatible Figure 7 CNN from the saved BraTS reconstruction."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


FEATURE_IDS = (1, 2, 4, 11, 14, 15, 16, 17)


class Figure7CNN(nn.Module):
    """Classify one candidate object from eight ordered, standardized features."""

    def __init__(self, dropout: float = 0.20):
        super().__init__()
        self.upper = self._branch((1, 8, 8, 16, 16))
        self.lower = self._branch((1, 8, 16, 32, 64))
        self.upper_pool = nn.MaxPool1d(4, stride=1)
        self.lower_pool = nn.MaxPool1d(4, stride=1)
        self.output = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(400, 2))

    @staticmethod
    def _branch(channels):
        return nn.ModuleList(nn.Sequential(nn.Conv1d(a, b, kernel_size=3, padding=1), nn.ReLU())
                             for a, b in zip(channels, channels[1:]))

    @staticmethod
    def _route(branch, pooling, features):
        x = branch[0](features)
        x = branch[1](x)
        x = branch[2](x)
        return branch[3](pooling(x))

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != len(FEATURE_IDS):
            raise ValueError('Expected one row of eight ordered features per candidate.')
        signal = features.unsqueeze(1)
        upper = self._route(self.upper, self.upper_pool, signal)
        lower = self._route(self.lower, self.lower_pool, signal)
        return self.output(torch.cat((upper, lower), dim=1))


def load_retrained_checkpoint(path: Path | str):
    """Return the archived network plus the center and scale fitted on its training fold."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if tuple(checkpoint['features']) != FEATURE_IDS:
        raise ValueError('The checkpoint uses a different set or order of candidate features.')
    model = Figure7CNN()
    model.load_state_dict(checkpoint['state'], strict=True)
    center = torch.tensor(checkpoint['center'], dtype=torch.float32)
    scale = torch.tensor(checkpoint['scale'], dtype=torch.float32)
    if center.shape != (8,) or scale.shape != (8,) or not torch.all(torch.isfinite(center) & torch.isfinite(scale) & (scale > 0)):
        raise ValueError('The checkpoint has invalid fold-specific normalization.')
    return model.eval(), center, scale


@torch.inference_mode()
def tumor_probability(model, raw_features, center, scale):
    """Compute class-one probabilities on the supplied fold's original feature scale."""
    return model((raw_features - center) / scale).softmax(dim=1)[:, 1]
