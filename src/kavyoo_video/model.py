"""Small baseline network that predicts the next grayscale video frame."""

import torch
from torch import nn


class FramePredictor(nn.Module):
    """Predict frame t+1 from the preceding grayscale frame.

    This intentionally simple baseline learns motion patterns in the synthetic
    dataset. It is not a general-purpose or photorealistic video model.
    """

    def __init__(self, hidden_channels: int = 32) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        return self.network(frame)
