"""CNN del paper (sección "Method", Fig. 2).

conv 32 3x3 + ReLU, conv 32 5x5, max pool,
conv 64 3x3 + ReLU, conv 64 5x5, max pool,
conv 128 3x3 + ReLU, conv 128 5x5, max pool,
densa 256, densa 256, sigmoide.

Decisiones nuestras (el paper no las especifica):
- ReLU también después de cada conv 5x5 y de cada densa.
- Convoluciones sin padding (con 256x256 de entrada, la salida queda en 128x26x26).
- La última capa devuelve un logit; la sigmoide se aplica en la pérdida
  (BCEWithLogitsLoss) o al predecir, que es numéricamente más estable.
"""
from __future__ import annotations

import torch
from torch import nn


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=5), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CooccurrenceCNN(nn.Module):
    def __init__(self, in_channels: int = 3, input_size: int = 256, dropout: float = 0.0):
        super().__init__()
        self.features = nn.Sequential(
            _block(in_channels, 32),
            _block(32, 64),
            _block(64, 128),
        )
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, in_channels, input_size, input_size)).numel()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_flat, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve un logit por imagen (forma (N,)). Positivo = generada (fake)."""
        return self.classifier(self.features(x)).squeeze(1)


def pick_device(name: str = "auto") -> torch.device:
    """Elige el dispositivo. Para CUDA devuelve siempre un índice explícito (cuda:0),
    porque algunas funciones de torch.cuda no aceptan "cuda" a secas."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else name
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return device
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
