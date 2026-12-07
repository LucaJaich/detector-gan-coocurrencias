"""Carga un modelo entrenado (CNN o SVM) y lo usa sobre imágenes sueltas."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch

from .cooccurrence import cooccurrence_features, pooled_features
from .model import CooccurrenceCNN, pick_device


def save_cnn(path: Path, model: CooccurrenceCNN, config: dict, **extra) -> None:
    torch.save({"kind": "cnn", "state_dict": model.state_dict(), "config": config, **extra}, path)


def load_cnn(path: str | Path, device: torch.device) -> tuple[CooccurrenceCNN, dict]:
    # weights_only: solo tensores y tipos simples; un .pt bajado de internet no puede ejecutar código.
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = CooccurrenceCNN(dropout=cfg.get("dropout", 0.0)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


class Detector:
    """Interfaz común: predict_proba(img uint8 HxWx3) -> probabilidad de ser generada."""

    def __init__(self, path: str | Path, device: str = "auto"):
        path = Path(path)
        self.path = path
        if path.suffix == ".joblib":
            bundle = joblib.load(path)
            self.kind = "svm"
            self.pipeline = bundle["pipeline"]
            self.config = bundle["config"]
        else:
            self.kind = "cnn"
            self.device = pick_device(device)
            self.model, self.config = load_cnn(path, self.device)
        self.offset = tuple(self.config.get("offset", (0, 1)))

    @torch.no_grad()
    def predict_proba(self, img: np.ndarray) -> float:
        if self.kind == "svm":
            x = pooled_features(img, self.config["bins"], self.offset)[None]
            return float(self.pipeline.predict_proba(x)[0, 1])
        x = cooccurrence_features(img, self.offset, self.config["norm"])
        logit = self.model(torch.from_numpy(x)[None].to(self.device))
        return float(torch.sigmoid(logit)[0])
