"""Perturbaciones para simular cómo llegan las fotos por WhatsApp.

Sirven para responder la pregunta del cliente: si la foto viene recomprimida
en JPEG y achicada, ¿el detector sigue funcionando?
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    """Recomprime en JPEG con la calidad dada (1-95)."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    """Cambia el tamaño por un factor (0.5 = mitad) con interpolación bilineal."""
    h, w = img.shape[:2]
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    return np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR), dtype=np.uint8)


@dataclass(frozen=True)
class WhatsApp:
    """Primero achica, después recomprime. Es una clase (y no una función local) para que se
    pueda pasar a los procesos del DataLoader: desde Python 3.14 Linux arranca los procesos con
    "forkserver", que necesita serializar todo lo que reciben."""
    jpeg_quality: int | None = None
    scale: float | None = None

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.scale is not None and self.scale != 1.0:
            img = resize(img, self.scale)
        if self.jpeg_quality is not None:
            img = jpeg(img, self.jpeg_quality)
        return img


def build(jpeg_quality: int | None = None, scale: float | None = None) -> WhatsApp | None:
    """Arma la transformación, o None si no hay nada que hacer."""
    if jpeg_quality is None and scale is None:
        return None
    return WhatsApp(jpeg_quality, scale)
