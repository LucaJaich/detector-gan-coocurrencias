"""Matrices de co-ocurrencia por canal de color (Nataraj et al., 2019).

Para cada canal R, G y B contamos cuántas veces aparece el par de valores
(i, j) entre un píxel y su vecino a una distancia fija (por defecto, el vecino
de la derecha). Cada matriz es de 256x256, así que una imagen RGB da un
tensor de 3x256x256 sin importar el tamaño de la imagen.

El paper no dice cómo normaliza las matrices. Nosotros ofrecemos dos opciones:
- "prob": cuentas / cantidad de pares * 256*256 (el valor medio de una celda
  es 1, y la imagen deja de importar por su tamaño).
- "log":  log(1 + cuentas) / log(1 + cantidad de pares), en [0, 1].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

N_LEVELS = 256
NORMS = ("prob", "log")


def load_rgb(path: str | Path) -> np.ndarray:
    """Lee una imagen como arreglo uint8 HxWx3 (descarta alfa, convierte gris a RGB)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def cooccurrence_counts(img: np.ndarray, offset: tuple[int, int] = (0, 1)) -> np.ndarray:
    """Cuentas crudas de co-ocurrencia, forma (C, 256, 256), dtype int64.

    img: arreglo uint8 HxWxC.
    offset: (dy, dx) entre el píxel y su vecino. (0, 1) = vecino horizontal.
    """
    if img.dtype != np.uint8 or img.ndim != 3:
        raise ValueError("Se espera una imagen uint8 de forma HxWxC")
    dy, dx = offset
    if dy < 0 or dx < 0:
        raise ValueError("El offset debe ser no negativo")
    h, w, c = img.shape
    if dy >= h or dx >= w:
        raise ValueError("La imagen es más chica que el offset")

    a = img[: h - dy, : w - dx, :].astype(np.int64)  # píxel de referencia
    b = img[dy:, dx:, :]                              # su vecino
    out = np.empty((c, N_LEVELS, N_LEVELS), dtype=np.int64)
    for ch in range(c):
        # Codificamos el par (i, j) como un único índice i*256 + j y contamos.
        idx = a[..., ch] * N_LEVELS + b[..., ch]
        out[ch] = np.bincount(idx.ravel(), minlength=N_LEVELS * N_LEVELS).reshape(N_LEVELS, N_LEVELS)
    return out


def normalize(counts: np.ndarray, norm: str = "prob") -> np.ndarray:
    """Normaliza las cuentas por canal. Devuelve float32."""
    n_pairs = counts[0].sum()
    if norm == "prob":
        return (counts / n_pairs * (N_LEVELS * N_LEVELS)).astype(np.float32)
    if norm == "log":
        return (np.log1p(counts) / np.log1p(n_pairs)).astype(np.float32)
    raise ValueError(f"norm debe ser una de {NORMS}")


def cooccurrence_features(img: np.ndarray, offset: tuple[int, int] = (0, 1),
                          norm: str = "prob") -> np.ndarray:
    """Tensor 3x256x256 listo para la CNN."""
    return normalize(cooccurrence_counts(img, offset), norm)


def pooled_features(img: np.ndarray, bins: int = 32, offset: tuple[int, int] = (0, 1)) -> np.ndarray:
    """Vector chico para la variante liviana (SVM).

    Suma las cuentas en bloques de (256/bins)x(256/bins), normaliza por la
    cantidad de pares y aplica log. Con bins=32 da 3*32*32 = 3072 valores.
    """
    if N_LEVELS % bins:
        raise ValueError("bins tiene que dividir a 256")
    counts = cooccurrence_counts(img, offset)
    k = N_LEVELS // bins
    c = counts.shape[0]
    pooled = counts.reshape(c, bins, k, bins, k).sum(axis=(2, 4))
    prob = pooled / counts[0].sum()
    return np.log(prob + 1e-7).astype(np.float32).ravel()
