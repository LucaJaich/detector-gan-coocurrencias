"""Lectura del dataset en disco.

Se espera la estructura del dataset "140k Real and Fake Faces":

    <raiz>/train/real/*.jpg   <raiz>/train/fake/*.jpg
    <raiz>/valid/real/*.jpg   <raiz>/valid/fake/*.jpg
    <raiz>/test/real/*.jpg    <raiz>/test/fake/*.jpg

Cualquier otro conjunto de imágenes sirve si se ordena igual (por ejemplo,
imágenes de generadores actuales en <raiz>/test/fake).
Etiquetas: real = 0, fake (generada) = 1.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .cooccurrence import cooccurrence_features, load_rgb
from .rutas import DATOS

CLASSES = {"real": 0, "fake": 1}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_DATA_FILE = DATOS / "ruta_140k.txt"  # lo escribe datasets.descargar_140k


def resolve_data_root(path: str | Path | None) -> Path:
    """Usa la carpeta pedida si vino; si no, la del dataset 140k que dejó scripts/descargar_140k.py."""
    if path:
        root = Path(path)
    elif DEFAULT_DATA_FILE.exists():
        root = Path(DEFAULT_DATA_FILE.read_text().strip())
    else:
        raise SystemExit("No sé dónde están los datos: corré scripts/descargar_140k.py o pasá --datos")
    if not root.exists():
        raise SystemExit(f"No existe la carpeta de datos: {root}")
    return root


def list_split(root: Path, split: str, max_per_class: int | None = None,
               seed: int = 0) -> list[tuple[Path, int]]:
    """Lista (ruta, etiqueta) de un split, con submuestreo balanceado opcional."""
    items: list[tuple[Path, int]] = []
    rng = random.Random(seed)
    for name, label in CLASSES.items():
        folder = root / split / name
        if not folder.is_dir():
            raise SystemExit(f"Falta la carpeta {folder}")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
        if max_per_class and len(files) > max_per_class:
            files = sorted(rng.sample(files, max_per_class))
        items += [(p, label) for p in files]
    return items


class CooccurrenceDataset(Dataset):
    """Calcula las co-ocurrencias al vuelo (son baratas y así no ocupan disco).

    transform: función opcional que recibe y devuelve una imagen uint8 HxWx3,
    útil para simular recompresión JPEG o achicado (tipo WhatsApp).
    """

    def __init__(self, items, norm: str = "prob", offset=(0, 1), transform=None):
        self.items = list(items)
        self.norm = norm
        self.offset = tuple(offset)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = load_rgb(path)
        if self.transform is not None:
            img = self.transform(img)
        x = cooccurrence_features(img, self.offset, self.norm)
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.float32)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
