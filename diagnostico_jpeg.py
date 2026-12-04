"""Diagnóstico: ¿cómo vienen comprimidas las imágenes de cada clase?

Lee las tablas de cuantización JPEG de una muestra de imágenes reales y
generadas y estima la calidad JPEG con la que se guardaron. Si las dos clases
tienen calidades distintas, el detector podría estar aprendiendo la compresión
en vez de la huella del generador; si son iguales y bajas, la compresión puede
estar borrando la huella (como en la Tabla 3 del paper).

    python diagnostico_jpeg.py --n 300
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from gandetect.data import list_split, resolve_data_root

# Tabla estándar de luminancia (Anexo K de la norma JPEG), en orden natural.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=float)


def estimate_quality(path: Path) -> tuple[str, int | None, tuple[int, int]]:
    """Devuelve (formato, calidad estimada o None, tamaño)."""
    with Image.open(path) as im:
        size = im.size
        if im.format != "JPEG" or not getattr(im, "quantization", None):
            return im.format, None, size
        q = np.array(im.quantization[0], dtype=float)
    # Pillow devuelve las tablas en orden natural; invertimos la fórmula de escala de libjpeg.
    scale = float(np.mean(q * 100 / STD_LUMA))
    quality = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return "JPEG", int(round(np.clip(quality, 1, 100))), size


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos")
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=300, help="Imágenes por clase")
    p.add_argument("--salida", default="resultados/diagnostico_jpeg.json")
    args = p.parse_args()

    items = list_split(resolve_data_root(args.datos), args.split, args.n, seed=0)
    report = {}
    for name, label in (("real", 0), ("fake", 1)):
        fmts, quals, sizes = Counter(), Counter(), Counter()
        for path, lab in items:
            if lab != label:
                continue
            fmt, q, size = estimate_quality(path)
            fmts[fmt] += 1
            sizes[f"{size[0]}x{size[1]}"] += 1
            if q is not None:
                quals[q] += 1
        report[name] = {"formatos": dict(fmts), "calidades": dict(sorted(quals.items())),
                        "tamaños": dict(sizes.most_common(5))}
        print(f"{name:5s} | formatos {dict(fmts)} | tamaños {dict(sizes.most_common(3))}")
        print(f"      | calidad JPEG estimada: {dict(quals.most_common(5))}")

    out = Path(args.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Guardado en {out}")


if __name__ == "__main__":
    main()
