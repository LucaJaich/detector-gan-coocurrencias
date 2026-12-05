"""Diagnóstico: ¿con qué formato y calidad JPEG vienen guardadas las imágenes de cada clase?

    python scripts/diagnostico_jpeg.py --n 300

La lógica está en gandetect/diagnostico.py.
"""
import argparse

from gandetect.diagnostico import diagnosticar_compresion
from gandetect.rutas import RESULTADOS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", help="Carpeta con train/ valid/ test/ (por defecto, la del dataset 140k)")
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=300, help="Imágenes por clase")
    p.add_argument("--salida", default=str(RESULTADOS / "diagnostico_jpeg.json"))
    diagnosticar_compresion(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
