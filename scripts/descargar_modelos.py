"""Baja los modelos ya entrenados (release "models" del repositorio, unos 90 MB cada uno).

Quedan en resultados/<corrida>/mejor.pt, donde los buscan los experimentos y los scripts:
  - cnn_stargan_png: réplica en StarGAN, reales JPEG 95 / generadas PNG (corrida 3)
  - cnn_stargan_jpg: réplica en StarGAN, las dos clases en JPEG 95 (corrida 4)
  - cnn_full:        140k Real and Fake Faces, todo el train y regularización (corrida 2)

Sirven para evaluar o predecir sin entrenar. Si un modelo ya está, no lo vuelve a bajar.

Uso:
    python scripts/descargar_modelos.py
"""
import argparse

from gandetect.datasets import descargar_modelos
from gandetect.rutas import RESULTADOS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--destino", default=str(RESULTADOS))
    for ruta in descargar_modelos(p.parse_args().destino):
        print(f"Modelo en {ruta}")


if __name__ == "__main__":
    main()
