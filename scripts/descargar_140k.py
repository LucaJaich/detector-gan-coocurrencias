"""Descarga el dataset "140k Real and Fake Faces" de Kaggle (unos 4 GB).

Caras reales (FFHQ) y caras generadas con StyleGAN, 256x256, ya separadas en train / valid / test.

Necesita una cuenta de Kaggle y su token de API:
  1. En kaggle.com > Settings > API > "Create New Token".
  2. Guardar kaggle.json en ~/.kaggle/ (Windows: C:\\Users\\<usuario>\\.kaggle\\),
     o definir las variables de entorno KAGGLE_USERNAME y KAGGLE_KEY.

Uso:
    python scripts/descargar_140k.py

La ruta del dataset queda anotada en datos/ruta_140k.txt y los demás scripts la usan sola.
"""
import argparse

from gandetect.datasets import descargar_140k

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    descargar_140k()
