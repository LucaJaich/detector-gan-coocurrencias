"""Baja lo necesario para replicar el experimento StarGAN del paper (unos 1,6 GB, sin cuenta).

- celeba.zip (1,4 GB): caras de CelebA y su archivo de atributos, en la versión que publican
  los autores de StarGAN.
- celeba-128x128-5attributes.zip (197 MB): el generador de StarGAN ya entrenado en CelebA
  con 5 atributos (pelo negro, rubio, castaño, género y edad).

Si un archivo ya está bajado, no lo vuelve a bajar.

Uso:
    python scripts/descargar_stargan.py
"""
import argparse

from gandetect.datasets import DESCARGAS_STARGAN, descargar_stargan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--destino", default=str(DESCARGAS_STARGAN))
    descargar_stargan(p.parse_args().destino)


if __name__ == "__main__":
    main()
