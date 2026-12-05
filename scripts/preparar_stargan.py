"""Arma el dataset StarGAN del paper: 1.999 caras reales de CelebA y sus 17.991 versiones
generadas con StarGAN, repartidas 50/25/25 por cara. Detalles en gandetect/datasets.py.

Necesita haber corrido antes scripts/descargar_stargan.py.

Uso:
    python scripts/preparar_stargan.py                                                # reales JPEG 95, falsas PNG
    python scripts/preparar_stargan.py --formato-falsa jpg --salida datos/stargan_jpg  # las dos en JPEG 95

Resultado: <salida>/{train,valid,test}/{real,fake}/, listo para
    python scripts/entrenar.py --datos datos/stargan --max-por-clase 0
"""
import argparse

from gandetect.datasets import DESCARGAS_STARGAN, preparar_stargan
from gandetect.rutas import DATOS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--descargas", default=str(DESCARGAS_STARGAN))
    p.add_argument("--salida", default=str(DATOS / "stargan"))
    p.add_argument("--formato-real", choices=["jpg", "png"], default="jpg")
    p.add_argument("--formato-falsa", choices=["jpg", "png"], default="png")
    p.add_argument("--calidad-jpeg", type=int, default=95)
    p.add_argument("--max-caras", type=int, default=0, help="Usar menos caras, para pruebas (0 = las 1.999)")
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--semilla", type=int, default=0)
    preparar_stargan(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
