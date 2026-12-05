"""Evalúa un modelo (CNN .pt o SVM .joblib) en un split, con perturbaciones opcionales.

Ejemplos:
    python scripts/evaluar.py --modelo resultados/cnn/mejor.pt
    python scripts/evaluar.py --modelo resultados/cnn/mejor.pt --jpeg 75 --escala 0.5

Guarda metricas.json, probabilidades, matriz de confusión y curva ROC en --salida
(por defecto, junto al modelo). La lógica está en gandetect/evaluacion.py.
"""
import argparse

from gandetect.evaluacion import evaluar
from gandetect.rutas import RESULTADOS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default=str(RESULTADOS / "cnn" / "mejor.pt"))
    p.add_argument("--datos", help="Carpeta con train/ valid/ test/ (por defecto, la del dataset 140k)")
    p.add_argument("--split", default="test")
    p.add_argument("--max-por-clase", type=int, default=5000, help="0 = todas")
    p.add_argument("--jpeg", type=int, help="Recomprimir en JPEG con esta calidad antes de evaluar")
    p.add_argument("--escala", type=float, help="Achicar la imagen por este factor antes de evaluar")
    p.add_argument("--umbral", type=float, default=0.5)
    p.add_argument("--salida", help="Carpeta de resultados (por defecto, junto al modelo)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--semilla", type=int, default=0)
    evaluar(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
