"""Variante liviana: SVM sobre co-ocurrencias agrupadas (corre en CPU en minutos).

Ejemplo:
    python scripts/entrenar_svm.py --max-por-clase 3000

La lógica está en gandetect/svm.py.
"""
import argparse

from gandetect.rutas import RESULTADOS
from gandetect.svm import entrenar_svm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", help="Carpeta con train/ valid/ test/ (por defecto, la del dataset 140k)")
    p.add_argument("--salida", default=str(RESULTADOS / "svm"))
    p.add_argument("--max-por-clase", type=int, default=3000, help="0 = todas")
    p.add_argument("--max-test-por-clase", type=int, default=2000, help="0 = todas")
    p.add_argument("--bins", type=int, default=32, help="Tamaño de la matriz agrupada (divisor de 256)")
    p.add_argument("--C", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=-1, help="-1 = todos los núcleos")
    p.add_argument("--semilla", type=int, default=0)
    entrenar_svm(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
