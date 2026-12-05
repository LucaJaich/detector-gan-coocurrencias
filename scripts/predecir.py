"""Dada una o más imágenes, dice si parecen generadas por IA.

Ejemplos:
    python scripts/predecir.py foto.jpg
    python scripts/predecir.py carpeta_con_fotos/ --modelo resultados/cnn/mejor.pt
    python scripts/predecir.py foto.jpg --modelo resultados/svm/svm.joblib
"""
import argparse
from pathlib import Path

from gandetect.cooccurrence import load_rgb
from gandetect.data import IMG_EXTS
from gandetect.detector import Detector
from gandetect.rutas import RESULTADOS


def iter_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXTS)
        else:
            yield p


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("imagenes", nargs="+", help="Archivos o carpetas")
    p.add_argument("--modelo", default=str(RESULTADOS / "cnn" / "mejor.pt"), help="Modelo .pt (CNN) o .joblib (SVM)")
    p.add_argument("--umbral", type=float, default=0.5, help="Probabilidad a partir de la cual decimos 'generada'")
    p.add_argument("--dispositivo", default="auto")
    args = p.parse_args()

    if not Path(args.modelo).exists():
        raise SystemExit(f"No encuentro el modelo {args.modelo}. Entrená uno con scripts/entrenar.py "
                         "o scripts/entrenar_svm.py")
    det = Detector(args.modelo, args.dispositivo)

    for path in iter_images(args.imagenes):
        try:
            prob = det.predict_proba(load_rgb(path))
        except Exception as e:  # imagen corrupta o formato raro: seguimos con las demás
            print(f"{path}: no se pudo leer ({e})")
            continue
        verdict = "GENERADA POR IA" if prob >= args.umbral else "real"
        print(f"{path}: {verdict}  (prob. IA = {prob:.3f})")


if __name__ == "__main__":
    main()
