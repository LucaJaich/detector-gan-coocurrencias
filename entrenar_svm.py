"""Variante liviana: SVM sobre co-ocurrencias agrupadas (corre en CPU en minutos).

Cada matriz de 256x256 se suma en bloques para quedar en bins x bins
(por defecto 32x32), se pasa a log-probabilidad y se concatenan los 3 canales.
Sirve como línea de base para comparar con la CNN del paper.

Ejemplo:
    python entrenar_svm.py --max-por-clase 3000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gandetect import metrics
from gandetect.cooccurrence import load_rgb, pooled_features
from gandetect.data import list_split, resolve_data_root


def featurize(items, bins, workers):
    X = Parallel(n_jobs=workers)(delayed(lambda p: pooled_features(load_rgb(p), bins))(p) for p, _ in items)
    return np.stack(X), np.array([lab for _, lab in items])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos")
    p.add_argument("--salida", default="resultados/svm")
    p.add_argument("--max-por-clase", type=int, default=3000)
    p.add_argument("--max-test-por-clase", type=int, default=2000)
    p.add_argument("--bins", type=int, default=32, help="Tamaño de la matriz agrupada (divisor de 256)")
    p.add_argument("--C", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=-1, help="-1 = todos los núcleos")
    p.add_argument("--semilla", type=int, default=0)
    args = p.parse_args()

    root = resolve_data_root(args.datos)
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)

    print("Calculando co-ocurrencias de train...")
    Xtr, ytr = featurize(list_split(root, "train", args.max_por_clase or None, args.semilla), args.bins, args.workers)
    print("Calculando co-ocurrencias de test...")
    Xte, yte = featurize(list_split(root, "test", args.max_test_por_clase or None, args.semilla), args.bins, args.workers)

    # La SVM da un margen, no una probabilidad: la calibramos para poder usar un umbral en [0, 1].
    svm = CalibratedClassifierCV(SVC(C=args.C, kernel="rbf"), ensemble=False)
    clf = make_pipeline(StandardScaler(), svm)
    print(f"Entrenando SVM con {len(ytr)} imágenes ({Xtr.shape[1]} características)...")
    clf.fit(Xtr, ytr)

    config = {"bins": args.bins, "offset": [0, 1], "C": args.C, "max_por_clase": args.max_por_clase}
    joblib.dump({"pipeline": clf, "config": config}, out / "svm.joblib")

    prob = clf.predict_proba(Xte)[:, 1]
    res = metrics.compute(yte, prob)
    (out / "metricas_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    metrics.plot_confusion(res["matriz_confusion"], out / "matriz_confusion_test.png", "SVM · test")
    metrics.plot_roc(yte, prob, out / "roc_test.png", "SVM · test")
    print(f"Test: accuracy {res['accuracy']:.4f} | AUC {res['auc']:.4f} | "
          f"reales marcadas como IA {res['tasa_falsos_positivos']:.4f}")
    print(f"Modelo en {out / 'svm.joblib'}")


if __name__ == "__main__":
    main()
