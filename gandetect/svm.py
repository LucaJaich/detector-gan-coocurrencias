"""Variante liviana: SVM sobre co-ocurrencias agrupadas (corre en CPU en minutos).

Cada matriz de 256x256 se suma en bloques para quedar en bins x bins (por defecto 32x32),
se pasa a log-probabilidad y se concatenan los 3 canales. Sirve como línea de base
para comparar con la CNN del paper.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import metrics
from .cooccurrence import load_rgb, pooled_features
from .data import list_split, resolve_data_root
from .rutas import RESULTADOS


def featurize(items, bins: int, workers: int):
    X = Parallel(n_jobs=workers)(delayed(lambda p: pooled_features(load_rgb(p), bins))(p) for p, _ in items)
    return np.stack(X), np.array([lab for _, lab in items])


def entrenar_svm(datos: str | None = None, salida: str | Path = RESULTADOS / "svm",
                 max_por_clase: int = 3000, max_test_por_clase: int = 2000, bins: int = 32,
                 C: float = 10.0, workers: int = -1, semilla: int = 0) -> dict:
    """Entrena la SVM, la guarda en <salida>/svm.joblib y devuelve sus métricas en test.

    workers = -1 usa todos los núcleos. max_*_por_clase = 0 usa todas las imágenes.
    """
    root = resolve_data_root(datos)
    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)

    print("Calculando co-ocurrencias de train...")
    Xtr, ytr = featurize(list_split(root, "train", max_por_clase or None, semilla), bins, workers)
    print("Calculando co-ocurrencias de test...")
    Xte, yte = featurize(list_split(root, "test", max_test_por_clase or None, semilla), bins, workers)

    # La SVM da un margen, no una probabilidad: la calibramos para poder usar un umbral en [0, 1].
    svm = CalibratedClassifierCV(SVC(C=C, kernel="rbf"), ensemble=False)
    clf = make_pipeline(StandardScaler(), svm)
    print(f"Entrenando SVM con {len(ytr)} imágenes ({Xtr.shape[1]} características)...")
    clf.fit(Xtr, ytr)

    config = {"bins": bins, "offset": [0, 1], "C": C, "max_por_clase": max_por_clase}
    joblib.dump({"pipeline": clf, "config": config}, out / "svm.joblib")

    prob = clf.predict_proba(Xte)[:, 1]
    res = metrics.compute(yte, prob)
    (out / "metricas_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    metrics.plot_confusion(res["matriz_confusion"], out / "matriz_confusion_test.png", "SVM · test")
    metrics.plot_roc(yte, prob, out / "roc_test.png", "SVM · test")
    print(f"Test: accuracy {res['accuracy']:.4f} | AUC {res['auc']:.4f} | "
          f"reales marcadas como IA {res['tasa_falsos_positivos']:.4f}")
    print(f"Modelo en {out / 'svm.joblib'}")
    return res
