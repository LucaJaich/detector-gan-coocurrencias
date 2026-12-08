"""Experimento 7 (exploratorio): SVM con features de la diagonal de la co-ocurrencia, en 140k Faces.

La saliencia de la CNN (experimento 6) muestra que decide sobre todo por la diferencia j - i entre
un píxel y su vecino, y en segundo lugar por el tono. En lugar de las 196.608 celdas, se resume la
matriz normalizada de cada canal a lo largo de la diagonal:

  A: histograma de diferencias j - i en [-16, 16]                        3 x 33      =  99 features
  B: banda |j - i| <= 8, con el tono (i) agrupado en 8 rangos de 32       3 x 17 x 8  = 408 features
  C: lo mismo con 16 rangos de 16                                         3 x 17 x 16 = 816 features

Cada conjunto pasa a escala logarítmica y se estandariza. Para cada uno se prueba una grilla de SVM:
lineal con C de 0,01 a 10, y RBF con C de 1 a 10.000 y gamma de 0,01 a 1 vez 1/(n.º de features).
Se elige la combinación con mejor AUC en validación y se la evalúa en prueba con el umbral por
defecto (decision_function = 0).

Uso (desde la raíz del repo):
    python experimentos/07_svm_diagonal.py
    python experimentos/07_svm_diagonal.py --n-train 5000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from gandetect import metrics
from gandetect.cooccurrence import N_LEVELS, cooccurrence_counts, load_rgb
from gandetect.data import list_split, resolve_data_root
from gandetect.datasets import RUTA_140K, descargar_140k
from gandetect.rutas import RESULTADOS

MAX_DIF_A, MAX_DIF_BC = 16, 8
EPS = 1e-5  # para el logaritmo de celdas vacías

# Para cada celda (i, j), a qué feature de A, B y C suma (-1 = a ninguna).
_I, _J = np.indices((N_LEVELS, N_LEVELS))
_D = _J - _I


def _indice(max_dif: int, rangos: int | None) -> np.ndarray:
    idx = np.where(np.abs(_D) <= max_dif, _D + max_dif, -1)
    if rangos:
        idx = np.where(idx >= 0, idx * rangos + _I // (N_LEVELS // rangos), -1)
    return idx.ravel()


CONJUNTOS = {
    "A (diferencias, 99)": (_indice(MAX_DIF_A, None), 2 * MAX_DIF_A + 1),
    "B (banda x 8 tonos, 408)": (_indice(MAX_DIF_BC, 8), (2 * MAX_DIF_BC + 1) * 8),
    "C (banda x 16 tonos, 816)": (_indice(MAX_DIF_BC, 16), (2 * MAX_DIF_BC + 1) * 16),
}


def features(path: Path) -> dict[str, np.ndarray]:
    """Las tres representaciones de una imagen, ya en escala logarítmica."""
    counts = cooccurrence_counts(load_rgb(path))
    p = counts.reshape(3, -1) / counts[0].sum()  # fracción de pares por celda
    out = {}
    for nombre, (idx, n) in CONJUNTOS.items():
        ok = idx >= 0
        f = np.stack([np.bincount(idx[ok], weights=p[c][ok], minlength=n) for c in range(3)])
        out[nombre] = np.log(f.ravel() + EPS)
    return out


def matriz(items, workers: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    filas = Parallel(n_jobs=workers)(delayed(features)(p) for p, _ in items)
    return {k: np.stack([f[k] for f in filas]) for k in CONJUNTOS}, np.array([y for _, y in items])


def modelo(kernel: str, C: float, gamma: float | str):
    # Para el kernel lineal, LinearSVC (liblinear): SVC(kernel="linear") tarda muchísimo con C alto.
    if kernel == "linear":
        return LinearSVC(C=C, max_iter=20000)
    return SVC(kernel=kernel, C=C, gamma=gamma, cache_size=2000)


def ajustar(Xtr, ytr, Xva, yva, kernel: str, C: float, gamma: float | str) -> dict:
    clf = modelo(kernel, C, gamma).fit(Xtr, ytr)
    return {"kernel": kernel, "C": C, "gamma": gamma, "auc_val": float(roc_auc_score(yva, clf.decision_function(Xva)))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", help="Por defecto, 140k Faces")
    p.add_argument("--n-train", type=int, default=3000, help="Imágenes de entrenamiento por clase")
    p.add_argument("--n-val", type=int, default=2000, help="Imágenes de validación por clase")
    p.add_argument("--n-test", type=int, default=5000, help="Imágenes de prueba por clase")
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--salida", default=str(RESULTADOS / "svm_diagonal"))
    p.add_argument("--semilla", type=int, default=0)
    args = p.parse_args()

    if not args.datos and not RUTA_140K.exists():
        descargar_140k()
    root = resolve_data_root(args.datos)
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    # Las features se guardan para no recalcularlas si se repite la grilla.
    cache = out / f"features_{args.n_train}_{args.n_val}_{args.n_test}_s{args.semilla}.npz"
    splits = (("train", args.n_train), ("valid", args.n_val), ("test", args.n_test))
    if cache.exists():
        z = np.load(cache)
        datos = {s: ({k: z[f"{s}|{k}"] for k in CONJUNTOS}, z[f"{s}|y"]) for s, _ in splits}
        print(f"Features leídas de {cache}", flush=True)
    else:
        t0 = time.time()
        datos = {s: matriz(list_split(root, s, n, args.semilla), args.workers) for s, n in splits}
        np.savez(cache, **{f"{s}|{k}": X for s, (Xs, _) in datos.items() for k, X in Xs.items()},
                 **{f"{s}|y": y for s, (_, y) in datos.items()})
        print(f"Features calculadas en {time.time() - t0:.0f} s", flush=True)

    resultados = {}
    for nombre in CONJUNTOS:
        sc = StandardScaler().fit(datos["train"][0][nombre])
        Xtr, Xva, Xte = (sc.transform(datos[s][0][nombre]) for s in ("train", "valid", "test"))
        ytr, yva, yte = (datos[s][1] for s in ("train", "valid", "test"))
        g0 = 1.0 / Xtr.shape[1]  # el gamma "scale" de scikit-learn con features estandarizadas
        grilla = [("linear", C, "scale") for C in (0.01, 0.1, 1, 10)]
        # La primera grilla (C <= 100, gamma >= 0,1x) dio el mejor modelo en el borde: se extiende hacia C
        # más alto y gamma más chico.
        grilla += [("rbf", C, g0 * f) for C in (1, 10, 100, 1000, 10000) for f in (0.01, 0.03, 0.1, 0.3, 1)]
        t0 = time.time()
        filas = Parallel(n_jobs=args.workers)(delayed(ajustar)(Xtr, ytr, Xva, yva, *g) for g in grilla)
        mejor = max(filas, key=lambda f: f["auc_val"])
        clf = modelo(mejor["kernel"], mejor["C"], mejor["gamma"]).fit(Xtr, ytr)
        score = clf.decision_function(Xte)
        m = metrics.compute(yte, score, threshold=0.0)  # umbral por defecto de la SVM
        m["auc"] = float(roc_auc_score(yte, score))
        resultados[nombre] = {"mejor": mejor, "prueba": m, "grilla": filas}
        print(f"\n{nombre}: grilla en {time.time() - t0:.0f} s", flush=True)
        for f in sorted(filas, key=lambda f: -f["auc_val"])[:5]:
            g = f["gamma"] if f["kernel"] == "linear" else f"{f['gamma'] / g0:g}x"
            print(f"  {f['kernel']:6s} C={f['C']:<6g} gamma={g:<6s} AUC val {f['auc_val']:.3f}")
        print(f"  Prueba: accuracy {m['accuracy']:.3f} | AUC {m['auc']:.3f} | precisión {m['precision']:.3f} | "
              f"recall {m['tasa_deteccion']:.3f} | FPR {m['tasa_falsos_positivos']:.3f}", flush=True)

    (out / "resultados.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False, default=str))
    print(f"\nResultados en {out / 'resultados.json'}")


if __name__ == "__main__":
    main()
