"""Evaluación de un modelo (CNN o SVM) en un split, con perturbaciones opcionales."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import metrics, transforms
from .cooccurrence import load_rgb
from .data import CooccurrenceDataset, list_split, resolve_data_root
from .detector import Detector


def nombre_evaluacion(split: str = "test", jpeg: int | None = None, escala: float | None = None) -> str:
    """Nombre de la carpeta de resultados: eval_test, eval_test_jpeg75_escala0.5, etc."""
    return "eval_" + split + (f"_jpeg{jpeg}" if jpeg else "") + (f"_escala{escala}" if escala else "")


def probabilidades(det: Detector, rutas: list[Path], transform=None, batch: int = 64,
                   workers: int = 4) -> np.ndarray:
    """Probabilidad de ser generada que da el detector a cada imagen (con `transform` opcional)."""
    if det.kind == "cnn":
        ds = CooccurrenceDataset([(r, 0) for r in rutas], det.config["norm"], det.offset, transform)
        probs = []
        with torch.no_grad():
            for x, _ in DataLoader(ds, batch_size=batch, num_workers=workers):
                probs.append(torch.sigmoid(det.model(x.to(det.device))).cpu().numpy())
        return np.concatenate(probs)
    return np.array([det.predict_proba(transform(load_rgb(r)) if transform else load_rgb(r)) for r in rutas])


def evaluar(modelo: str | Path, datos: str | None = None, split: str = "test",
            max_por_clase: int = 5000, jpeg: int | None = None, escala: float | None = None,
            umbral: float = 0.5, salida: str | Path | None = None, batch: int = 64,
            workers: int = 4, dispositivo: str = "auto", semilla: int = 0) -> dict:
    """Evalúa `modelo` (.pt o .joblib) en un split de `datos`.

    jpeg / escala: recomprimen y/o achican cada imagen antes de evaluar (simulan WhatsApp).
    Guarda metricas.json, probabilidades.npy, matriz de confusión y curva ROC en `salida`
    (por defecto, <carpeta del modelo>/eval_<split>[_jpegQ][_escalaS]) y devuelve las métricas.
    """
    root = resolve_data_root(datos)
    items = list_split(root, split, max_por_clase or None, semilla)
    tf = transforms.build(jpeg, escala)
    det = Detector(modelo, dispositivo)

    tag = nombre_evaluacion(split, jpeg, escala)
    out = Path(salida) if salida else Path(modelo).parent / tag
    out.mkdir(parents=True, exist_ok=True)

    y = np.array([lab for _, lab in items])
    prob = probabilidades(det, [pth for pth, _ in items], tf, batch, workers)

    res = metrics.compute(y, prob, umbral)
    res.update({"modelo": str(modelo), "datos": str(root), "split": split, "jpeg": jpeg, "escala": escala,
                "max_por_clase": max_por_clase})
    (out / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    np.save(out / "probabilidades.npy", np.stack([y, prob], axis=1))
    metrics.plot_confusion(res["matriz_confusion"], out / "matriz_confusion.png", tag)
    if len(set(y)) == 2:
        metrics.plot_roc(y, prob, out / "roc.png", tag)

    print(f"{tag}: n={res['n']} | accuracy {res['accuracy']:.4f} | AUC {res['auc']:.4f} | "
          f"FPR {res['tasa_falsos_positivos']:.4f} | "
          f"recall {res['tasa_deteccion']:.4f} | precisión {res['precision']:.4f}")
    print(f"Resultados en {out}")
    return res


def cargar_o_evaluar(modelo: str | Path, rehacer: bool = False, **kwargs) -> tuple[dict, np.ndarray, np.ndarray]:
    """Como `evaluar`, pero si esa evaluación ya está en disco la lee en lugar de repetirla.

    Devuelve (métricas, etiquetas, probabilidades). Los experimentos la usan para no volver a
    pasar miles de imágenes por el modelo cada vez que se regenera una tabla o una figura.
    """
    out = kwargs.get("salida") or Path(modelo).parent / nombre_evaluacion(
        kwargs.get("split", "test"), kwargs.get("jpeg"), kwargs.get("escala"))
    out = Path(out)
    if rehacer or not (out / "probabilidades.npy").exists():
        evaluar(modelo, **kwargs)
    yp = np.load(out / "probabilidades.npy")
    return json.loads((out / "metricas.json").read_text()), yp[:, 0].astype(int), yp[:, 1]
