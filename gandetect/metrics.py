"""Métricas y figuras de evaluación."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def compute(y_true, prob, threshold: float = 0.5) -> dict:
    """Métricas para el cliente. Clase positiva = generada (fake)."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)),
        "umbral": threshold,
        "accuracy": float((tp + tn) / len(y_true)),
        # De las fotos REALES, qué fracción marcamos como falsas (el error que más le duele al diario).
        "tasa_falsos_positivos": float(fp / (fp + tn)) if fp + tn else float("nan"),
        # De las GENERADAS, qué fracción detectamos.
        "tasa_deteccion": float(tp / (tp + fn)) if tp + fn else float("nan"),
        # Promedio de los aciertos en cada clase: no se infla cuando una clase es mayoría.
        "accuracy_balanceada": float((tn / (tn + fp) + tp / (tp + fn)) / 2) if fp + tn and tp + fn else float("nan"),
        # Cuando decimos "falsa", qué fracción realmente lo es.
        "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "matriz_confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    out["auc"] = float(roc_auc_score(y_true, prob)) if len(set(y_true)) == 2 else float("nan")
    return out


def umbral_para_tasa_fp(y_true, prob, tasa: float) -> float:
    """El umbral más bajo con el que, como mucho, una fracción `tasa` de las reales queda marcada.

    Se calcula con las reales de validación y después se aplica a prueba: así el umbral no
    se elige mirando las imágenes con las que se informa el resultado.
    """
    reales = np.sort(np.asarray(prob, dtype=float)[np.asarray(y_true) == 0])[::-1]
    k = int(np.floor(tasa * len(reales)))  # cuántas reales se permite marcar
    if k >= len(reales):
        return 0.0
    # Apenas por encima de la (k+1)-ésima probabilidad más alta: quedan marcadas como mucho k.
    return float(np.nextafter(reales[k], np.inf))


def plot_confusion(cm, path: Path, title: str = "") -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["real", "generada"])
    ax.set_yticks([0, 1], ["real", "generada"])
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Verdad")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y_true, prob, path: Path, title: str = "") -> None:
    fpr, tpr, _ = roc_curve(y_true, prob)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, prob):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_xlabel("Tasa de falsos positivos (reales marcadas como IA)")
    ax.set_ylabel("Tasa de detección")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: list[dict], path: Path) -> None:
    ep = [h["epoca"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    a1.plot(ep, [h["train_acc"] for h in history], label="train")
    a1.plot(ep, [h["val_acc"] for h in history], label="validación")
    a1.set_xlabel("Época"); a1.set_ylabel("Accuracy"); a1.legend()
    a2.plot(ep, [h["train_loss"] for h in history], label="train")
    a2.plot(ep, [h["val_loss"] for h in history], label="validación")
    a2.set_xlabel("Época"); a2.set_ylabel("Pérdida"); a2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
