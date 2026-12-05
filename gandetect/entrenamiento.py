"""Entrenamiento de la CNN del paper sobre matrices de co-ocurrencia."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import CooccurrenceDataset, list_split, resolve_data_root, seed_everything
from .detector import save_cnn
from .metrics import plot_history
from .model import CooccurrenceCNN, pick_device
from .rutas import RESULTADOS


@dataclass
class ConfigCNN:
    """Hiperparámetros de una corrida. Los valores por defecto son los del paper,
    salvo la cantidad de imágenes, el corte temprano y el tope de VRAM."""
    datos: str | None = None          # carpeta con train/ valid/ test/ (None = la que bajó descargar_140k.py)
    salida: str = str(RESULTADOS / "cnn")
    epocas: int = 50                  # el paper usa 50
    batch: int = 40                   # el paper usa 40
    lr: float = 1e-4
    max_por_clase: int = 10000        # imágenes de train por clase (0 = todas)
    max_val_por_clase: int = 2000     # imágenes de validación por clase (0 = todas)
    norm: str = "prob"                # normalización de las co-ocurrencias: "prob" o "log"
    dropout: float = 0.0              # en las capas densas (el paper no usa)
    weight_decay: float = 0.0         # L2 con AdamW (el paper no usa)
    paciencia: int = 10               # corta si la pérdida de validación no mejora en tantas épocas (0 = nunca)
    workers: int = 4                  # procesos que calculan co-ocurrencias en paralelo
    dispositivo: str = "auto"         # auto, cuda, cuda:1, cpu o mps
    semilla: int = 0
    max_vram_gb: float = 8.0          # tope de memoria de GPU para el proceso (0 = sin tope)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    """Una pasada por el loader. Con optimizer entrena; sin él, solo evalúa."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    use_amp = scaler is not None
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits.float(), y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * len(y)
            correct += ((logits > 0).float() == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def _write_history(history: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)


def entrenar_cnn(cfg: ConfigCNN) -> dict:
    """Entrena la CNN y guarda en cfg.salida:
    mejor.pt (mejor accuracy de validación), ultimo.pt, historial.csv, curvas.png y config.json.

    Devuelve un resumen con la mejor época y su accuracy de validación.
    """
    seed_everything(cfg.semilla)
    root = resolve_data_root(cfg.datos)
    out = Path(cfg.salida)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.dispositivo)
    if device.type == "cuda" and cfg.max_vram_gb > 0:
        total = torch.cuda.get_device_properties(device).total_memory / 1024**3
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.max_vram_gb / total), device)
        print(f"GPU: {torch.cuda.get_device_name(device)} | tope de VRAM: {cfg.max_vram_gb:.1f} de {total:.0f} GB")

    train_items = list_split(root, "train", cfg.max_por_clase or None, cfg.semilla)
    val_items = list_split(root, "valid", cfg.max_val_por_clase or None, cfg.semilla)
    print(f"Dispositivo: {device} | train: {len(train_items)} | validación: {len(val_items)}")

    loader_kw = dict(batch_size=cfg.batch, num_workers=cfg.workers,
                     pin_memory=device.type == "cuda", persistent_workers=cfg.workers > 0)
    train_dl = DataLoader(CooccurrenceDataset(train_items, cfg.norm), shuffle=True, **loader_kw)
    val_dl = DataLoader(CooccurrenceDataset(val_items, cfg.norm), shuffle=False, **loader_kw)

    model = CooccurrenceCNN(dropout=cfg.dropout).to(device)
    # El paper usa "una variante de descenso por gradiente estocástico adaptativo": usamos Adam
    # (AdamW, que con weight_decay=0 es igual a Adam).
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Lo que necesita el detector para usar el modelo después (se guarda dentro del .pt).
    model_config = {"norm": cfg.norm, "offset": [0, 1], "dropout": cfg.dropout,
                    "weight_decay": cfg.weight_decay, "max_por_clase": cfg.max_por_clase,
                    "semilla": cfg.semilla, "datos": str(root)}
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

    history, best_acc, best_epoch, best_loss, sin_mejora = [], -1.0, 0, float("inf"), 0
    for epoch in range(1, cfg.epocas + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)
        history.append({"epoca": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        mark = ""
        # El mejor modelo se elige por accuracy de validación; el corte temprano mira la pérdida
        # (ver la bitácora, corrida 2, para el porqué).
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            save_cnn(out / "mejor.pt", model, model_config, epoca=epoch, val_acc=va_acc)
            mark = "  <- mejor"
        if va_loss < best_loss:
            best_loss, sin_mejora = va_loss, 0
        else:
            sin_mejora += 1
        print(f"Época {epoch:3d}/{cfg.epocas} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s{mark}", flush=True)

        _write_history(history, out / "historial.csv")
        plot_history(history, out / "curvas.png")
        if cfg.paciencia and sin_mejora >= cfg.paciencia:
            print(f"Corte temprano: la pérdida de validación no mejora hace {cfg.paciencia} épocas "
                  f"(mínimo {best_loss:.4f}).")
            break

    save_cnn(out / "ultimo.pt", model, model_config, epoca=epoch)
    if device.type == "cuda":
        print(f"Pico de VRAM usado: {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB")
    print(f"Listo. Mejor accuracy de validación: {best_acc:.4f} (época {best_epoch}). "
          f"Modelo en {out / 'mejor.pt'}")
    return {"modelo": str(out / "mejor.pt"), "mejor_epoca": best_epoch, "mejor_val_acc": best_acc,
            "epocas_corridas": epoch}
