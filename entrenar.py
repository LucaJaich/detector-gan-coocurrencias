"""Entrena la CNN del paper sobre matrices de co-ocurrencia.

Ejemplo:
    python entrenar.py --max-por-clase 10000 --epocas 20
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from gandetect.data import CooccurrenceDataset, list_split, resolve_data_root, seed_everything
from gandetect.detector import save_cnn
from gandetect.metrics import plot_history
from gandetect.model import CooccurrenceCNN, pick_device


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", help="Carpeta con train/ valid/ test/ (por defecto, la que bajó descargar_datos.py)")
    p.add_argument("--salida", default="resultados/cnn", help="Dónde guardar modelo, historial y curvas")
    p.add_argument("--epocas", type=int, default=50, help="El paper usa 50")
    p.add_argument("--batch", type=int, default=40, help="El paper usa 40")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-por-clase", type=int, default=10000, help="Imágenes de train por clase (0 = todas)")
    p.add_argument("--max-val-por-clase", type=int, default=2000, help="Imágenes de validación por clase (0 = todas)")
    p.add_argument("--norm", choices=["prob", "log"], default="prob", help="Normalización de las co-ocurrencias")
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout en las capas densas (el paper no usa)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="Regularización L2 (AdamW). El paper no usa")
    p.add_argument("--paciencia", type=int, default=10,
                   help="Corta si la pérdida de validación no mejora en tantas épocas (0 = nunca corta)")
    p.add_argument("--workers", type=int, default=4, help="Procesos que calculan co-ocurrencias en paralelo")
    p.add_argument("--dispositivo", default="auto", help="auto, cuda, cpu o mps")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--max-vram-gb", type=float, default=8.0,
                   help="Tope de memoria de GPU para este proceso (la GPU puede estar compartida). 0 = sin tope")
    return p.parse_args()


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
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


def main():
    args = parse_args()
    seed_everything(args.semilla)
    root = resolve_data_root(args.datos)
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.dispositivo)
    if device.type == "cuda" and args.max_vram_gb > 0:
        total = torch.cuda.get_device_properties(device).total_memory / 1024**3
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb / total), device)
        print(f"GPU: {torch.cuda.get_device_name(device)} | tope de VRAM: {args.max_vram_gb:.1f} de {total:.0f} GB")

    train_items = list_split(root, "train", args.max_por_clase or None, args.semilla)
    val_items = list_split(root, "valid", args.max_val_por_clase or None, args.semilla)
    print(f"Dispositivo: {device} | train: {len(train_items)} | validación: {len(val_items)}")

    loader_kw = dict(batch_size=args.batch, num_workers=args.workers,
                     pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_dl = DataLoader(CooccurrenceDataset(train_items, args.norm), shuffle=True, **loader_kw)
    val_dl = DataLoader(CooccurrenceDataset(val_items, args.norm), shuffle=False, **loader_kw)

    model = CooccurrenceCNN(dropout=args.dropout).to(device)
    # El paper usa "una variante de descenso por gradiente estocástico adaptativo": usamos Adam
    # (AdamW, que con weight_decay=0 es igual a Adam).
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    config = {"norm": args.norm, "offset": [0, 1], "dropout": args.dropout, "weight_decay": args.weight_decay,
              "max_por_clase": args.max_por_clase, "semilla": args.semilla, "datos": str(root)}
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    history, best_acc, best_loss, sin_mejora = [], -1.0, float("inf"), 0
    for epoch in range(1, args.epocas + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)
        history.append({"epoca": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            save_cnn(out / "mejor.pt", model, config, epoca=epoch, val_acc=va_acc)
            mark = "  <- mejor"
        if va_loss < best_loss:
            best_loss, sin_mejora = va_loss, 0
        else:
            sin_mejora += 1
        print(f"Época {epoch:3d}/{args.epocas} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s{mark}", flush=True)

        with open(out / "historial.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=history[0].keys())
            w.writeheader()
            w.writerows(history)
        plot_history(history, out / "curvas.png")
        if args.paciencia and sin_mejora >= args.paciencia:
            print(f"Corte temprano: la pérdida de validación no mejora hace {args.paciencia} épocas "
                  f"(mínimo {best_loss:.4f}).")
            break

    save_cnn(out / "ultimo.pt", model, config, epoca=epoch)
    if device.type == "cuda":
        print(f"Pico de VRAM usado: {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB")
    print(f"Listo. Mejor accuracy de validación: {best_acc:.4f}. Modelo en {out / 'mejor.pt'}")


if __name__ == "__main__":
    main()
