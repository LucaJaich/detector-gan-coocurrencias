"""Evalúa un modelo en un split, con perturbaciones opcionales (JPEG, achicado).

Ejemplos:
    python evaluar.py --modelo resultados/cnn/mejor.pt
    python evaluar.py --modelo resultados/cnn/mejor.pt --jpeg 75 --escala 0.5
Guarda metricas.json, matriz de confusión y curva ROC en --salida.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gandetect import metrics, transforms
from gandetect.cooccurrence import load_rgb
from gandetect.data import CooccurrenceDataset, list_split, resolve_data_root
from gandetect.detector import Detector


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default="resultados/cnn/mejor.pt")
    p.add_argument("--datos")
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
    args = p.parse_args()

    root = resolve_data_root(args.datos)
    items = list_split(root, args.split, args.max_por_clase or None, args.semilla)
    tf = transforms.build(args.jpeg, args.escala)
    det = Detector(args.modelo, args.dispositivo)

    tag = args.split + (f"_jpeg{args.jpeg}" if args.jpeg else "") + (f"_escala{args.escala}" if args.escala else "")
    out = Path(args.salida) if args.salida else Path(args.modelo).parent / f"eval_{tag}"
    out.mkdir(parents=True, exist_ok=True)

    y = np.array([lab for _, lab in items])
    if det.kind == "cnn":
        ds = CooccurrenceDataset(items, det.config["norm"], det.offset, tf)
        dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
        probs = []
        with torch.no_grad():
            for x, _ in dl:
                probs.append(torch.sigmoid(det.model(x.to(det.device))).cpu().numpy())
        prob = np.concatenate(probs)
    else:
        prob = np.array([det.predict_proba(tf(load_rgb(pth)) if tf else load_rgb(pth)) for pth, _ in items])

    res = metrics.compute(y, prob, args.umbral)
    res.update({"modelo": str(args.modelo), "split": args.split, "jpeg": args.jpeg, "escala": args.escala})
    (out / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    np.save(out / "probabilidades.npy", np.stack([y, prob], axis=1))
    metrics.plot_confusion(res["matriz_confusion"], out / "matriz_confusion.png", tag)
    if len(set(y)) == 2:
        metrics.plot_roc(y, prob, out / "roc.png", tag)

    print(f"{tag}: n={res['n']} | accuracy {res['accuracy']:.4f} | AUC {res['auc']:.4f} | "
          f"reales marcadas como IA {res['tasa_falsos_positivos']:.4f} | "
          f"generadas detectadas {res['tasa_deteccion']:.4f}")
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
