"""Arma el dataset StarGAN del paper (Nataraj et al., 2019, sección Datasets).

- Reales: las 1.999 caras de CelebA que StarGAN separa para test, recortadas a 128x128.
- Falsas: cada una de esas caras pasada por el generador preentrenado de StarGAN con 9 cambios
  (5 atributos y 4 combinaciones) -> 17.991 falsas. Desbalance 1 a 9, como en el paper.
- Split 50/25/25 *por cara*: una cara real y sus 9 falsas van siempre al mismo split.

Necesita haber corrido antes descargar_stargan.py.

Uso:
    python preparar_stargan.py                                  # reales JPEG 95, falsas PNG
    python preparar_stargan.py --formato-real png --salida datos/stargan_png   # las dos en PNG

Resultado: <salida>/{train,valid,test}/{real,fake}/, listo para
    python entrenar.py --datos datos/stargan --max-por-clase 0
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image

from gandetect.model import pick_device
from gandetect.stargan_generator import (EDITS, generate, load_face, load_pretrained,
                                         stargan_test_split, target_labels)

HERE = Path(__file__).resolve().parent


def save(img, path: Path, fmt: str, quality: int) -> None:
    if fmt == "jpg":
        Image.fromarray(img).save(path.with_suffix(".jpg"), quality=quality)
    else:
        Image.fromarray(img).save(path.with_suffix(".png"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--descargas", default="datos/stargan_descargas")
    p.add_argument("--salida", default="datos/stargan")
    p.add_argument("--formato-real", choices=["jpg", "png"], default="jpg")
    p.add_argument("--formato-falsa", choices=["jpg", "png"], default="png")
    p.add_argument("--calidad-jpeg", type=int, default=95)
    p.add_argument("--max-caras", type=int, default=0, help="Usar menos caras, para pruebas (0 = las 1.999)")
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--semilla", type=int, default=0)
    args = p.parse_args()

    root, out = HERE / args.descargas, HERE / args.salida
    if out.exists():
        raise SystemExit(f"{out} ya existe: borrala o elegí otra --salida")
    attr_file = next(root.rglob("list_attr_celeba.txt"))
    images_dir = attr_file.parent / "images"
    device = pick_device(args.dispositivo)
    net = load_pretrained(next(root.rglob("*-G.ckpt")), device)

    faces = stargan_test_split(attr_file)
    if args.max_caras:
        faces = faces[:args.max_caras]

    # Split por cara: mezclamos las caras (con otra semilla, la nuestra) y cortamos 50/25/25.
    order = list(range(len(faces)))
    random.Random(args.semilla).shuffle(order)
    n_tr, n_va = len(faces) // 2, len(faces) // 4
    split_of = {}
    for k, i in enumerate(order):
        split_of[i] = "train" if k < n_tr else "valid" if k < n_tr + n_va else "test"
    for split in ("train", "valid", "test"):
        for c in ("real", "fake"):
            (out / split / c).mkdir(parents=True)

    counts = {s: {"real": 0, "fake": 0} for s in ("train", "valid", "test")}
    for i, (name, orig) in enumerate(faces):
        split = split_of[i]
        stem = Path(name).stem
        face = load_face(images_dir / name)
        save(face, out / split / "real" / stem, args.formato_real, args.calidad_jpeg)
        fakes = generate(net, face, [target_labels(orig, e) for e in EDITS.values()], device)
        for edit, fake in zip(EDITS, fakes):
            save(fake, out / split / "fake" / f"{stem}_{edit}", args.formato_falsa, args.calidad_jpeg)
        counts[split]["real"] += 1
        counts[split]["fake"] += len(fakes)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(faces)} caras", flush=True)

    info = {"caras": len(faces), "cambios": list(EDITS), "formato_real": args.formato_real,
            "formato_falsa": args.formato_falsa, "calidad_jpeg": args.calidad_jpeg,
            "semilla": args.semilla, "cantidades": counts}
    (out / "resumen.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    for s, c in counts.items():
        print(f"{s:5s}: {c['real']} reales, {c['fake']} falsas")
    print(f"Listo en {out}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
