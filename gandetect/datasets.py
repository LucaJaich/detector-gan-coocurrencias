"""Descarga y armado de los datasets.

- 140k Real and Fake Faces (Kaggle): caras reales de FFHQ y generadas con StyleGAN, 256x256,
  ya separadas en train / valid / test. Necesita un token de la API de Kaggle (ver README).
- StarGAN (réplica del paper): caras de CelebA + el generador preentrenado de StarGAN. Las caras
  falsas las generamos nosotros con `preparar_stargan`.
"""
from __future__ import annotations

import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import torch
from PIL import Image

from .model import pick_device
from .rutas import DATOS, RESULTADOS
from .stargan_generator import EDITS, generate, load_face, load_pretrained, stargan_test_split, target_labels

DATASET_140K = "xhlulu/140k-real-and-fake-faces"
RUTA_140K = DATOS / "ruta_140k.txt"   # data.resolve_data_root la lee si no se pasa --datos
# SFHQ-T2I: caras generadas a partir de texto con FLUX, SDXL y DALL-E 3 (1024x1024, JPEG).
DATASET_SFHQ = "selfishgene/sfhq-t2i-synthetic-faces-from-text-2-image-models/versions/1"  # versión fija
SFHQ = DATOS / "sfhq_t2i"
DESCARGAS_STARGAN = DATOS / "stargan_descargas"
ARCHIVOS_STARGAN = {
    # Caras de CelebA y su archivo de atributos, en la versión que publican los autores de StarGAN (1,4 GB).
    "celeba.zip": "https://www.dropbox.com/s/d1kjpkqklf0uw77/celeba.zip?dl=1",
    # Generador de StarGAN ya entrenado en CelebA con 5 atributos (197 MB).
    "celeba-128x128-5attributes.zip": "https://www.dropbox.com/s/7e966qq0nlxwte4/celeba-128x128-5attributes.zip?dl=1",
}

# Modelos ya entrenados (release "models" del repositorio): archivo publicado -> carpeta en resultados/.
URL_MODELOS = "https://github.com/LucaJaich/detector-gan-coocurrencias/releases/download/models/"
MODELOS_PUBLICADOS = {
    "cnn_startgan_png.pt": "cnn_stargan_png",   # corrida 3 (el nombre publicado tiene una errata)
    "cnn_stargan_jpg.pt": "cnn_stargan_jpg",    # corrida 4
    "cnn_stylegan.pt": "cnn_full",              # corrida 2 (140k Faces)
}


# --------------------------------------------------------------------------- 140k Real and Fake Faces

def _find_split_root(base: Path) -> Path:
    """Busca la carpeta que contiene train/ valid/ test/ dentro de la descarga."""
    for d in [base, *base.rglob("*")]:
        if d.is_dir() and all((d / s / c).is_dir() for s in ("train", "valid", "test") for c in ("real", "fake")):
            return d
    raise SystemExit(f"No encontré train/valid/test con real/fake dentro de {base}")


def descargar_140k() -> Path:
    """Baja el dataset con kagglehub (unos 4 GB; si ya está en la caché, no lo vuelve a bajar),
    anota su ruta en datos/ruta_140k.txt y la devuelve."""
    import kagglehub

    print(f"Descargando {DATASET_140K} (puede tardar, son ~4 GB)...")
    root = _find_split_root(Path(kagglehub.dataset_download(DATASET_140K)))
    RUTA_140K.parent.mkdir(parents=True, exist_ok=True)
    RUTA_140K.write_text(str(root))
    for split in ("train", "valid", "test"):
        n = {c: sum(1 for _ in (root / split / c).iterdir()) for c in ("real", "fake")}
        print(f"  {split}: {n['real']} reales, {n['fake']} generadas")
    print(f"Listo. Datos en {root}")
    return root


# --------------------------------------------------------------------------- StarGAN

def _download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"{dest.parent.name}/{dest.name}: ya estaba, no lo bajo de nuevo")
        return
    tmp = dest.with_suffix(".part")  # si se corta a la mitad, no queda un zip roto con el nombre final
    print(f"{dest.parent.name}/{dest.name}: bajando...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    print(f"{dest.parent.name}/{dest.name}: {dest.stat().st_size / 1e6:.0f} MB")


def descargar_stargan(destino: str | Path = DESCARGAS_STARGAN) -> Path:
    """Baja y descomprime las caras de CelebA y el generador de StarGAN (unos 1,6 GB, sin cuenta).
    Lo que ya está bajado no se vuelve a bajar."""
    dest = Path(destino)
    dest.mkdir(parents=True, exist_ok=True)
    for name, url in ARCHIVOS_STARGAN.items():
        zip_path = dest / name
        _download(url, zip_path)
        folder = dest / zip_path.stem
        if not folder.exists():
            print(f"{name}: descomprimiendo...", flush=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(folder)

    # Mostrar qué quedó, para saber dónde está cada cosa antes de generar las falsas.
    images = list(dest.rglob("*.jpg"))
    attrs = list(dest.rglob("list_attr_celeba.txt"))
    gens = list(dest.rglob("*-G.ckpt"))
    print(f"Caras (.jpg): {len(images)}" + (f"  (por ejemplo {images[0].relative_to(dest)})" if images else ""))
    print(f"Archivo de atributos: {attrs[0].relative_to(dest) if attrs else 'NO ENCONTRADO'}")
    print(f"Generador: {gens[0].relative_to(dest) if gens else 'NO ENCONTRADO'}")
    return dest


def _save(img, path: Path, fmt: str, quality: int) -> None:
    if fmt == "jpg":
        Image.fromarray(img).save(path.with_suffix(".jpg"), quality=quality)
    else:
        Image.fromarray(img).save(path.with_suffix(".png"))


@torch.no_grad()
def preparar_stargan(descargas: str | Path = DESCARGAS_STARGAN, salida: str | Path = DATOS / "stargan",
                     formato_real: str = "jpg", formato_falsa: str = "png", calidad_jpeg: int = 95,
                     max_caras: int = 0, dispositivo: str = "auto", semilla: int = 0) -> Path:
    """Arma el dataset StarGAN del paper (Nataraj et al., 2019, sección Datasets).

    - Reales: las 1.999 caras de CelebA que StarGAN separa para test, recortadas a 128x128.
    - Falsas: cada una de esas caras pasada por el generador preentrenado de StarGAN con 9 cambios
      (5 atributos y 4 combinaciones) -> 17.991 falsas. Desbalance 1 a 9, como en el paper.
    - Split 50/25/25 *por cara*: una cara real y sus 9 falsas van siempre al mismo split.

    Resultado: <salida>/{train,valid,test}/{real,fake}/ y <salida>/resumen.json.
    max_caras > 0 usa menos caras (para pruebas).
    """
    root, out = Path(descargas), Path(salida)
    if out.exists():
        raise SystemExit(f"{out} ya existe: borrala o elegí otra salida")
    attr_file = next(root.rglob("list_attr_celeba.txt"))
    images_dir = attr_file.parent / "images"
    device = pick_device(dispositivo)
    net = load_pretrained(next(root.rglob("*-G.ckpt")), device)

    faces = stargan_test_split(attr_file)
    if max_caras:
        faces = faces[:max_caras]

    # Split por cara: mezclamos las caras (con otra semilla, la nuestra) y cortamos 50/25/25.
    order = list(range(len(faces)))
    random.Random(semilla).shuffle(order)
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
        _save(face, out / split / "real" / stem, formato_real, calidad_jpeg)
        fakes = generate(net, face, [target_labels(orig, e) for e in EDITS.values()], device)
        for edit, fake in zip(EDITS, fakes):
            _save(fake, out / split / "fake" / f"{stem}_{edit}", formato_falsa, calidad_jpeg)
        counts[split]["real"] += 1
        counts[split]["fake"] += len(fakes)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(faces)} caras", flush=True)

    info = {"caras": len(faces), "cambios": list(EDITS), "formato_real": formato_real,
            "formato_falsa": formato_falsa, "calidad_jpeg": calidad_jpeg,
            "semilla": semilla, "cantidades": counts}
    (out / "resumen.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    for s, c in counts.items():
        print(f"{s:5s}: {c['real']} reales, {c['fake']} falsas")
    print(f"Listo en {out}")
    return out


# --------------------------------------------------------------------------- modelos entrenados

def descargar_modelos(destino: str | Path = RESULTADOS) -> list[Path]:
    """Baja los modelos entrenados de la release del repositorio (unos 90 MB cada uno) y los deja
    como <destino>/<corrida>/mejor.pt, donde los buscan los experimentos y los scripts.
    Los que ya están no se vuelven a bajar."""
    rutas = []
    for archivo, corrida in MODELOS_PUBLICADOS.items():
        dest = Path(destino) / corrida / "mejor.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        _download(URL_MODELOS + archivo, dest)
        rutas.append(dest)
    return rutas


# --------------------------------------------------------------------------- SFHQ-T2I (generadores actuales)

def descargar_sfhq(n_por_generador: int = 1000, destino: str | Path = SFHQ, semilla: int = 0,
                   workers: int = 4) -> Path:
    """Baja una muestra de SFHQ-T2I: `n_por_generador` caras al azar de cada generador (todas si
    hay menos), a <destino>/<generador>/. El dataset entero son ~122.000 caras y ~23 GB, así que se
    bajan los archivos sueltos que elige el CSV de metadatos. Necesita el token de Kaggle.
    Lo que ya está bajado no se vuelve a bajar."""
    import csv
    import time
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    import kagglehub

    dest = Path(destino)
    por_generador = defaultdict(list)
    with open(kagglehub.dataset_download(DATASET_SFHQ, path="SFHQ_T2I_dataset.csv"), newline="") as f:
        for fila in csv.DictReader(f):
            por_generador[fila["model_used"]].append(fila["image_filename"])

    # Cada generador se mezcla con una semilla fija y se toman las primeras n: así la muestra de
    # 300 es parte de la de 1.000, y se puede agrandar sin rehacer lo bajado.
    listas = {}
    for gen in sorted(por_generador):
        nombres = sorted(por_generador[gen])
        random.Random(f"{semilla}-{gen}").shuffle(nombres)
        listas[gen] = nombres[:n_por_generador]
    # Se baja en ronda (una de cada generador por vez): si se corta, quedan cantidades parejas.
    elegidas = [(gen, lista[i]) for i in range(n_por_generador) for gen, lista in listas.items() if i < len(lista)]
    for gen, lista in listas.items():  # lo que haya de una muestra anterior distinta, se borra
        conservar = set(lista)
        for vieja in (dest / gen).glob("*.jpg"):
            if vieja.name not in conservar:
                vieja.unlink()

    staging = dest / "_descargas"
    def bajar(item):
        gen, nombre = item
        final = dest / gen / nombre
        if final.exists():
            return
        final.parent.mkdir(parents=True, exist_ok=True)
        for intento in range(8):  # Kaggle limita los pedidos por minuto (error 429): esperar y reintentar
            try:
                p = kagglehub.dataset_download(DATASET_SFHQ, path=f"images/images/{nombre}",
                                               output_dir=str(staging / gen))
                shutil.move(p, final)
                return
            except Exception as e:
                if "429" not in str(e) or intento == 7:
                    raise
                time.sleep(15 * 2 ** min(intento, 3))

    faltan = [e for e in elegidas if not (dest / e[0] / e[1]).exists()]
    print(f"SFHQ-T2I: {len(elegidas)} caras elegidas, {len(faltan)} por bajar...", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(bajar, faltan), 1):
            if i % 250 == 0:
                print(f"  {i}/{len(faltan)}", flush=True)
    shutil.rmtree(staging, ignore_errors=True)

    conteo = {gen: sum(1 for _ in (dest / gen).glob("*.jpg")) for gen in sorted(por_generador)}
    (dest / "resumen.json").write_text(json.dumps({"n_por_generador": n_por_generador, "semilla": semilla,
                                                   "caras": conteo}, indent=2))
    print("Caras por generador:", conteo)
    return dest
