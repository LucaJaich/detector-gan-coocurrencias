"""Baja lo necesario para replicar el experimento StarGAN del paper (unos 1,6 GB).

- celeba.zip (1,4 GB): caras de CelebA y su archivo de atributos, en la versión que publican
  los autores de StarGAN.
- celeba-128x128-5attributes.zip (197 MB): el generador de StarGAN ya entrenado en CelebA
  con 5 atributos (pelo negro, rubio, castaño, género y edad).

No hace falta cuenta. Si un archivo ya está bajado, no lo vuelve a bajar.

Uso:
    python descargar_stargan.py
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "celeba.zip": "https://www.dropbox.com/s/d1kjpkqklf0uw77/celeba.zip?dl=1",
    "celeba-128x128-5attributes.zip": "https://www.dropbox.com/s/7e966qq0nlxwte4/celeba-128x128-5attributes.zip?dl=1",
}


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"{dest.name}: ya estaba, no lo bajo de nuevo")
        return
    tmp = dest.with_suffix(".part")  # si se corta a la mitad, no queda un zip roto con el nombre final
    print(f"{dest.name}: bajando...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    print(f"{dest.name}: {dest.stat().st_size / 1e6:.0f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--destino", default="datos/stargan_descargas")
    args = p.parse_args()

    dest = HERE / args.destino
    dest.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        zip_path = dest / name
        download(url, zip_path)
        folder = dest / zip_path.stem
        if not folder.exists():
            print(f"{name}: descomprimiendo...", flush=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(folder)

    # Mostrar qué quedó, para saber dónde está cada cosa antes de generar las falsas.
    images = [p for p in dest.rglob("*.jpg")]
    attrs = list(dest.rglob("list_attr_celeba.txt"))
    gens = list(dest.rglob("*-G.ckpt"))
    print()
    print(f"Caras (.jpg): {len(images)}" + (f"  (por ejemplo {images[0].relative_to(dest)})" if images else ""))
    print(f"Archivo de atributos: {attrs[0].relative_to(dest) if attrs else 'NO ENCONTRADO'}")
    print(f"Generador: {gens[0].relative_to(dest) if gens else 'NO ENCONTRADO'}")


if __name__ == "__main__":
    main()
