"""Descarga el dataset "140k Real and Fake Faces" de Kaggle (unos 4 GB).

Caras reales (FFHQ) y caras generadas con StyleGAN, 256x256, ya separadas en
train / valid / test.

Necesita una cuenta de Kaggle y su token de API:
  1. En kaggle.com > Settings > API > "Create New Token".
  2. Guardar kaggle.json en ~/.kaggle/ (Windows: C:\\Users\\<usuario>\\.kaggle\\),
     o definir las variables de entorno KAGGLE_USERNAME y KAGGLE_KEY.

Uso:
    python descargar_datos.py
La ruta del dataset queda anotada en datos/ruta_140k.txt y los demás scripts la usan sola.
"""
from __future__ import annotations

from pathlib import Path

DATASET = "xhlulu/140k-real-and-fake-faces"
HERE = Path(__file__).resolve().parent


def find_split_root(base: Path) -> Path:
    """Busca la carpeta que contiene train/ valid/ test/ dentro de la descarga."""
    for d in [base, *base.rglob("*")]:
        if d.is_dir() and all((d / s / c).is_dir() for s in ("train", "valid", "test") for c in ("real", "fake")):
            return d
    raise SystemExit(f"No encontré train/valid/test con real/fake dentro de {base}")


def main():
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("Falta kagglehub: pip install -r requirements.txt")
    print(f"Descargando {DATASET} (puede tardar, son ~4 GB)...")
    base = Path(kagglehub.dataset_download(DATASET))
    root = find_split_root(base)
    (HERE / "datos").mkdir(exist_ok=True)
    (HERE / "datos" / "ruta_140k.txt").write_text(str(root))
    for split in ("train", "valid", "test"):
        n = {c: sum(1 for _ in (root / split / c).iterdir()) for c in ("real", "fake")}
        print(f"  {split}: {n['real']} reales, {n['fake']} generadas")
    print(f"Listo. Datos en {root}")


if __name__ == "__main__":
    main()
