"""Prueba de humo: verifica que la instalación funciona, sin bajar el dataset.

Arma un dataset sintético chico en datos/sintetico/ y corre todo el flujo
(entrenar 2 épocas, evaluar, SVM, predecir). Los números NO significan nada:
solo sirve para ver que en una máquina nueva todo corre de punta a punta.

    "Reales": recortes de texturas con ruido.
    "Generadas": las mismas texturas achicadas y vueltas a agrandar
    (imita el sobremuestreo de los generadores, que deja huella en la co-ocurrencia).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE / "datos" / "sintetico"
OUT = HERE / "resultados" / "prueba_rapida"


def make_image(rng: np.random.Generator, fake: bool, size: int = 128) -> Image.Image:
    # Textura suave aleatoria + ruido de sensor.
    base = rng.normal(0, 1, (size // 8, size // 8, 3))
    img = Image.fromarray(np.uint8(np.clip(128 + 40 * base, 0, 255))).resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 6, (size, size, 3))
    img = Image.fromarray(np.uint8(np.clip(arr, 0, 255)))
    if fake:
        img = img.resize((size // 2, size // 2), Image.BILINEAR).resize((size, size), Image.NEAREST)
    return img


def build_dataset(n_per_class: dict[str, int]) -> None:
    rng = np.random.default_rng(0)
    if ROOT.exists():
        shutil.rmtree(ROOT)
    for split, n in n_per_class.items():
        for cls in ("real", "fake"):
            d = ROOT / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                make_image(rng, cls == "fake").save(d / f"{i:04d}.png")


def run(*cmd: str) -> None:
    print("\n$ python " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], cwd=HERE, check=True)


def main():
    build_dataset({"train": 60, "valid": 20, "test": 20})
    data = str(ROOT)
    run("entrenar.py", "--datos", data, "--salida", str(OUT / "cnn"), "--epocas", "2",
        "--batch", "16", "--workers", "2", "--max-vram-gb", "2")
    run("evaluar.py", "--modelo", str(OUT / "cnn" / "mejor.pt"), "--datos", data, "--workers", "2")
    run("evaluar.py", "--modelo", str(OUT / "cnn" / "mejor.pt"), "--datos", data, "--workers", "2",
        "--jpeg", "75", "--escala", "0.5")
    run("entrenar_svm.py", "--datos", data, "--salida", str(OUT / "svm"), "--workers", "2")
    run("predecir.py", str(ROOT / "test" / "real" / "0000.png"), str(ROOT / "test" / "fake" / "0000.png"),
        "--modelo", str(OUT / "svm" / "svm.joblib"))
    print("\nTodo corrió bien. Ya podés bajar los datos reales con descargar_datos.py")


if __name__ == "__main__":
    main()
