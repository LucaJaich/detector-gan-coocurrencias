"""Prueba de humo: verifica que la instalación funciona, sin bajar ningún dataset.

Arma un dataset sintético chico en datos/sintetico/ y corre todo el flujo con los scripts
(entrenar 2 épocas, evaluar con y sin perturbaciones, SVM, predecir, diagnóstico, los
experimentos de WhatsApp, umbral y generadores actuales sobre el modelo sintético, y las tablas).
Los números NO significan nada: solo sirve para ver que en una máquina nueva todo corre
de punta a punta (1 o 2 minutos en CPU).

    "Reales": recortes de texturas con ruido.
    "Generadas": las mismas texturas achicadas y vueltas a agrandar
    (imita el sobremuestreo de los generadores, que deja huella en la co-ocurrencia).

Uso:
    python tests/test_humo.py      (o `pytest tests/` si está instalado)
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

from gandetect.rutas import DATOS, RAIZ, RESULTADOS

DATOS_SINT = DATOS / "sintetico"
OUT = RESULTADOS / "prueba_humo"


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
    if DATOS_SINT.exists():
        shutil.rmtree(DATOS_SINT)
    for split, n in n_per_class.items():
        for cls in ("real", "fake"):
            d = DATOS_SINT / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                make_image(rng, cls == "fake").save(d / f"{i:04d}.png")


def run(script: str, *args: str) -> None:
    print(f"\n$ python {script} " + " ".join(args), flush=True)
    subprocess.run([sys.executable, str(RAIZ / script), *args], cwd=RAIZ, check=True)


def test_flujo_completo():
    build_dataset({"train": 60, "valid": 20, "test": 20})
    data = str(DATOS_SINT)
    cnn = str(OUT / "cnn" / "mejor.pt")
    svm = str(OUT / "svm" / "svm.joblib")
    run("scripts/entrenar.py", "--datos", data, "--salida", str(OUT / "cnn"), "--epocas", "2",
        "--batch", "16", "--workers", "2", "--max-vram-gb", "2")
    run("scripts/evaluar.py", "--modelo", cnn, "--datos", data, "--workers", "2")
    run("scripts/evaluar.py", "--modelo", cnn, "--datos", data, "--workers", "2", "--jpeg", "75", "--escala", "0.5")
    run("scripts/entrenar_svm.py", "--datos", data, "--salida", str(OUT / "svm"), "--workers", "2")
    run("scripts/evaluar.py", "--modelo", svm, "--datos", data)
    run("scripts/predecir.py", str(DATOS_SINT / "test" / "real" / "0000.png"),
        str(DATOS_SINT / "test" / "fake" / "0000.png"), "--modelo", svm)
    run("scripts/diagnostico_jpeg.py", "--datos", data, "--n", "10", "--salida", str(OUT / "diagnostico.json"))
    run("experimentos/03_whatsapp.py", "--modelo", cnn, "--datos", data, "--workers", "2",
        "--figura", str(OUT / "whatsapp.png"))
    run("experimentos/04_umbral.py", "--modelo", cnn, "--datos", data, "--workers", "2",
        "--figura", str(OUT / "umbral.png"))
    # Generadores actuales: cada subcarpeta de test/ hace de "generador".
    run("experimentos/05_generadores_actuales.py", "--modelo", cnn, "--datos", data,
        "--generadas", str(DATOS_SINT / "test"), "--workers", "2")
    run("experimentos/08_frecuencias.py", "--datos", data, "--figuras", str(OUT / "figs"),
        "--salida", str(OUT / "frecuencias"))
    # Las corridas del sintético no son las del informe: las tablas salen con \falta, pero se generan.
    run("experimentos/tablas_informe.py", "--resultados", str(OUT), "--salida", str(OUT / "tablas"))

    assert (OUT / "cnn" / "eval_test" / "metricas.json").exists()
    assert (OUT / "cnn" / "eval_test_jpeg75_escala0.5" / "metricas.json").exists()
    assert (OUT / "svm" / "eval_test" / "metricas.json").exists()
    assert (OUT / "cnn" / "eval_test_jpeg50" / "metricas.json").exists()
    assert (OUT / "cnn" / "umbral.json").exists()
    assert (OUT / "cnn" / "generadores_actuales.json").exists()
    assert (OUT / "whatsapp.png").exists() and (OUT / "umbral.png").exists()
    assert (OUT / "frecuencias" / "metricas.json").exists() and (OUT / "figs" / "frecuencias_ejemplos.png").exists()
    for tabla in ("stargan", "general", "whatsapp", "umbral", "actuales"):
        assert (OUT / "tablas" / f"{tabla}.tex").exists()


if __name__ == "__main__":
    test_flujo_completo()
    print("\nTodo corrió bien. Ya podés bajar los datos (ver README) y correr los experimentos.")
