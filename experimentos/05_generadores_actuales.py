"""Experimento 5: ¿sirve con los generadores de hoy? (informe, sección "¿Sirve con los generadores
de hoy?" y cuadro tab:actuales).

Toma el modelo entrenado en 140k Faces (caras de StyleGAN, 2019) y, sin reentrenarlo, lo prueba con
caras de SFHQ-T2I generadas a partir de texto con FLUX.1 (pro, dev y schnell), SDXL y DALL-E 3.
SFHQ-T2I solo trae caras generadas, así que:
  - recall por generador: fracción de sus caras que el modelo marca como generadas, con umbral 0,5
    y con el umbral que da un FPR de 5% en la validación de 140k;
  - AUC por generador: sus caras contra las reales de prueba de 140k (las mismas de siempre);
  - el FPR no cambia: son las mismas reales de 140k.

Dos variantes, para separar el efecto del generador del efecto del formato:
  - "tal cual": como vienen (1024x1024, JPEG);
  - "igualadas": achicadas a 256x256 y recomprimidas en JPEG 95, como las de 140k.

Pasos (cada uno se saltea si su resultado ya existe, salvo con --rehacer):
  1. Baja el modelo y 140k si faltan, y una muestra de SFHQ-T2I (--n-por-generador caras por
     generador, elegidas al azar con semilla fija; el dataset entero son ~23 GB). Necesita el token
     de Kaggle.
  2. Probabilidades de cada cara en cada variante (resultados/cnn_full/generadores_actuales/).
  3. Guarda resultados/cnn_full/generadores_actuales.json y regenera las tablas del informe.

Uso (desde la raíz del repo):
    python experimentos/05_generadores_actuales.py
    python experimentos/05_generadores_actuales.py --modelo m.pt --datos 140k/ --generadas carpeta/

Con --generadas, cada subcarpeta es un generador.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import tablas_informe
from configuracion import MODELOS, asegurar
from gandetect import metrics
from gandetect.cooccurrence import load_rgb
from gandetect.data import IMG_EXTS
from gandetect.datasets import descargar_sfhq
from gandetect.detector import Detector
from gandetect.evaluacion import cargar_o_evaluar, probabilidades
from gandetect.transforms import WhatsApp

TASA_FP = 0.05  # el umbral se elige en validación para este FPR (como en el experimento 4)
LADO_140K = 256


def variantes(ejemplo: Path) -> dict:
    """"tal cual" y "igualadas" (achicadas al tamaño de 140k y en JPEG 95, como 140k)."""
    lado = min(load_rgb(ejemplo).shape[:2])
    return {"tal cual": None, "igualadas": WhatsApp(jpeg_quality=95, scale=LADO_140K / lado)}


def correr(modelo: Path, datos, generadas: Path, workers: int = 4, dispositivo: str = "auto",
           rehacer: bool = False) -> dict:
    kw = dict(datos=datos, max_por_clase=5000, workers=workers, dispositivo=dispositivo)
    _, y_val, p_val = cargar_o_evaluar(modelo, rehacer, split="valid", **kw)
    _, y_test, p_test = cargar_o_evaluar(modelo, rehacer, split="test", **kw)
    umbrales = {"0,5": 0.5, f"FPR {TASA_FP:.0%}": metrics.umbral_para_tasa_fp(y_val, p_val, TASA_FP)}
    reales = p_test[y_test == 0]

    def fila(nombre, variante, p):
        return {"generador": nombre, "variante": variante, "n": int(len(p)),
                "auc": float(roc_auc_score(np.r_[np.zeros(len(reales)), np.ones(len(p))], np.r_[reales, p])),
                **{f"recall_{k}": float((p >= u).mean()) for k, u in umbrales.items()}}

    # Referencia: las generadas de StyleGAN con las que se entrenó (prueba de 140k).
    filas = [fila("StyleGAN (140k)", "referencia", p_test[y_test == 1])]
    fpr = {k: float((reales >= u).mean()) for k, u in umbrales.items()}

    det = Detector(modelo, dispositivo)
    cache = Path(modelo).parent / "generadores_actuales"
    for carpeta in sorted(d for d in generadas.iterdir() if d.is_dir() and not d.name.startswith("_")):
        rutas = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not rutas:
            continue
        for variante, tf in variantes(rutas[0]).items():
            npy = cache / variante.replace(" ", "_") / f"{carpeta.name}.npy"
            # Se recalcula si cambió la cantidad de caras (por ejemplo, al agrandar la muestra).
            if rehacer or not npy.exists() or len(np.load(npy)) != len(rutas):
                npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(npy, probabilidades(det, rutas, tf, workers=workers))
            filas.append(fila(carpeta.name, variante, np.load(npy)))
            f = filas[-1]
            print(f"  {carpeta.name:14s} {variante:9s} n={f['n']:5d} AUC {f['auc']:.3f} | "
                  + " | ".join(f"recall ({k}) {f[f'recall_{k}']:.3f}" for k in umbrales))

    res = {"modelo": str(modelo), "umbrales": umbrales, "fpr_reales_140k": fpr, "filas": filas}
    salida = Path(modelo).parent / "generadores_actuales.json"
    salida.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"Resultados en {salida}")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", help="En lugar del de 140k del informe, este modelo (.pt o .joblib)...")
    p.add_argument("--datos", help="...con los splits valid y test de esta carpeta (reales y umbral)")
    p.add_argument("--generadas", help="Carpeta con una subcarpeta de imágenes por generador (por defecto, SFHQ-T2I)")
    p.add_argument("--n-por-generador", type=int, default=300, help="Caras de SFHQ-T2I por generador")
    p.add_argument("--rehacer", action="store_true", help="Recalcular aunque haya resultados")
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if args.modelo:
        modelo, datos = Path(args.modelo), args.datos
    else:
        m = MODELOS["140k"]
        asegurar(m)
        modelo, datos = m.ruta, m.datos
    if args.generadas:
        generadas = Path(args.generadas)
    else:
        generadas = descargar_sfhq(args.n_por_generador)

    correr(modelo, datos, generadas, args.workers, args.dispositivo, args.rehacer)
    if not args.modelo:
        tablas_informe.main([])


if __name__ == "__main__":
    main()
