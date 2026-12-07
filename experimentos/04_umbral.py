"""Experimento 4: ¿cuántas fotos reales marca como falsas, y cuánto se puede bajar eso? (informe,
sección "¿Cuántas fotos reales marca como falsas?", cuadro tab:umbral; la figura umbral.png queda como detalle).

El modelo da una probabilidad de que la imagen sea generada, y por defecto se la marca como IA si
pasa de 0,5. Para el diario el error caro es acusar a una foto real, así que conviene elegir el
umbral al revés: fijar qué fracción de reales se acepta marcar (10%, 5% o 1%) y ver cuántas
generadas se siguen detectando.

  - El umbral se elige con las reales de VALIDACIÓN y se informa en PRUEBA, para no elegirlo
    mirando las imágenes con las que se mide.
  - Se mide también con las fotos de prueba achicadas al 50% y en JPEG 75 (como en el
    experimento 3), para ver si un umbral elegido con fotos limpias sigue valiendo.
  - "Alertas falsas": de cada 100 fotos marcadas, cuántas son reales, suponiendo que 1 de cada 10
    fotos que llegan es generada (configuracion.PREVALENCIA; es un supuesto nuestro).

Pasos (cada evaluación se saltea si ya está en resultados/, salvo con --rehacer):
  1. Baja los modelos y arma o baja los datasets que falten.
  2. Probabilidades en validación, en prueba y en prueba "tipo WhatsApp".
  3. Elige los umbrales, guarda resultados/<corrida>/umbral.json, dibuja informe/figs/umbral.png
     y regenera las tablas del informe.

Uso (desde la raíz del repo):
    python experimentos/04_umbral.py
    python experimentos/04_umbral.py --modelos stargan_jpg stargan_png   # sin token de Kaggle
    python experimentos/04_umbral.py --modelo otra/carpeta/mejor.pt --datos otra/carpeta/datos
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tablas_informe
from configuracion import MODELOS, PREVALENCIA, TASAS_FP, WHATSAPP, asegurar
from gandetect import metrics
from gandetect.evaluacion import cargar_o_evaluar
from gandetect.rutas import INFORME


def alertas_falsas(tasa_fp: float, tasa_deteccion: float, prevalencia: float = PREVALENCIA) -> float:
    """De las fotos marcadas como IA, qué fracción es real, si una fracción `prevalencia` es generada."""
    reales = tasa_fp * (1 - prevalencia)
    marcadas = reales + tasa_deteccion * prevalencia
    return reales / marcadas if marcadas else float("nan")


def analizar(ruta: Path, datos, max_por_clase: int = 5000, workers: int = 4, dispositivo: str = "auto",
             rehacer: bool = False) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    """Elige los umbrales en validación y los mide en prueba y en prueba tipo WhatsApp.
    Devuelve el resumen (también guardado en <carpeta del modelo>/umbral.json) y las etiquetas y
    probabilidades de prueba, para la figura."""
    kw = dict(datos=datos, max_por_clase=max_por_clase, workers=workers, dispositivo=dispositivo)
    conjuntos = {
        "validacion": cargar_o_evaluar(ruta, rehacer, split="valid", **kw)[1:],
        "prueba": cargar_o_evaluar(ruta, rehacer, split="test", **kw)[1:],
        "whatsapp": cargar_o_evaluar(ruta, rehacer, split="test", **WHATSAPP, **kw)[1:],
    }
    y_val, p_val = conjuntos["validacion"]
    filas = []
    for tasa in [None, *TASAS_FP]:
        umbral = 0.5 if tasa is None else metrics.umbral_para_tasa_fp(y_val, p_val, tasa)
        fila = {"tasa_objetivo": tasa, "umbral": umbral}
        for nombre, (y, p) in conjuntos.items():
            m = metrics.compute(y, p, umbral)
            fila[nombre] = {"tasa_falsos_positivos": m["tasa_falsos_positivos"],
                            "tasa_deteccion": m["tasa_deteccion"],
                            "alertas_falsas": alertas_falsas(m["tasa_falsos_positivos"], m["tasa_deteccion"]),
                            "n_reales": int((y == 0).sum()), "n_generadas": int((y == 1).sum())}
        filas.append(fila)
        print(f"  umbral {umbral:.4f} ({'0,5' if tasa is None else f'objetivo {tasa:.0%}'}): "
              f"prueba {fila['prueba']['tasa_falsos_positivos']:.3f} reales marcadas / "
              f"{fila['prueba']['tasa_deteccion']:.3f} detectadas | WhatsApp "
              f"{fila['whatsapp']['tasa_falsos_positivos']:.3f} / {fila['whatsapp']['tasa_deteccion']:.3f}")
    res = {"modelo": str(ruta), "prevalencia_supuesta": PREVALENCIA, "whatsapp": WHATSAPP, "umbrales": filas}
    salida = Path(ruta).parent / "umbral.json"
    salida.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"  Resultados en {salida}")
    return res, conjuntos["prueba"]


def figura(resultados: dict[str, tuple[dict, tuple[np.ndarray, np.ndarray]]], salida: Path) -> None:
    """Histograma de la probabilidad de IA en prueba, para reales y generadas, con el umbral 0,5
    y el que deja 5% de reales marcadas en validación."""
    fig, axes = plt.subplots(1, len(resultados), figsize=(3.6 * len(resultados), 3.2), squeeze=False)
    bins = np.linspace(0, 1, 41)
    for ax, (nombre, (res, (y, p))) in zip(axes[0], resultados.items()):
        ax.hist(p[y == 0], bins=bins, density=True, alpha=0.6, label="reales")
        ax.hist(p[y == 1], bins=bins, density=True, alpha=0.6, label="generadas")
        ax.set_yscale("log")
        ax.axvline(0.5, color="gray", linestyle=":", label="umbral 0,5")
        cinco = next((f for f in res["umbrales"] if f["tasa_objetivo"] == 0.05), None)
        if cinco:
            ax.axvline(cinco["umbral"], color="black", linestyle="--", label="5% de reales marcadas")
        ax.set_title(nombre, fontsize=10)
        ax.set_xlabel("Probabilidad de IA")
    axes[0, 0].set_ylabel("Densidad (escala log.)")
    axes[0, -1].legend(fontsize=7, loc="upper center")
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=150)
    plt.close(fig)
    print(f"Figura en {salida}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", nargs="+", choices=list(MODELOS), default=list(MODELOS),
                   help="Qué modelos analizar (por defecto, todos)")
    p.add_argument("--modelo", help="En lugar de los del informe, analizar este modelo (.pt o .joblib)...")
    p.add_argument("--datos", help="...con los splits valid y test de esta carpeta")
    p.add_argument("--figura", default=str(INFORME / "figs" / "umbral.png"))
    p.add_argument("--max-por-clase", type=int, default=5000, help="Imágenes por clase en validación y prueba")
    p.add_argument("--rehacer", action="store_true", help="Reevaluar aunque haya resultados")
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if args.modelo:
        modelos = {Path(args.modelo).parent.name: (Path(args.modelo), args.datos)}
    else:
        modelos = {}
        for clave in args.modelos:
            asegurar(MODELOS[clave])
            modelos[MODELOS[clave].nombre] = (MODELOS[clave].ruta, MODELOS[clave].datos)

    resultados = {}
    for nombre, (ruta, datos) in modelos.items():
        print(f"\n=== {nombre} ===")
        resultados[nombre] = analizar(ruta, datos, args.max_por_clase, args.workers, args.dispositivo, args.rehacer)
    figura(resultados, Path(args.figura))
    if not args.modelo:
        tablas_informe.main([])


if __name__ == "__main__":
    main()
