"""Genera las tablas del informe a partir de los resultados de los experimentos.

Lee, para cada corrida, resultados/<corrida>/historial.csv (mejor accuracy de validación),
resultados/<corrida>/eval_test*/metricas.json (métricas en test, limpias y tipo WhatsApp) y
resultados/<corrida>/umbral.json (experimento 4), y escribe en informe/tablas/ un .tex por cuadro
con solo el `tabular` (el título y la etiqueta quedan en informe.tex).
Lo que todavía no se corrió aparece como \\falta (en rojo en el PDF).

Los experimentos lo llaman al terminar; también se puede correr solo:
    python experimentos/tablas_informe.py
    python experimentos/tablas_informe.py --resultados /otra/carpeta/resultados
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from configuracion import CONDICIONES, MODELOS
from gandetect.evaluacion import nombre_evaluacion
from gandetect.rutas import INFORME, RESULTADOS

FALTA = r"\falta"
NO_APLICA = "--"
ENCABEZADO = "% Generado por experimentos/tablas_informe.py a partir de resultados/. No editar a mano.\n"

# Números publicados por Nataraj et al. (2019): no son resultados nuestros, son la referencia.
PAPER = {
    "CycleGAN": {"val": 0.9940, "test": 0.9971},
    "StarGAN": {"val": 0.9939, "test": 0.9937},
}


# --------------------------------------------------------------------------- formato

def pct(x: float | None, decimales: int = 1) -> str:
    """0.9693 -> 96{,}9\\% (coma decimal, como en el resto del informe)."""
    if x is None:
        return FALTA
    if math.isnan(x):  # p. ej. alertas falsas cuando no se marcó ninguna foto
        return NO_APLICA
    return f"{100 * x:.{decimales}f}".replace(".", "{,}") + r"\%"


def dec(x: float | None, decimales: int = 3) -> str:
    """0.9712 -> 0{,}971"""
    if x is None:
        return FALTA
    if math.isnan(x):
        return NO_APLICA
    return f"{x:.{decimales}f}".replace(".", "{,}")


def umbral(x: float) -> str:
    """Cuatro cifras significativas: los umbrales estrictos quedan muy cerca de 1 (0,9996)."""
    if x >= 0.99995:  # redondeado daría "1", que no es un umbral posible
        return r"$>$0{,}9999"
    return f"{x:.4g}".replace(".", "{,}")


def fila(*celdas: str) -> str:
    return " & ".join(celdas) + r" \\"


# --------------------------------------------------------------------------- lectura

def mejor_val_acc(resultados: Path, corrida: str) -> float | None:
    """La accuracy de validación del modelo guardado como mejor.pt: el máximo del historial o, si
    no está (los modelos bajados de la release no lo traen), la que guarda el propio mejor.pt."""
    path = resultados / corrida / "historial.csv"
    if path.exists():
        with open(path) as f:
            return max(float(r["val_acc"]) for r in csv.DictReader(f))
    modelo = resultados / corrida / "mejor.pt"
    if modelo.exists():
        import torch  # solo hace falta en este caso
        return torch.load(modelo, map_location="cpu", weights_only=True).get("val_acc")
    return None


def metricas_test(resultados: Path, corrida: str, jpeg: int | None = None, escala: float | None = None) -> dict | None:
    path = resultados / corrida / nombre_evaluacion("test", jpeg, escala) / "metricas.json"
    return json.loads(path.read_text()) if path.exists() else None


def celdas_test(m: dict | None) -> list[str]:
    """Accuracy, AUC, reales marcadas como generadas y accuracy balanceada."""
    if m is None:
        return [FALTA] * 4
    return [pct(m["accuracy"]), dec(m["auc"]), pct(m["tasa_falsos_positivos"]), pct(m["accuracy_balanceada"])]


# --------------------------------------------------------------------------- cuadros

def tabla_stargan(resultados: Path) -> str:
    """Cuadro tab:stargan: las dos variantes de formato de la réplica, contra el paper."""
    lineas = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
              fila("Formato (reales / generadas)", "Accuracy", "AUC", "Generadas detectadas",
                   "Reales marcadas", r"Acc.\ balanceada"),
              r"\midrule"]
    for formato, corrida in [("JPEG 95 / PNG", "cnn_stargan_png"), ("JPEG 95 / JPEG 95", "cnn_stargan_jpg")]:
        m = metricas_test(resultados, corrida)
        acc, auc, fp, bal = celdas_test(m)
        lineas.append(fila(formato, acc, auc, pct(m["tasa_deteccion"]) if m else FALTA, fp, bal))
    lineas += [r"\midrule",
               fila("Paper (formato no informado)", pct(PAPER["StarGAN"]["test"], 2), *[NO_APLICA] * 4),
               r"\bottomrule", r"\end{tabular}"]
    return ENCABEZADO + "\n".join(lineas) + "\n"


# (dataset, formato, generadas:reales, carpeta en resultados/, ¿se evalúa en test?)
CORRIDAS_GENERAL = {
    r"Nuestra réplica en StarGAN": [
        ("CNN", "JPEG/PNG", r"9\,:\,1", "cnn_stargan_png", True),
        ("SVM (base)", "JPEG/PNG", r"9\,:\,1", "svm_stargan_png", True),
        ("CNN", "JPEG/JPEG", r"9\,:\,1", "cnn_stargan_jpg", True),
        ("SVM (base)", "JPEG/JPEG", r"9\,:\,1", "svm_stargan_jpg", True),
    ],
    r"140k Real and Fake Faces": [
        ("CNN, 100k img., con reg.", "JPEG/JPEG", r"1\,:\,1", "cnn_full", True),
        ("SVM (base)", "JPEG/JPEG", r"1\,:\,1", "svm", True),
    ],
}


def tabla_general(resultados: Path) -> str:
    """Cuadro tab:general: todas las corridas juntas, con los números del paper."""
    lineas = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
              fila("Dataset", "Formato", r"Gen.\,:\,real", r"Acc.\ val.", r"Acc.\ prueba", "AUC",
                   "Reales marc.", r"Acc.\ bal."),
              r"\midrule", r"\multicolumn{8}{@{}l}{\emph{Paper}} \\"]
    for dataset, ratio in [("CycleGAN", r"1\,:\,1"), ("StarGAN", r"9\,:\,1")]:
        lineas.append(fila(dataset, "?", ratio, pct(PAPER[dataset]["val"], 2), pct(PAPER[dataset]["test"], 2),
                           *[NO_APLICA] * 3))
    for grupo, corridas in CORRIDAS_GENERAL.items():
        lineas += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{grupo}}}}} \\"]
        for dataset, formato, ratio, corrida, en_test in corridas:
            # La SVM no tiene validación: se entrena una sola vez, sin elegir época.
            val = NO_APLICA if corrida.startswith("svm") else pct(mejor_val_acc(resultados, corrida))
            test = celdas_test(metricas_test(resultados, corrida)) if en_test else [NO_APLICA] * 4
            lineas.append(fila(dataset, formato, ratio, val, *test))
    lineas += [r"\bottomrule", r"\end{tabular}"]
    return ENCABEZADO + "\n".join(lineas) + "\n"


# Las condiciones del experimento 3 que entran en el cuadro (la figura muestra todas).
CONDICIONES_TABLA = ["Original", "JPEG 85", "JPEG 75", "JPEG 50", "Achicada al 50%", "Achicada al 50% + JPEG 75"]


def tabla_whatsapp(resultados: Path) -> str:
    """Cuadro tab:whatsapp: AUC y accuracy balanceada de cada modelo según cómo llega la foto."""
    modelos = list(MODELOS.values())
    lineas = [r"\begin{tabular}{@{}l" + "cc" * len(modelos) + "@{}}", r"\toprule",
              fila("", *[rf"\multicolumn{{2}}{{c}}{{{m.nombre}}}" for m in modelos]),
              "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(modelos))),
              fila("Cómo llega la foto", *[r"AUC", r"Acc.\ bal."] * len(modelos)), r"\midrule"]
    condiciones = {etiqueta: (jpeg, escala) for etiqueta, jpeg, escala in CONDICIONES}
    for etiqueta in CONDICIONES_TABLA:
        celdas = []
        for m in modelos:
            met = metricas_test(resultados, m.corrida, *condiciones[etiqueta])
            celdas += [dec(met["auc"]), pct(met["accuracy_balanceada"])] if met else [FALTA] * 2
        lineas.append(fila(etiqueta.replace("%", r"\%"), *celdas))
    lineas += [r"\bottomrule", r"\end{tabular}"]
    return ENCABEZADO + "\n".join(lineas) + "\n"


# Umbrales del experimento 4 que entran en el cuadro: None = 0,5; el resto, tasa objetivo de reales marcadas.
UMBRALES_TABLA = [None, 0.05, 0.01]


def tabla_umbral(resultados: Path) -> str:
    """Cuadro tab:umbral: reales marcadas y generadas detectadas según cómo se elige el umbral."""
    lineas = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
              fila("", "", "", r"\multicolumn{3}{c}{Prueba}", r"\multicolumn{2}{c}{Tipo WhatsApp}"),
              r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
              fila("Modelo", "Criterio", "Umbral", "Reales marc.", "Detectadas", "Alertas falsas",
                   "Reales marc.", "Detectadas"), r"\midrule"]
    for k, m in enumerate(MODELOS.values()):
        path = resultados / m.corrida / "umbral.json"
        filas = {f["tasa_objetivo"]: f for f in json.loads(path.read_text())["umbrales"]} if path.exists() else {}
        for j, tasa in enumerate(UMBRALES_TABLA):
            criterio = "0,5 fijo" if tasa is None else rf"{pct(tasa, 0)} en val."
            nombre = m.nombre if j == 0 else ""
            f = filas.get(tasa)
            if f is None:
                lineas.append(fila(nombre, criterio, *[FALTA] * 6))
                continue
            pr, wa = f["prueba"], f["whatsapp"]
            lineas.append(fila(nombre, criterio, umbral(f["umbral"]),
                               pct(pr["tasa_falsos_positivos"]), pct(pr["tasa_deteccion"]), pct(pr["alertas_falsas"], 0),
                               pct(wa["tasa_falsos_positivos"]), pct(wa["tasa_deteccion"])))
        if k < len(MODELOS) - 1:
            lineas.append(r"\midrule")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    return ENCABEZADO + "\n".join(lineas) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resultados", default=str(RESULTADOS), help="Carpeta con los resultados de los experimentos")
    p.add_argument("--salida", default=str(INFORME / "tablas"), help="Dónde escribir los .tex")
    args = p.parse_args(argv)

    resultados, salida = Path(args.resultados), Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    for nombre, generar in [("stargan.tex", tabla_stargan), ("general.tex", tabla_general),
                            ("whatsapp.tex", tabla_whatsapp), ("umbral.tex", tabla_umbral)]:
        (salida / nombre).write_text(generar(resultados))
        print(f"Tabla escrita en {salida / nombre}")


if __name__ == "__main__":
    main()
