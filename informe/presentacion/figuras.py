"""Figuras y tablas de la presentación (las que el informe muestra completas y acá van parciales).

- Tablas: versiones parciales de los cuadros del informe, en el mismo formato LaTeX (booktabs,
  Times), compiladas con pdflatex y pasadas a PNG.
- whatsapp_auc.png: solo el panel de AUC de la figura del informe.
- umbral_140k.png: solo el histograma de 140k Faces, con los umbrales de la tabla.
- saliencia_sin_media.png: la figura de saliencia del informe sin el tercer panel (la matriz de
  co-ocurrencia media, que no se muestra en la presentación).

Uso (desde la raíz del repo):
    .venv/bin/python informe/presentacion/figuras.py
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
RES = RAIZ / "resultados"
SALIDA = AQUI / "figs"

PREAMBULO = r"""\documentclass[border=3pt]{standalone}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[spanish,es-noquoting]{babel}
\usepackage{mathptmx}
\usepackage{booktabs}
\begin{document}
"""

TABLAS = {
    # Cuadro tab:general, solo StarGAN y solo accuracy/AUC.
    "tabla_replica": r"""\begin{tabular}{@{}llcc@{}}
\toprule
 & Formato (reales/generadas) & Accuracy & AUC \\
\midrule
Paper & ? & 99{,}37\% & -- \\
Nuestra réplica & JPEG/PNG & 96{,}8\% & 0{,}972 \\
Nuestra réplica & JPEG/JPEG & 94{,}1\% & 0{,}866 \\
\bottomrule
\end{tabular}""",
    # Cuadro tab:general, solo 140k Faces y solo accuracy/AUC.
    "tabla_140k": r"""\begin{tabular}{@{}lcc@{}}
\toprule
Modelo & Accuracy & AUC \\
\midrule
CNN sobre la co-ocurrencia & 86{,}7\% & 0{,}938 \\
SVM sobre la co-ocurrencia reducida a $32\times32$ & 70{,}0\% & 0{,}770 \\
\bottomrule
\end{tabular}""",
    # Cuadro tab:actuales, solo la AUC.
    "tabla_actuales": r"""\begin{tabular}{@{}lcc@{}}
\toprule
 & Tal cual & Igualadas \\
 & (1024, JPEG) & (256, JPEG 95) \\
\cmidrule(lr){2-2}\cmidrule(lr){3-3}
Generador & AUC & AUC \\
\midrule
StyleGAN (referencia) & 0{,}938 & 0{,}938 \\
\midrule
FLUX.1 pro & 0{,}442 & 0{,}236 \\
FLUX.1 dev & 0{,}214 & 0{,}168 \\
FLUX.1 schnell & 0{,}256 & 0{,}311 \\
SDXL & 0{,}441 & 0{,}380 \\
DALL-E 3 & 0{,}441 & 0{,}286 \\
\bottomrule
\end{tabular}""",
    # Cuadro tab:umbral, solo 140k Faces en held-out.
    "tabla_umbral": r"""\begin{tabular}{@{}lcccc@{}}
\toprule
Umbral elegido & Umbral & FPR & Recall & Precisión \\
\midrule
fijo & 0{,}5 & 15{,}0\% & 88{,}4\% & 85{,}5\% \\
FPR 5\% en val. & 0{,}9279 & 4{,}9\% & 67{,}6\% & 93{,}2\% \\
FPR 1\% en val. & 0{,}9952 & 1{,}1\% & 33{,}8\% & 96{,}9\% \\
\bottomrule
\end{tabular}""",
}


# Ecuaciones del diagrama de upsampling (diapositiva del tablero de ajedrez), con fondo transparente.
ECUACIONES = {
    "eq_y1": r"y_1 = w_1\,a",
    "eq_y2": r"y_2 = w_2\,a + w_0\,b",
    "eq_y3": r"y_3 = w_1\,b",
    "eq_y4": r"y_4 = w_2\,b + w_0\,c",
    "eq_y5": r"y_5 = w_1\,c",
    "eq_w0": r"w_0", "eq_w1": r"w_1", "eq_w2": r"w_2",
    "eq_a": r"a", "eq_b": r"b", "eq_c": r"c",
}


def compilar(nombre: str, cuerpo: str, transparente: bool = False) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / f"{nombre}.tex"
        tex.write_text(PREAMBULO + cuerpo + "\n\\end{document}\n")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                       cwd=tmp, check=True, capture_output=True)
        # 400 dpi: la presentación lee el tamaño de acá para que todo quede a la misma escala.
        if transparente:
            subprocess.run(["pdftocairo", "-png", "-transp", "-r", "400", "-singlefile", f"{nombre}.pdf",
                            str(SALIDA / nombre)], cwd=tmp, check=True)
        else:
            subprocess.run(["pdftoppm", "-png", "-r", "400", "-singlefile", f"{nombre}.pdf",
                            str(SALIDA / nombre)], cwd=tmp, check=True)


def ecuaciones() -> None:
    for nombre, formula in ECUACIONES.items():
        compilar(nombre, f"${formula}$", transparente=True)
    print(f"Ecuaciones en {SALIDA}/eq_*.png")


def tablas() -> None:
    for nombre, cuerpo in TABLAS.items():
        compilar(nombre, cuerpo)
        print(f"Tabla en {SALIDA / nombre}.png")


def whatsapp_auc() -> None:
    modelos = {"140k Faces (StyleGAN)": "cnn_full", "StarGAN, JPEG/JPEG": "cnn_stargan_jpg"}
    curvas = {
        "Recompresión JPEG": (["eval_test", "eval_test_jpeg95", "eval_test_jpeg85", "eval_test_jpeg75",
                               "eval_test_jpeg50"], ["orig.", "95", "85", "75", "50"], "Calidad JPEG"),
        "Achicado": (["eval_test", "eval_test_escala0.75", "eval_test_escala0.5"], ["100%", "75%", "50%"],
                     "Tamaño"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    colores = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, (titulo, (carpetas, ticks, xlabel)) in zip(axes, curvas.items()):
        for k, (nombre, corrida) in enumerate(modelos.items()):
            auc = [json.loads((RES / corrida / c / "metricas.json").read_text())["auc"] for c in carpetas]
            ax.plot(range(len(carpetas)), auc, "o-", color=colores[k], label=nombre)
        ax.set_xticks(range(len(carpetas)), ticks)
        ax.axhline(0.5, color="gray", linewidth=0.8, linestyle=":")
        ax.grid(alpha=0.3)
        ax.set_title(titulo)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("AUC")
    axes[0].set_ylim(0.45, 1.0)
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(SALIDA / "whatsapp_auc.png", dpi=200)
    plt.close(fig)
    print(f"Figura en {SALIDA / 'whatsapp_auc.png'}")


def umbral_140k() -> None:
    res = json.loads((RES / "cnn_full" / "umbral.json").read_text())
    yp = np.load(RES / "cnn_full" / "eval_test" / "probabilidades.npy")
    y, p = yp[:, 0].astype(int), yp[:, 1]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    bins = np.linspace(0, 1, 41)
    ax.hist(p[y == 0], bins=bins, density=True, alpha=0.6, label="reales")
    ax.hist(p[y == 1], bins=bins, density=True, alpha=0.6, label="generadas")
    ax.set_yscale("log")
    ax.axvline(0.5, color="gray", linestyle=":", label="umbral 0,5")
    estilos = {0.05: "--", 0.01: "-."}
    for f in res["umbrales"]:
        if f["tasa_objetivo"] in estilos:
            ax.axvline(f["umbral"], color="black", linestyle=estilos[f["tasa_objetivo"]],
                       label=f"FPR {f['tasa_objetivo']:.0%} en validación")
    ax.set_title("140k Faces (StyleGAN), held-out", fontsize=10)
    ax.set_xlabel("Probabilidad de IA")
    ax.set_ylabel("Densidad (escala log.)")
    ax.legend(fontsize=7, loc="upper center")
    fig.tight_layout()
    fig.savefig(SALIDA / "umbral_140k.png", dpi=200)
    plt.close(fig)
    print(f"Figura en {SALIDA / 'umbral_140k.png'}")


def saliencia_sin_media() -> None:
    """Recorta la figura del informe en el primer espacio en blanco entre el segundo y el tercer panel."""
    img = Image.open(RAIZ / "informe" / "figs" / "saliencia_matriz.png").convert("RGB")
    gris = np.asarray(img.convert("L"))
    ancho = gris.shape[1]
    corte = next(x for x in range(int(ancho * 0.62), int(ancho * 0.72)) if gris[:, x].min() > 245
                 and gris[:, x + 1:x + 20].min() > 245)
    img.crop((0, 0, corte + 10, img.height)).save(SALIDA / "saliencia_sin_media.png")
    print(f"Figura en {SALIDA / 'saliencia_sin_media.png'}")


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    tablas()
    ecuaciones()
    whatsapp_auc()
    umbral_140k()
    saliencia_sin_media()
