"""Experimento 8: la huella del upsampling en el espectro de Fourier (informe, sección "La huella
en el espectro", figura fig:frecuencias).

El generador de StarGAN agranda la imagen con dos capas que duplican el tamaño. Cada duplicación
deja un patrón que se repite cada 2 píxeles, y las dos juntas, cada 4. En el espectro eso son
frecuencias fijas, que se pueden escribir antes de mirar ninguna imagen: 0, 1/4 y 1/2 ciclos por
píxel en cada eje (en una imagen de 128x128, las posiciones 0, ±32 y 64 desde el centro).

Con StarGAN y las dos clases en JPEG 95 (sin atajo de formato):
  1. Espectro medio de generadas menos el de reales, en entrenamiento, con esas frecuencias marcadas.
  2. SVM (RBF) sobre 9 números por imagen: el log de la energía del espectro en esas frecuencias
     (una de cada par simétrico). Se entrena en train y se mide la AUC en held-out.
  3. Cuánto patrón tiene cada grupo de frecuencias en reales y generadas (pares held-out: cada
     real con su versión de pelo rubio).
  4. Ejemplos: generadas con las frecuencias del tablero multiplicadas por un factor fijo.
     Para los ejemplos se dejan afuera las de período 4 horizontales y verticales: coinciden con la
     grilla de bloques de 8x8 del JPEG y tienen mucha energía en las dos clases, así que taparían
     el tablero (ver el punto 3).

El espectro es el de la luminancia de la imagen menos su media, con ventana de Hann (sin filtrar
antes: un residuo con filtro de mediana resalta los bordes y empeora la medición).

Uso (desde la raíz del repo):
    python experimentos/08_frecuencias.py
    python experimentos/08_frecuencias.py --datos otra/carpeta --figuras /tmp/figs --salida /tmp/res
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from configuracion import MODELOS, asegurar
from gandetect.cooccurrence import load_rgb
from gandetect.data import list_split
from gandetect.evaluacion import nombre_evaluacion
from gandetect.rutas import INFORME, RESULTADOS

FRECUENCIAS = (0.0, 0.25, -0.25, 0.5)  # ciclos por píxel en cada eje (0,5 y -0,5 son la misma)
# Grupos de esas frecuencias (fy, fx), en ciclos por píxel; cada una con su simétrica.
GRUPOS = {
    "periodo_4_ejes": [(0, 0.25), (0.25, 0)],
    "periodo_4_diagonal": [(0.25, 0.25), (0.25, -0.25)],
    "periodo_2": [(0.5, 0), (0, 0.5), (0.5, 0.5)],
    "mixtas": [(0.5, 0.25), (0.5, -0.25), (0.25, 0.5), (-0.25, 0.5)],
}
TABLERO = GRUPOS["periodo_4_diagonal"] + GRUPOS["periodo_2"]  # las que se amplifican en los ejemplos


def puntos(n: int) -> list[tuple[int, int]]:
    """Las frecuencias del upsampling como posiciones (fila, columna) desde el centro del espectro
    centrado de una imagen n x n, una por cada par simétrico (la energía es la misma)."""
    out, vistos = [], set()
    for fy in FRECUENCIAS:
        for fx in FRECUENCIAS:
            p = (round(fy * n), round(fx * n))
            if p == (0, 0):
                continue
            norm = lambda q: tuple(((v + n // 2) % n) - n // 2 for v in q)
            k, s = norm(p), norm((-p[0], -p[1]))
            if k not in vistos and s not in vistos:
                vistos.add(k)
                out.append(k)
    return out


def espectro(gris: np.ndarray) -> np.ndarray:
    """Energía de cada frecuencia (espectro centrado) de una imagen en escala de grises."""
    h, w = gris.shape
    ventana = np.outer(np.hanning(h), np.hanning(w))
    return np.abs(np.fft.fftshift(np.fft.fft2((gris - gris.mean()) * ventana))) ** 2


def gris(path) -> np.ndarray:
    """Luminancia (0,299 R + 0,587 G + 0,114 B), la conversión estándar a escala de grises."""
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def caracteristicas(S: np.ndarray, pts: list[tuple[int, int]], radio: float = 1.5) -> np.ndarray:
    """Log de la energía media en un disco chico alrededor de cada frecuencia."""
    n = S.shape[0]
    yy, xx = np.mgrid[:n, :n]
    c = n // 2
    out = []
    for fy, fx in pts:
        d = np.hypot((yy - c - fy + c) % n - c, (xx - c - fx + c) % n - c)  # distancia circular
        out.append(np.log(S[d <= radio].mean() + 1e-12))
    return np.array(out)


def mascara(h: int, w: int, radio: float, frecuencias: list[tuple[float, float]]) -> np.ndarray:
    """Esas frecuencias (en ciclos por píxel) y sus simétricas en el espectro centrado de una imagen h x w."""
    yy, xx = np.mgrid[:h, :w]
    m = np.zeros((h, w), bool)
    for fy, fx in frecuencias:
        for s in (1, -1):
            py, px = round(s * fy * h), round(s * fx * w)
            d = np.hypot((yy - h // 2 - py + h // 2) % h - h // 2, (xx - w // 2 - px + w // 2) % w - w // 2)
            m |= d <= radio
    return m


def componente(a: np.ndarray, frecuencias) -> np.ndarray:
    """La parte de un canal que está en esas frecuencias. Se refleja la imagen antes de la FFT para
    que los saltos entre bordes opuestos no metan energía falsa."""
    h, w = a.shape
    ref = np.pad(a - a.mean(), ((h // 2, h // 2), (w // 2, w // 2)), mode="reflect")
    F = np.fft.fftshift(np.fft.fft2(ref)) * mascara(*ref.shape, 3.0, frecuencias)
    return np.real(np.fft.ifft2(np.fft.ifftshift(F)))[h // 2:h // 2 + h, w // 2:w // 2 + w]


def amplificar(img: np.ndarray, factor: float, frecuencias=TABLERO) -> np.ndarray:
    """Multiplica por `factor` esas frecuencias, canal por canal."""
    out = np.stack([img[..., ch] + (factor - 1) * componente(img[..., ch].astype(np.float32), frecuencias)
                    for ch in range(3)], axis=2)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def pares_de_ejemplo(datos: Path, n: int | None, semilla: int) -> list[tuple[Path, Path]]:
    """n caras held-out al azar (todas con None) con su versión generada (en StarGAN, la de pelo rubio)."""
    reales = sorted((datos / "test" / "real").iterdir())
    random.Random(semilla).shuffle(reales)
    pares = []
    for r in reales:
        cand = sorted((datos / "test" / "fake").glob(f"{r.stem}*"))
        rubio = [c for c in cand if "pelo_rubio." in c.name]
        if cand:
            pares.append((r, (rubio or cand)[0]))
        if len(pares) == n:
            break
    return pares


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", help="Carpeta con train/ y test/ (por defecto, StarGAN con las dos clases en JPEG)")
    p.add_argument("--max-generadas-train", type=int, default=3000, help="Generadas de train para la SVM (reales: todas)")
    p.add_argument("--factor", type=float, default=15.0, help="Cuánto se multiplican esas frecuencias en los ejemplos")
    p.add_argument("--ejemplos", type=int, default=6, help="Caras generadas en la figura (en dos filas)")
    p.add_argument("--figuras", default=str(INFORME / "figs"))
    p.add_argument("--salida", default=str(RESULTADOS / "frecuencias"))
    p.add_argument("--semilla", type=int, default=0)
    args = p.parse_args()

    if args.datos:
        datos = Path(args.datos)
    else:
        asegurar(MODELOS["stargan_jpg"])
        datos = MODELOS["stargan_jpg"].datos
    figs, out = Path(args.figuras), Path(args.salida)
    figs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    tr = [(q, l) for q, l in list_split(datos, "train", None, args.semilla) if l == 0]
    tr += [(q, l) for q, l in list_split(datos, "train", args.max_generadas_train, args.semilla) if l == 1]
    te = list_split(datos, "test", None, args.semilla)
    print(f"train: {sum(l == 0 for _, l in tr)} reales y {sum(l == 1 for _, l in tr)} generadas | "
          f"held-out: {sum(l == 0 for _, l in te)} reales y {sum(l == 1 for _, l in te)} generadas")

    S_tr = [espectro(gris(q)) for q, _ in tr]
    y_tr = np.array([l for _, l in tr])
    n = S_tr[0].shape[0]
    pts = puntos(n)
    print(f"{len(pts)} frecuencias (fila, columna desde el centro, imagen de {n}x{n}): {pts}")

    # 1. SVM sobre la energía en esas frecuencias.
    X_tr = np.array([caracteristicas(S, pts) for S in S_tr])
    X_te = np.array([caracteristicas(espectro(gris(q)), pts) for q, _ in te])
    y_te = np.array([l for _, l in te])
    svm = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")).fit(X_tr, y_tr)
    auc = float(roc_auc_score(y_te, svm.decision_function(X_te)))
    cnn = RESULTADOS / MODELOS["stargan_jpg"].corrida / nombre_evaluacion("test") / "metricas.json"
    auc_cnn = json.loads(cnn.read_text())["auc"] if cnn.exists() and not args.datos else None
    print(f"SVM con {len(pts)} frecuencias: AUC held-out {auc:.3f}"
          + (f" (CNN de la réplica: {auc_cnn:.3f})" if auc_cnn is not None else ""))
    # Cuánto patrón tiene cada grupo de frecuencias, en cada real y en su versión generada.
    patron = {}
    pares = pares_de_ejemplo(datos, None, args.semilla)
    for nombre, frec in GRUPOS.items():
        r = np.array([componente(gris(pr), frec).std() for pr, _ in pares])
        g = np.array([componente(gris(pg), frec).std() for _, pg in pares])
        patron[nombre] = {"rms_reales": float(r.mean()), "rms_generadas": float(g.mean()),
                          "cociente": float(g.mean() / r.mean()), "generada_mayor": float((g > r).mean())}
        print(f"  {nombre:20s} patrón en reales {r.mean():.3f}, en generadas {g.mean():.3f} "
              f"(x{g.mean() / r.mean():.2f}; generada > su real en {(g > r).mean():.0%} de {len(pares)} pares)")
    (out / "metricas.json").write_text(json.dumps(
        {"datos": str(datos), "frecuencias": pts, "auc_svm": auc, "auc_cnn": auc_cnn, "patron": patron,
         "n_train": {"reales": int((y_tr == 0).sum()), "generadas": int((y_tr == 1).sum())},
         "n_test": {"reales": int((y_te == 0).sum()), "generadas": int((y_te == 1).sum())}},
        indent=2, ensure_ascii=False))

    # 2. Figura: espectro medio de generadas menos el de reales (train), con las frecuencias marcadas.
    dif = (np.mean([np.log(S) for S, l in zip(S_tr, y_tr) if l == 1], axis=0)
           - np.mean([np.log(S) for S, l in zip(S_tr, y_tr) if l == 0], axis=0))
    lim = float(np.percentile(np.abs(dif), 99.5))
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.imshow(dif, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for fy, fx in pts + [(-a, -b) for a, b in pts]:
        ax.add_patch(plt.Circle(((n // 2 + fx) % n, (n // 2 + fy) % n), 3, fill=False, color="black", lw=1))
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.2)
    fig.savefig(figs / "frecuencias_espectro.png", dpi=200)
    plt.close(fig)

    # 3. Figura: ejemplos con esas frecuencias multiplicadas por un factor fijo.
    figura_ejemplos(datos, figs / "frecuencias_ejemplos.png", args.factor, args.ejemplos, args.semilla)
    print(f"Figuras en {figs}, métricas en {out / 'metricas.json'}")


def figura_ejemplos(datos: Path, salida: Path, factor: float, ejemplos: int, semilla: int) -> None:
    """Generadas held-out y, al lado, un zoom con las frecuencias del tablero multiplicadas por `factor`."""
    generadas = [pg for _, pg in pares_de_ejemplo(datos, ejemplos, semilla)]
    cols = (len(generadas) + 1) // 2  # dos filas
    # constrained_layout reserva lugar para los títulos de la segunda fila (tight_layout los encimaba
    # con las imágenes de la primera).
    fig, ax = plt.subplots(2, 2 * cols, figsize=(2.0 * 2 * cols, 4.6), squeeze=False, layout="constrained")
    for k, q in enumerate(generadas):
        fila, col = divmod(k, cols)
        img = load_rgb(q)
        h, w = img.shape[:2]
        zy, zx = h // 8, w // 4  # zoom de la mitad de arriba al centro (pelo y frente)
        ax[fila, 2 * col].imshow(img)
        ax[fila, 2 * col].add_patch(plt.Rectangle((zx, zy), w // 2, h // 2, fill=False, color="yellow", lw=1))
        ax[fila, 2 * col + 1].imshow(amplificar(img, factor)[zy:zy + h // 2, zx:zx + w // 2],
                                     interpolation="nearest")
        ax[fila, 2 * col].set_title("generada", fontsize=9)
        ax[fila, 2 * col + 1].set_title(f"zoom, tablero x{factor:g}", fontsize=9)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(salida, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
