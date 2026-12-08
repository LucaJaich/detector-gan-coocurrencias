"""Experimento 6: ¿qué mira la CNN de 140k Faces? (informe, sección "¿Qué mira el detector?",
figuras fig:sal_matriz, fig:sal_diferencia y fig:sal_caras).

La CNN no ve la imagen: ve la matriz de co-ocurrencia de cada canal, donde la celda (i, j) cuenta
cuántas veces un píxel de valor i tiene a su derecha un píxel de valor j. Por eso la saliencia se
calcula primero sobre la matriz y después se lleva a la imagen.

1. Saliencia sobre la matriz: gradiente × entrada del logit (positivo = "generada") respecto de la
   matriz normalizada, sumado sobre R, G y B y promediado sobre imágenes de prueba reales y
   generadas. Cada celda dice cuánto empuja hacia "generada" (rojo) o hacia "real" (azul). Como
   referencia se muestra la matriz media de las generadas menos la de las reales.
2. Aporte según la diferencia entre vecinos: la misma saliencia sumada sobre las celdas con igual
   diferencia d = j - i.
3. Vuelta a la imagen: la matriz es una suma de pares de píxeles vecinos, así que el aporte de un
   par (y, x)-(y, x+1) es el gradiente de su celda (I(y,x), I(y,x+1)) por 256² / cantidad de pares.
   Sumado sobre los canales da un mapa del tamaño de la imagen cuya suma es exactamente la suma de
   gradiente × entrada de la matriz.

Escribe las tres figuras en informe/figs/ y un resumen numérico en resultados/saliencia/resumen.json.

Uso (desde la raíz del repo):
    python experimentos/06_saliencia.py
    python experimentos/06_saliencia.py --n 2000 --ejemplos 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import SymLogNorm, TwoSlopeNorm
from scipy.ndimage import gaussian_filter

from gandetect.cooccurrence import N_LEVELS, cooccurrence_counts, load_rgb, normalize
from gandetect.data import list_split, resolve_data_root
from gandetect.detector import load_cnn
from gandetect.model import pick_device
from gandetect.rutas import INFORME, RESULTADOS
from configuracion import MODELOS, asegurar

CLASES = {0: "reales", 1: "generadas"}
MAX_DIF = 16  # diferencias entre vecinos que se muestran en la figura de aporte (|j - i| <= MAX_DIF)


def gradientes(model, imgs: list[np.ndarray], norm: str, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matrices normalizadas (B,3,256,256), su gradiente del logit y el logit de cada imagen."""
    x = np.stack([normalize(cooccurrence_counts(im), norm) for im in imgs])
    xt = torch.from_numpy(x).to(device).requires_grad_(True)
    logit = model(xt)
    logit.sum().backward()
    return x, xt.grad.cpu().numpy(), logit.detach().cpu().numpy()


def mapa_imagen(img: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Aporte de cada par de vecinos horizontales al logit (H x W-1), sumado sobre los canales."""
    a, b = img[:, :-1, :], img[:, 1:, :]
    escala = N_LEVELS * N_LEVELS / (a.shape[0] * a.shape[1])  # derivada de la celda normalizada por par
    return sum(g[c][a[..., c], b[..., c]] for c in range(img.shape[2])) * escala


def por_diferencia(m: np.ndarray) -> np.ndarray:
    """Suma de una matriz 256x256 sobre las celdas de igual diferencia d = j - i (índice d + 255)."""
    i, j = np.indices(m.shape)
    return np.bincount((j - i + N_LEVELS - 1).ravel(), weights=m.ravel(), minlength=2 * N_LEVELS - 1)


def escala_simetrica(*arrs, q: float = 99.5) -> float:
    v = np.concatenate([np.abs(a[np.isfinite(a)]).ravel() for a in arrs])
    return float(np.percentile(v, q)) or 1.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default=str(RESULTADOS / "cnn_full" / "mejor.pt"))
    p.add_argument("--datos", help="Carpeta con test/real y test/fake (por defecto, 140k Faces)")
    p.add_argument("--n", type=int, default=1000, help="Imágenes de prueba por clase")
    p.add_argument("--ejemplos", type=int, default=4, help="Imágenes por clase en la figura de caras")
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--figuras", default=str(INFORME / "figs"))
    p.add_argument("--salida", default=str(RESULTADOS / "saliencia"), help="Dónde guardar el resumen")
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--semilla", type=int, default=0)
    args = p.parse_args()

    if args.modelo == str(MODELOS["140k"].ruta) and not args.datos:
        asegurar(MODELOS["140k"])  # baja el modelo y 140k Faces si faltan
    device = pick_device(args.dispositivo)
    model, cfg = load_cnn(args.modelo, device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    items = list_split(resolve_data_root(args.datos), "test", args.n, args.semilla)
    figs, out = Path(args.figuras), Path(args.salida)
    figs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    suma_gx = {c: np.zeros((3, N_LEVELS, N_LEVELS)) for c in CLASES}      # gradiente × entrada (con signo)
    suma_abs = {c: np.zeros((3, N_LEVELS, N_LEVELS)) for c in CLASES}     # |gradiente × entrada|
    suma_x = {c: np.zeros((3, N_LEVELS, N_LEVELS)) for c in CLASES}       # matriz media, como referencia
    n = {c: 0 for c in CLASES}
    centro = []  # fracción de |aporte| que cae en el cuarto central de la imagen (la cara)
    ejemplos = {c: [] for c in CLASES}
    for k in range(0, len(items), args.batch):
        lote = items[k:k + args.batch]
        imgs = [load_rgb(pth) for pth, _ in lote]
        x, g, logit = gradientes(model, imgs, cfg["norm"], device)
        for img, (_, y), xi, gi, li in zip(imgs, lote, x, g, logit):
            suma_gx[y] += gi * xi
            suma_abs[y] += np.abs(gi * xi)
            suma_x[y] += xi
            n[y] += 1
            mapa = np.abs(mapa_imagen(img, gi))
            h, w = mapa.shape
            centro.append(mapa[h // 4: 3 * h // 4, w // 4: 3 * w // 4].sum() / mapa.sum())
            if len(ejemplos[y]) < args.ejemplos:
                ejemplos[y].append((img, gi, li))
        print(f"  {min(k + args.batch, len(items))}/{len(items)} imágenes", flush=True)

    gx = {c: (suma_gx[c] / n[c]).sum(0) for c in CLASES}     # suma de R, G y B
    ab = {c: (suma_abs[c] / n[c]).sum(0) for c in CLASES}
    xm = {c: (suma_x[c] / n[c]).sum(0) for c in CLASES}

    # Figura 1: los tres mapas sobre la matriz.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    v = escala_simetrica(gx[0], gx[1])
    dif = xm[1] - xm[0]
    vd = escala_simetrica(dif)
    paneles = [(gx[0], "RdBu_r", v, "Saliencia, reales"), (gx[1], "RdBu_r", v, "Saliencia, generadas"),
               (dif, "PuOr_r", vd, "Matriz de co-ocurrencia media:\ngeneradas − reales")]
    for ax, (m, cmap, vm, titulo) in zip(axes, paneles):
        im = ax.imshow(m, cmap=cmap, norm=SymLogNorm(linthresh=vm / 100, vmin=-vm, vmax=vm))
        ax.set_title(titulo)
        ax.set_xlabel("j (vecino de la derecha)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("i (píxel)")
    fig.tight_layout()
    fig.savefig(figs / "saliencia_matriz.png", dpi=150)
    plt.close(fig)

    # Figura 2: aporte medio al logit según la diferencia entre vecinos.
    ds = np.arange(-MAX_DIF, MAX_DIF + 1)
    sel = ds + N_LEVELS - 1
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for c in CLASES:
        ax.plot(ds, por_diferencia(gx[c])[sel], "o-", ms=3, label=CLASES[c])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("diferencia entre vecinos j − i")
    ax.set_ylabel("aporte medio al logit")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "saliencia_diferencia.png", dpi=150)
    plt.close(fig)

    # Figura 3: mapas sobre la imagen. Fila de arriba reales, de abajo generadas: cada foto con su mapa al lado.
    m_ej = args.ejemplos
    fig, axes = plt.subplots(2, 2 * m_ej, figsize=(2.0 * 2 * m_ej, 4.6), squeeze=False)
    for fila, c in enumerate(CLASES):
        for k, (img, gi, li) in enumerate(ejemplos[c]):
            mapa = gaussian_filter(mapa_imagen(img, gi), 1.5)
            vm = escala_simetrica(mapa, q=99)
            a_img, a_map = axes[fila, 2 * k], axes[fila, 2 * k + 1]
            a_img.imshow(img)
            a_img.set_title(f"{'real' if c == 0 else 'generada'}, P(IA) = {1 / (1 + np.exp(-li)):.2f}", fontsize=9)
            a_map.imshow(img.mean(2), cmap="gray", alpha=0.35)
            a_map.imshow(mapa, cmap="RdBu_r", norm=TwoSlopeNorm(0, -vm, vm), alpha=0.85)
            for a in (a_img, a_map):
                a.set_xticks([])
                a.set_yticks([])
    fig.tight_layout()
    fig.savefig(figs / "saliencia_caras.png", dpi=150)
    plt.close(fig)

    # Resumen numérico: dónde está la importancia y dónde está la masa de la matriz.
    def fraccion(m, k):
        h = por_diferencia(m)
        return float(h[N_LEVELS - 1 - k: N_LEVELS + k].sum() / h.sum())
    i, j = np.indices((N_LEVELS, N_LEVELS))
    saturadas = (i == 0) | (j == 0) | (i == N_LEVELS - 1) | (j == N_LEVELS - 1)
    resumen = {"n": n, "fraccion_importancia_cuarto_central_de_la_imagen": float(np.mean(centro))}
    for c in CLASES:
        resumen[CLASES[c]] = {
            "importancia_|j-i|<=k": {k: fraccion(ab[c], k) for k in (0, 1, 2, 4, 8, 16)},
            "pares_de_vecinos_|j-i|<=k": {k: fraccion(xm[c], k) for k in (0, 1, 2, 4, 8, 16)},
            "importancia_valores_saturados_(0_o_255)": float(ab[c][saturadas].sum() / ab[c].sum()),
            "importancia_por_canal_RGB": [float((suma_abs[c][k]).sum() / suma_abs[c].sum()) for k in range(3)],
            "aporte_medio_por_diferencia": {int(d): float(v) for d, v in zip(ds, por_diferencia(gx[c])[sel])},
        }
    (out / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps({c: {k: v for k, v in resumen[c].items() if k != "aporte_medio_por_diferencia"}
                      for c in CLASES.values()} | {"centro": resumen["fraccion_importancia_cuarto_central_de_la_imagen"]},
                     indent=1, ensure_ascii=False))
    print(f"Figuras en {figs}, resumen en {out / 'resumen.json'}")


if __name__ == "__main__":
    main()
