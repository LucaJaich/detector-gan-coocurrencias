"""Experimento 3: ¿el detector aguanta las fotos como llegan por WhatsApp? (informe, sección
"¿Aguanta WhatsApp?", figura fig:whatsapp; el cuadro whatsapp.tex queda como detalle).

Toma los modelos ya entrenados y los prueba en el split de prueba de su dataset, con cada imagen
recomprimida en JPEG (calidad 95, 85, 75 y 50), achicada (al 75% y al 50%) o las dos cosas
(achicada al 50% y JPEG 75). No se reentrena nada: el detector es el mismo, lo que cambia es
cómo llega la foto. La co-ocurrencia mide la relación entre píxeles vecinos, que es justamente lo
que reescriben la compresión y el cambio de tamaño.

Pasos (cada evaluación se saltea si ya está en resultados/, salvo con --rehacer):
  1. Baja los modelos (release del repositorio) y arma o baja los datasets que falten.
  2. Evalúa cada modelo en cada condición (resultados/<corrida>/eval_test_jpegQ_escalaS/).
  3. Dibuja informe/figs/whatsapp.png y regenera las tablas del informe.

Uso (desde la raíz del repo):
    python experimentos/03_whatsapp.py
    python experimentos/03_whatsapp.py --modelos stargan_jpg stargan_png   # sin token de Kaggle
    python experimentos/03_whatsapp.py --modelo otra/carpeta/mejor.pt --datos otra/carpeta/datos

Tiempo de referencia: unos minutos en una H100; en CPU, ~30 min por modelo de StarGAN.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tablas_informe
from configuracion import CONDICIONES, MODELOS, asegurar
from gandetect.evaluacion import cargar_o_evaluar
from gandetect.rutas import INFORME


def correr(modelos: dict[str, tuple[Path, Path | None]], max_por_clase: int = 5000, workers: int = 4,
           dispositivo: str = "auto", rehacer: bool = False) -> dict[str, list[dict]]:
    """Evalúa cada modelo ({nombre: (modelo, datos)}) en cada condición de CONDICIONES."""
    resultados = {}
    for nombre, (ruta, datos) in modelos.items():
        print(f"\n=== {nombre} ===")
        resultados[nombre] = []
        for etiqueta, jpeg, escala in CONDICIONES:
            m, _, _ = cargar_o_evaluar(ruta, rehacer, datos=datos, split="test", max_por_clase=max_por_clase,
                                       jpeg=jpeg, escala=escala, workers=workers, dispositivo=dispositivo)
            resultados[nombre].append({"condicion": etiqueta, **m})
            print(f"  {etiqueta:28s} AUC {m['auc']:.3f} | reales marcadas {m['tasa_falsos_positivos']:.3f} | "
                  f"generadas detectadas {m['tasa_deteccion']:.3f}")
    return resultados


def figura(resultados: dict[str, list[dict]], salida: Path) -> None:
    """Arriba la AUC (no depende del umbral); abajo, con umbral 0,5, generadas detectadas (línea llena)
    y reales marcadas como IA (punteada). A la izquierda la curva de JPEG; a la derecha, la de achicado."""
    curvas = {
        "Recompresión JPEG": (["Original", "JPEG 95", "JPEG 85", "JPEG 75", "JPEG 50"],
                              ["orig.", "95", "85", "75", "50"], "Calidad JPEG"),
        "Achicado": (["Original", "Achicada al 75%", "Achicada al 50%"], ["100%", "75%", "50%"], "Tamaño"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey="row")
    colores = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for col, (titulo, (conds, ticks, xlabel)) in enumerate(curvas.items()):
        for k, (nombre, filas) in enumerate(resultados.items()):
            por_cond = {f["condicion"]: f for f in filas}
            x = range(len(conds))
            c = colores[k % len(colores)]
            axes[0, col].plot(x, [por_cond[q]["auc"] for q in conds], "o-", color=c, label=nombre)
            axes[1, col].plot(x, [por_cond[q]["tasa_deteccion"] for q in conds], "o-", color=c)
            axes[1, col].plot(x, [por_cond[q]["tasa_falsos_positivos"] for q in conds], "s--", color=c)
        for fila in (0, 1):
            axes[fila, col].set_xticks(range(len(conds)), ticks)
            axes[fila, col].grid(alpha=0.3)
        axes[0, col].set_title(titulo)
        axes[1, col].set_xlabel(xlabel)
    axes[0, 0].set_ylabel("AUC")
    axes[0, 0].axhline(0.5, color="gray", linewidth=0.8, linestyle=":")
    axes[0, 1].axhline(0.5, color="gray", linewidth=0.8, linestyle=":")
    axes[1, 0].set_ylabel("Tasa (umbral 0,5)")
    axes[1, 0].set_ylim(-0.03, 1.03)
    # Una sola leyenda (modelos y estilos de línea), arriba a la derecha, donde no tapa datos.
    axes[0, 1].plot([], [], "k-", label="abajo: generadas detectadas")
    axes[0, 1].plot([], [], "k--", label="abajo: reales marcadas como IA")
    axes[0, 1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=150)
    plt.close(fig)
    print(f"Figura en {salida}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", nargs="+", choices=list(MODELOS), default=list(MODELOS),
                   help="Qué modelos probar (por defecto, todos)")
    p.add_argument("--modelo", help="En lugar de los del informe, probar este modelo (.pt o .joblib)...")
    p.add_argument("--datos", help="...en el split de prueba de esta carpeta")
    p.add_argument("--figura", default=str(INFORME / "figs" / "whatsapp.png"))
    p.add_argument("--max-por-clase", type=int, default=5000, help="Imágenes de prueba por clase")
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

    resultados = correr(modelos, args.max_por_clase, args.workers, args.dispositivo, args.rehacer)
    figura(resultados, Path(args.figura))
    if not args.modelo:
        tablas_informe.main([])


if __name__ == "__main__":
    main()
