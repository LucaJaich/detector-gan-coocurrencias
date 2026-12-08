"""Experimento 2: un dataset sin atajo de formato, 140k Real and Fake Faces (informe, sección
"Un dataset sin atajo de formato" y cuadro tab:general).

Preguntas:
  - Con caras reales (FFHQ) y generadas (StyleGAN) guardadas igual y clases balanceadas,
    ¿qué tan bien separa el método?
  - ¿Cuánto ayudan más datos y regularización? ¿Cómo se compara con una SVM simple?

Pasos (cada uno se saltea si su resultado ya existe, salvo con --rehacer):
  1. Baja el dataset de Kaggle (~4 GB, necesita token; ver README).
  2. Diagnóstico de compresión: formato y calidad JPEG de 300 imágenes por clase.
  3. Corrida 1: CNN con 10.000 imágenes por clase, sin regularización.
  4. Corrida 2: CNN con todo el train (50.000 por clase), dropout 0,5 y weight decay 1e-4.
  5. Línea de base: SVM sobre la co-ocurrencia agrupada a 32x32 (3.000 imágenes por clase).
  6. Evalúa la corrida 2 y la SVM en test (5.000 imágenes por clase) y regenera las tablas.

La corrida 1 solo se usa para comparar la accuracy de validación (la reemplazó la corrida 2), así
que no se evalúa en test. En la bitácora se cortó a mano en la época 19; acá la corta el corte
temprano (10 épocas sin mejora), y el mejor modelo de validación queda antes de ese punto.

Uso (desde la raíz del repo):
    python experimentos/02_140k.py
    python experimentos/02_140k.py --rehacer

Tiempo de referencia en una H100: ~20 s por época la corrida 1 y ~70 s la corrida 2.
"""
import argparse

import tablas_informe
from gandetect.datasets import MODELOS_PUBLICADOS, RUTA_140K, descargar_140k, descargar_modelos
from gandetect.diagnostico import diagnosticar_compresion
from gandetect.entrenamiento import ConfigCNN, entrenar_cnn
from gandetect.evaluacion import evaluar, nombre_evaluacion
from gandetect.rutas import RESULTADOS
from gandetect.svm import entrenar_svm

CORRIDAS_CNN = {
    "cnn": dict(max_por_clase=10000),                                       # corrida 1
    "cnn_full": dict(max_por_clase=0, dropout=0.5, weight_decay=1e-4),      # corrida 2
}
EVALUAR_EN_TEST = ["cnn_full/mejor.pt", "svm/svm.joblib"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rehacer", action="store_true", help="Reentrenar y reevaluar aunque haya resultados")
    p.add_argument("--sin-entrenar", action="store_true",
                   help="No entrenar CNN: usar los modelos de la release (se bajan si faltan) y saltear "
                        "la corrida 1, que no está publicada")
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if not RUTA_140K.exists():
        descargar_140k()

    diag = RESULTADOS / "diagnostico_jpeg.json"
    if args.rehacer or not diag.exists():
        diagnosticar_compresion(split="train", n=300, salida=diag)

    for nombre, cambios in CORRIDAS_CNN.items():
        salida = RESULTADOS / nombre
        if args.sin_entrenar:
            if (salida / "mejor.pt").exists():
                continue
            if nombre in MODELOS_PUBLICADOS.values():
                descargar_modelos()
            else:
                print(f"--sin-entrenar: salteo {nombre}, que no está en la release")
            continue
        if args.rehacer or not (salida / "mejor.pt").exists():
            print(f"\n=== Entrenando {nombre} ===")
            entrenar_cnn(ConfigCNN(salida=str(salida), workers=args.workers,
                                   dispositivo=args.dispositivo, **cambios))

    if args.rehacer or not (RESULTADOS / "svm" / "svm.joblib").exists():
        print("\n=== Entrenando SVM ===")
        entrenar_svm(salida=RESULTADOS / "svm")

    for modelo in EVALUAR_EN_TEST:
        ruta = RESULTADOS / modelo
        if args.rehacer or not (ruta.parent / nombre_evaluacion("test") / "metricas.json").exists():
            evaluar(ruta, workers=args.workers, dispositivo=args.dispositivo)

    tablas_informe.main([])


if __name__ == "__main__":
    main()
