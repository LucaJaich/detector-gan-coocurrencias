"""Experimento 1: réplica del paper en StarGAN (informe, sección "Réplica en StarGAN":
cuadro tab:general y figura fig:stargan).

Preguntas:
  - En las condiciones del paper, ¿nuestra implementación llega a su 99,37%?
  - ¿Cuánto de ese resultado viene de la diferencia de formato (reales JPEG, generadas PNG)?

Pasos (cada uno se saltea si su resultado ya existe, salvo con --rehacer):
  1. Baja las caras de CelebA y el generador preentrenado de StarGAN (~1,6 GB).
  2. Guarda la grilla de ejemplos en informe/figs/stargan_grilla.png.
  3. Arma dos versiones del dataset: reales JPEG 95 / generadas PNG (la que suponemos del paper)
     y las dos clases en JPEG 95.
  4. Entrena la CNN en cada una con la configuración del paper (todas las imágenes, 50 épocas,
     lotes de 40), con corte temprano a las 5 épocas sin mejora en la pérdida de validación.
  5. Evalúa cada modelo en test.
  6. Línea de base: entrena y evalúa una SVM en cada versión (CPU, minutos).
  7. Regenera las tablas del informe.

Uso (desde la raíz del repo):
    python experimentos/01_replica_stargan.py
    python experimentos/01_replica_stargan.py --rehacer      # reentrena aunque haya resultados

Tiempo de referencia: unos minutos por variante en una H100 (~8 s por época).
"""
import argparse

import tablas_informe
from gandetect.datasets import descargar_modelos, descargar_stargan, preparar_stargan
from gandetect.entrenamiento import ConfigCNN, entrenar_cnn
from gandetect.evaluacion import evaluar, nombre_evaluacion
from gandetect.rutas import DATOS, INFORME, RESULTADOS
from gandetect.stargan_generator import grilla_ejemplos
from gandetect.svm import entrenar_svm

# Variante -> (formato de las generadas, carpeta del dataset, resultados de la CNN, de la SVM).
# Las reales siempre van en JPEG 95: CelebA ya viene en JPEG desde el origen.
VARIANTES = {
    "reales JPEG 95 / generadas PNG": ("png", DATOS / "stargan", RESULTADOS / "cnn_stargan_png",
                                       RESULTADOS / "svm_stargan_png"),
    "las dos en JPEG 95": ("jpg", DATOS / "stargan_jpg", RESULTADOS / "cnn_stargan_jpg",
                           RESULTADOS / "svm_stargan_jpg"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rehacer", action="store_true", help="Reentrenar y reevaluar aunque haya resultados")
    p.add_argument("--sin-entrenar", action="store_true",
                   help="No entrenar la CNN: usar los modelos de la release (se bajan si faltan)")
    p.add_argument("--dispositivo", default="auto")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    descargas = descargar_stargan()

    grilla = INFORME / "figs" / "stargan_grilla.png"
    if args.rehacer or not grilla.exists():
        grilla_ejemplos(descargas, grilla, n_caras=3, dispositivo=args.dispositivo)

    for nombre, (formato_falsa, datos, salida, salida_svm) in VARIANTES.items():
        print(f"\n=== {nombre} ===")
        if not datos.exists():
            preparar_stargan(descargas, datos, formato_real="jpg", formato_falsa=formato_falsa,
                             dispositivo=args.dispositivo)
        if args.sin_entrenar:
            if not (salida / "mejor.pt").exists():
                descargar_modelos()
        elif args.rehacer or not (salida / "mejor.pt").exists():
            entrenar_cnn(ConfigCNN(datos=str(datos), salida=str(salida), max_por_clase=0,
                                   max_val_por_clase=0, paciencia=5, workers=args.workers,
                                   dispositivo=args.dispositivo))
        if args.rehacer or not (salida / nombre_evaluacion("test") / "metricas.json").exists():
            evaluar(salida / "mejor.pt", datos=str(datos), workers=args.workers, dispositivo=args.dispositivo)
        # Línea de base: la misma SVM que en 140k (hasta 3.000 imágenes por clase), en CPU.
        if args.rehacer or not (salida_svm / "svm.joblib").exists():
            entrenar_svm(datos=str(datos), salida=salida_svm)
        if args.rehacer or not (salida_svm / nombre_evaluacion("test") / "metricas.json").exists():
            evaluar(salida_svm / "svm.joblib", datos=str(datos))

    tablas_informe.main([])


if __name__ == "__main__":
    main()
