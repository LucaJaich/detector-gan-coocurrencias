"""Entrena la CNN del paper sobre matrices de co-ocurrencia.

Ejemplos:
    python scripts/entrenar.py --epocas 50
    python scripts/entrenar.py --datos datos/stargan --max-por-clase 0 --salida resultados/cnn_stargan_png

Guarda en --salida: mejor.pt, ultimo.pt, historial.csv, curvas.png y config.json.
La lógica está en gandetect/entrenamiento.py.
"""
import argparse

from gandetect.entrenamiento import ConfigCNN, entrenar_cnn


def main():
    d = ConfigCNN()  # valores por defecto
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", help="Carpeta con train/ valid/ test/ (por defecto, la que bajó descargar_140k.py)")
    p.add_argument("--salida", default=d.salida, help="Dónde guardar modelo, historial y curvas")
    p.add_argument("--epocas", type=int, default=d.epocas, help="El paper usa 50")
    p.add_argument("--batch", type=int, default=d.batch, help="El paper usa 40")
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--max-por-clase", type=int, default=d.max_por_clase, help="Imágenes de train por clase (0 = todas)")
    p.add_argument("--max-val-por-clase", type=int, default=d.max_val_por_clase,
                   help="Imágenes de validación por clase (0 = todas)")
    p.add_argument("--norm", choices=["prob", "log"], default=d.norm, help="Normalización de las co-ocurrencias")
    p.add_argument("--dropout", type=float, default=d.dropout, help="Dropout en las capas densas (el paper no usa)")
    p.add_argument("--weight-decay", type=float, default=d.weight_decay, help="Regularización L2 (el paper no usa)")
    p.add_argument("--paciencia", type=int, default=d.paciencia,
                   help="Corta si la pérdida de validación no mejora en tantas épocas (0 = nunca corta)")
    p.add_argument("--workers", type=int, default=d.workers, help="Procesos que calculan co-ocurrencias en paralelo")
    p.add_argument("--dispositivo", default=d.dispositivo, help="auto, cuda, cuda:1, cpu o mps")
    p.add_argument("--semilla", type=int, default=d.semilla)
    p.add_argument("--max-vram-gb", type=float, default=d.max_vram_gb,
                   help="Tope de memoria de GPU para este proceso (la GPU puede estar compartida). 0 = sin tope")
    entrenar_cnn(ConfigCNN(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
