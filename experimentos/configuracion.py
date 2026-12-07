"""Configuración compartida por los experimentos 03 y 04 y por tablas_informe.py.

Cada modelo se prueba en el split de prueba de su propio dataset: la pregunta de esos experimentos
no es si el detector generaliza a otros datos, sino qué le pasa cuando las fotos llegan
recomprimidas (03) y cuántas reales marca según el umbral (04).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gandetect.datasets import RUTA_140K, descargar_140k, descargar_modelos, descargar_stargan, preparar_stargan
from gandetect.rutas import DATOS, RESULTADOS


@dataclass(frozen=True)
class Modelo:
    nombre: str              # cómo aparece en tablas y figuras
    corrida: str             # carpeta en resultados/
    datos: Path | None       # None = 140k Faces (la ruta la resuelve gandetect.data)
    formato_falsa: str = ""  # solo StarGAN: con qué formato se guardaron las generadas

    @property
    def ruta(self) -> Path:
        return RESULTADOS / self.corrida / "mejor.pt"


MODELOS = {
    "140k": Modelo("140k Faces (StyleGAN)", "cnn_full", None),
    "stargan_jpg": Modelo("StarGAN, JPEG/JPEG", "cnn_stargan_jpg", DATOS / "stargan_jpg", "jpg"),
    "stargan_png": Modelo("StarGAN, JPEG/PNG", "cnn_stargan_png", DATOS / "stargan", "png"),
}

# Cómo puede llegar una foto por WhatsApp: (etiqueta, calidad JPEG, escala). None = sin cambio.
# El orden importa para la figura: primero la curva de JPEG y después la de achicado.
CONDICIONES = [
    ("Original", None, None),
    ("JPEG 95", 95, None),
    ("JPEG 85", 85, None),
    ("JPEG 75", 75, None),
    ("JPEG 50", 50, None),
    ("Achicada al 75%", None, 0.75),
    ("Achicada al 50%", None, 0.5),
    ("Achicada al 50% + JPEG 75", 75, 0.5),
]
# La combinación que usa el experimento 04 para ver si el umbral elegido aguanta la recompresión.
WHATSAPP = {"jpeg": 75, "escala": 0.5}

# Fracción de reales que se acepta marcar como generadas al elegir el umbral (experimento 04).
TASAS_FP = [0.10, 0.05, 0.01]
# Supuesto para traducir tasas a "de cada 100 alertas, cuántas son fotos reales": 1 de cada 10
# fotos que le llegan al diario es generada. Es un supuesto nuestro, no un dato del diario.
PREVALENCIA = 0.10


def asegurar(m: Modelo) -> None:
    """Baja el modelo y arma su dataset si todavía no están."""
    if not m.ruta.exists():
        descargar_modelos()
    if m.datos is None:
        if not RUTA_140K.exists():
            descargar_140k()
    elif not m.datos.exists():
        preparar_stargan(descargar_stargan(), m.datos, formato_real="jpg", formato_falsa=m.formato_falsa)
