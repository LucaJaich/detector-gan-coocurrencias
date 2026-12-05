"""Carpetas del proyecto, relativas a la raíz del repositorio.

Así los scripts y experimentos funcionan desde cualquier carpeta en la que se los corra.
(Requiere instalar el paquete en modo editable, `pip install -e .`, como dice el README.)
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"              # datasets descargados y armados (no se suben a git)
RESULTADOS = RAIZ / "resultados"    # modelos, métricas y figuras de cada corrida (no se suben a git)
INFORME = RAIZ / "informe"          # el informe toma sus tablas y figuras de acá
