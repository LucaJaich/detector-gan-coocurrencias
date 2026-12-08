# Detector de imágenes generadas por IA con matrices de co-ocurrencia

Implementación propia de Nataraj et al. (2019), *Detecting GAN Generated Fake Images
Using Co-occurrence Matrices* (arXiv:1903.06836), para el TP final de ERV 2026.

Para cada canal R, G y B se calcula la matriz de co-ocurrencia de 256x256 entre cada
píxel y su vecino de la derecha. El tensor de 3x256x256 resultante entra a una CNN
chica (6 convoluciones + 2 densas) que decide si la imagen es real o generada.
También hay una variante liviana con SVM que corre en CPU.

## Estructura

```
gandetect/          el método, como paquete de Python
  cooccurrence.py     matrices de co-ocurrencia (con NumPy, sin librerías de textura)
  model.py            CNN del paper
  entrenamiento.py    entrenamiento de la CNN
  svm.py              variante liviana (SVM)
  evaluacion.py       métricas en un split, con recompresión JPEG y achicado opcionales
  detector.py         carga de modelos y predicción sobre una imagen
  data.py             lectura de los datasets en disco
  datasets.py         descarga de 140k Faces y StarGAN, y armado del dataset StarGAN
  stargan_generator.py  generador de StarGAN (para producir las caras falsas de la réplica)
  transforms.py       perturbaciones "tipo WhatsApp"
  diagnostico.py      formato y calidad JPEG de cada clase
  metrics.py          métricas y figuras
  rutas.py            carpetas del proyecto (datos/, resultados/, informe/)
scripts/            una herramienta de línea de comandos por tarea (llaman a gandetect)
experimentos/       un script por experimento del informe + el generador de sus tablas
tests/test_humo.py  prueba de punta a punta con datos sintéticos
informe/            el informe en LaTeX; sus tablas (tablas/) y figuras (figs/) salen de experimentos/
BITACORA.md         decisiones, problemas y resultados de cada corrida
```

`datos/` y `resultados/` se crean al correr y no se suben a git.

## Instalación (cualquier PC o servidor)

Requiere Python 3.10 o más nuevo.

```bash
git clone https://github.com/LucaJaich/detector-gan-coocurrencias.git detector_gan
cd detector_gan
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

`pip install -e .` instala las dependencias y el paquete `gandetect` en modo editable, así
los scripts lo encuentran desde cualquier carpeta.

En Linux, `pip install torch` ya trae soporte CUDA. Si la GPU no aparece
(`python -c "import torch; print(torch.cuda.is_available())"` da `False`), instalá
la versión que corresponda a tu driver siguiendo https://pytorch.org/get-started/locally/.

Para comprobar que todo anda sin bajar datos:

```bash
python tests/test_humo.py
```

Arma un dataset sintético chico y corre entrenamiento, evaluación, SVM, predicción y tablas
(tarda 1 o 2 minutos en CPU). Sus números no significan nada.

## Datos

- **140k Real and Fake Faces** ([Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)):
  caras reales de FFHQ y caras generadas con StyleGAN, ~4 GB. Hace falta un token de Kaggle:
  en kaggle.com, *Settings > API > Create New Token*, y guardar `kaggle.json` en `~/.kaggle/`
  o definir `KAGGLE_USERNAME` y `KAGGLE_KEY`.
- **StarGAN** (réplica del paper): caras de CelebA y el generador preentrenado de StarGAN,
  ~1,6 GB, sin cuenta. Las caras falsas las generamos nosotros.

Los experimentos bajan lo que necesitan solos. Para bajarlos a mano:

```bash
python scripts/descargar_140k.py
python scripts/descargar_stargan.py
python scripts/preparar_stargan.py
```

Para usar otras imágenes, pasá `--datos <carpeta>` con la estructura
`<carpeta>/{train,valid,test}/{real,fake}/`.

## Reproducir el informe

Cada experimento fija su configuración, baja los datos si faltan, entrena, evalúa y al final
regenera las tablas del informe (`informe/tablas/*.tex`). Si un resultado ya existe no lo
vuelve a calcular; `--rehacer` fuerza todo de nuevo.

```bash
python experimentos/01_replica_stargan.py   # réplica en StarGAN (cuadro tab:general, figura fig:stargan)
python experimentos/02_140k.py              # 140k Faces: CNN, CNN regularizada y SVM (cuadro tab:general)
python experimentos/03_whatsapp.py          # fotos recomprimidas y achicadas (figura fig:whatsapp)
python experimentos/04_umbral.py            # umbral según las reales marcadas (cuadro tab:umbral)
python experimentos/05_generadores_actuales.py  # caras de FLUX, SDXL y DALL-E 3 (cuadro tab:actuales)
python experimentos/06_saliencia.py              # qué mira la CNN de 140k (figuras fig:sal_*)
python experimentos/07_svm_diagonal.py           # SVM con features de la diagonal (exploratorio, no está en el informe)
python experimentos/tablas_informe.py       # solo regenerar las tablas a partir de resultados/
```

Los experimentos 3 y 4 no entrenan: usan los modelos de las corridas anteriores. Si no están en
`resultados/`, los bajan de la [release del repositorio](https://github.com/LucaJaich/detector-gan-coocurrencias/releases/tag/models)
(unos 90 MB cada uno). Sin token de Kaggle se pueden correr solo con el modelo de StarGAN:
`--modelos stargan_jpg`.
El experimento 5 baja una muestra de SFHQ-T2I de Kaggle (también necesita el token). Kaggle limita
los pedidos por minuto, así que la descarga es lenta y puede cortarse: lo bajado se conserva.

Para compilar el informe: `cd informe && pdflatex informe.tex`.

## Uso de las herramientas

```bash
# Modelos ya entrenados (sin entrenar nada): quedan en resultados/<corrida>/mejor.pt
python scripts/descargar_modelos.py

# CNN del paper (GPU). Por defecto 10.000 imágenes por clase y tope de 8 GB de VRAM.
python scripts/entrenar.py --epocas 50

# Variante liviana (CPU, minutos)
python scripts/entrenar_svm.py

# Métricas en test, y con las fotos "como llegan por WhatsApp"
python scripts/evaluar.py --modelo resultados/cnn/mejor.pt
python scripts/evaluar.py --modelo resultados/cnn/mejor.pt --jpeg 75 --escala 0.5

# Una imagen o una carpeta
python scripts/predecir.py foto.jpg --modelo resultados/cnn/mejor.pt

# Formato y calidad JPEG de cada clase
python scripts/diagnostico_jpeg.py --n 300
```

Todos los scripts aceptan `--help`. Los modelos, métricas y figuras quedan en `resultados/`.

### Opciones útiles en un servidor compartido

- `--max-vram-gb 8`: tope de memoria de GPU para el proceso (0 = sin tope). Con batch 40
  la CNN usa bastante menos; al terminar se imprime el pico real.
- `--dispositivo cuda:1`: elegir otra GPU (también en los experimentos).
- `--workers 8`: procesos que calculan las co-ocurrencias en paralelo (el cuello de botella
  suele ser la CPU; también en los experimentos).
- `--max-por-clase 0`: usar todo el train (100.000 imágenes).
- `--paciencia 10`: corta si la pérdida de validación no mejora en 10 épocas (0 = nunca).
- `--dropout 0.5`, `--weight-decay 1e-4`: regularización (el paper no la usa).

## Decisiones que el paper no especifica

- **Vecino**: horizontal, a distancia 1 (`offset = (0, 1)`).
- **Normalización**: cuentas divididas por la cantidad de pares y multiplicadas por 256², así el
  valor medio de una celda es 1 y no depende del tamaño de la imagen (`--norm log` es la alternativa).
- **CNN**: ReLU después de cada convolución y de cada densa; convoluciones sin padding; Adam con
  lr 1e-4 como "variante de SGD adaptativo"; pérdida BCE sobre un logit.
- **Imagen completa**: no se redimensiona antes de calcular la co-ocurrencia, porque eso borraría
  justamente las huellas que busca el método.

Más detalle, y el resultado de cada corrida, en [BITACORA.md](BITACORA.md).
