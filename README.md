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
  en kaggle.com, *Settings > API > Create New Token*, y guardar `kaggle.json` (o `access_token`, en
  el formato nuevo) en `~/.kaggle/`, o definir `KAGGLE_USERNAME` y `KAGGLE_KEY`.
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

Todas las tablas (`informe/tablas/*.tex`) y figuras (`informe/figs/*.png`) del informe salen de los
experimentos de `experimentos/`. Cada uno fija su configuración, baja lo que le falta, calcula y al
final regenera las tablas. Si un resultado ya existe en `resultados/` no lo vuelve a calcular
(`--rehacer` fuerza todo de nuevo), así que se pueden cortar y volver a lanzar.

### Requisitos

- Python 3.10 o más nuevo, con `pip install -e .` (ver *Instalación*).
- GPU NVIDIA recomendada. Lo usamos con una H100 (entrenamiento) y una RTX 5060 Ti de 16 GB (el
  resto). En CPU todo anda, pero evaluar y calcular la saliencia es mucho más lento.
- Unos 10 GB de disco: 140k Faces (~4 GB), StarGAN (~1,6 GB más las ~18.000 caras generadas) y una
  muestra de SFHQ-T2I.
- Token de Kaggle, para 140k Faces y SFHQ-T2I: en kaggle.com, *Settings > API > Create New Token*.
  Sirve tanto `~/.kaggle/kaggle.json` como `~/.kaggle/access_token` (formato nuevo), o las variables
  `KAGGLE_USERNAME` y `KAGGLE_KEY`.
- Para compilar: `pdflatex` con los paquetes de castellano (`babel`), `booktabs` y `hyperref`. En
  Ubuntu: `sudo apt install texlive-latex-extra texlive-lang-spanish`.

### Pasos

Desde la raíz del repo, en este orden:

```bash
# 1. Réplica en StarGAN: baja CelebA y el generador, arma las dos versiones del dataset
#    (generadas en PNG y en JPEG), baja las CNN de la release y las evalúa, y entrena y evalúa la
#    SVM. Figura fig:stargan y filas de StarGAN del cuadro tab:general.
python experimentos/01_replica_stargan.py --sin-entrenar --dispositivo cpu

# 2. 140k Faces: baja el dataset y la CNN de la release, diagnóstico de compresión, evaluación de
#    la CNN, y entrena y evalúa la SVM. Filas de 140k del cuadro tab:general.
python experimentos/02_140k.py --sin-entrenar

# 3. WhatsApp: los modelos con las fotos recomprimidas y achicadas. Figura fig:whatsapp.
python experimentos/03_whatsapp.py

# 4. Umbral elegido por FPR en validación. Cuadro tab:umbral.
python experimentos/04_umbral.py

# 5. Generadores actuales: baja 300 caras por generador de SFHQ-T2I. Cuadro tab:actuales.
python experimentos/05_generadores_actuales.py

# 6. Saliencia de la CNN de 140k. Figuras fig:sal_matriz, fig:sal_diferencia y fig:sal_caras.
python experimentos/06_saliencia.py

# 7. Huella del upsampling en el espectro (StarGAN en JPEG, necesita el paso 1): diferencia de
#    espectros, SVM con 9 frecuencias y ejemplos amplificados. Figura fig:frecuencias.
python experimentos/08_frecuencias.py

# 8. Compilar (dos veces, para las referencias cruzadas).
cd informe && pdflatex informe.tex && pdflatex informe.tex
```

Notas para obtener los mismos números:

- **`--sin-entrenar`.** Los experimentos 1 y 2 usan las CNN de la release ("models", ~270 MB), las
  mismas del informe, en lugar de entrenarlas. Las SVM sí se entrenan (minutos en CPU), y su
  entrenamiento es determinista. Sin esa opción, las CNN se entrenan de cero (horas en GPU) y, como
  el entrenamiento en GPU no es determinista, los números cambian un poco. La corrida 1 de 140k (sin
  regularizar) no está en la release, así que con `--sin-entrenar` se saltea: el 77,2% de validación
  que cita el informe sale de entrenarla (`python experimentos/02_140k.py` sin la opción).
- **Paso 1 con `--dispositivo cpu`.** Las caras generadas de StarGAN del informe se generaron en
  CPU. Generarlas en GPU cambia unos pocos píxeles por redondeo y, con eso, unas pocas predicciones
  (ver la bitácora del 2026-12-07). En CPU el paso tarda alrededor de una hora. Los demás pasos usan
  la GPU si hay.
- **Paso 5.** Kaggle limita los pedidos por minuto, así que la descarga de SFHQ-T2I es lenta y puede
  cortarse. Lo bajado se conserva: alcanza con volver a correr el comando. La muestra se elige con
  semilla fija, así que siempre son las mismas caras.
- **Tablas sin recalcular.** `python experimentos/tablas_informe.py` regenera las tablas a partir de
  lo que ya está en `resultados/`.
- **Exploratorio.** `python experimentos/07_svm_diagonal.py` (SVM con features de la diagonal de la
  co-ocurrencia) no está en el informe. Sus resultados están en la bitácora.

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
