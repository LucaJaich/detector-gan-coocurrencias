# Detector de imágenes generadas por IA con matrices de co-ocurrencia

Implementación propia de Nataraj et al. (2019), *Detecting GAN Generated Fake Images
Using Co-occurrence Matrices* (arXiv:1903.06836), para el TP final de ERV 2026.

Para cada canal R, G y B se calcula la matriz de co-ocurrencia de 256x256 entre cada
píxel y su vecino de la derecha. El tensor de 3x256x256 resultante entra a una CNN
chica (6 convoluciones + 2 densas) que decide si la imagen es real o generada.
También hay una variante liviana con SVM que corre en CPU.

## Instalación (cualquier PC o servidor)

Requiere Python 3.10 o más nuevo.

```bash
git clone https://github.com/LucaJaich/detector-gan-coocurrencias.git detector_gan
cd detector_gan
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

En Linux, `pip install torch` ya trae soporte CUDA. Si la GPU no aparece
(`python -c "import torch; print(torch.cuda.is_available())"` da `False`), instalá
la versión que corresponda a tu driver siguiendo https://pytorch.org/get-started/locally/.

Para comprobar que todo anda sin bajar datos:

```bash
python prueba_rapida.py
```

Arma un dataset sintético chico y corre entrenamiento, evaluación, SVM y predicción
(tarda 1 o 2 minutos en CPU). Sus números no significan nada.

## Datos

Usamos [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
(caras reales de FFHQ y caras generadas con StyleGAN, ~4 GB). Hace falta un token de Kaggle:
en kaggle.com, *Settings > API > Create New Token*, y guardar `kaggle.json` en `~/.kaggle/`
o definir `KAGGLE_USERNAME` y `KAGGLE_KEY`. Después:

```bash
python descargar_datos.py
```

La ruta queda en `datos/ruta_140k.txt` y los demás scripts la toman sola. Para usar
otras imágenes, pasá `--datos <carpeta>` con la estructura
`<carpeta>/{train,valid,test}/{real,fake}/`.

## Uso

```bash
# CNN del paper (GPU). Por defecto 10.000 imágenes por clase y tope de 8 GB de VRAM.
python entrenar.py --epocas 50

# Variante liviana (CPU, minutos)
python entrenar_svm.py

# Métricas en test, y con las fotos "como llegan por WhatsApp"
python evaluar.py --modelo resultados/cnn/mejor.pt
python evaluar.py --modelo resultados/cnn/mejor.pt --jpeg 75 --escala 0.5

# Una imagen o una carpeta
python predecir.py foto.jpg --modelo resultados/cnn/mejor.pt
```

Todos los scripts aceptan `--help`. Las tablas y figuras quedan en `resultados/`.

### Opciones útiles en un servidor compartido

- `--max-vram-gb 8`: tope de memoria de GPU para el proceso (0 = sin tope). Con batch 40
  la CNN usa bastante menos; al terminar se imprime el pico real.
- `--dispositivo cuda:1`: elegir otra GPU.
- `--workers 8`: procesos que calculan las co-ocurrencias en paralelo (el cuello de botella suele ser la CPU).
- `--max-por-clase 0`: usar todo el train (100.000 imágenes).
- `--paciencia 10`: corta si la pérdida de validación no mejora en 10 épocas (0 = nunca).
- `--dropout 0.5`, `--weight-decay 1e-4`: regularización (el paper no la usa).

### Diagnóstico de compresión

```bash
python diagnostico_jpeg.py --n 300
```

Estima con qué calidad JPEG vienen guardadas las imágenes reales y las generadas.

## Bitácora

Las decisiones, problemas y resultados de cada corrida están en [BITACORA.md](BITACORA.md).

## Estructura

```
gandetect/
  cooccurrence.py   matrices de co-ocurrencia (con NumPy, sin librerías de textura)
  model.py          CNN del paper
  data.py           lectura del dataset
  transforms.py     recompresión JPEG y achicado
  detector.py       carga de modelos y predicción sobre una imagen
  metrics.py        métricas y figuras
descargar_datos.py  entrenar.py  entrenar_svm.py  evaluar.py  predecir.py
prueba_rapida.py  diagnostico_jpeg.py  BITACORA.md
```

## Decisiones que el paper no especifica

- **Vecino**: horizontal, a distancia 1 (`offset = (0, 1)`).
- **Normalización**: cuentas divididas por la cantidad de pares y multiplicadas por 256², así el
  valor medio de una celda es 1 y no depende del tamaño de la imagen (`--norm log` es la alternativa).
- **CNN**: ReLU después de cada convolución y de cada densa; convoluciones sin padding; Adam con
  lr 1e-4 como "variante de SGD adaptativo"; pérdida BCE sobre un logit.
- **Imagen completa**: no se redimensiona antes de calcular la co-ocurrencia, porque eso borraría
  justamente las huellas que busca el método.
