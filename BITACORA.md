# Bitácora del TP

Registro de decisiones, problemas y resultados, para escribir el informe después.
Cada entrada lleva fecha. Los números salen de corridas reales del código de este repo.

---

## 2026-12-04 · Datos del paper (para comparar)

Nataraj et al. (2019) evalúan en dos datasets:

- **CycleGAN**: 36.302 imágenes (18.151 generadas y 18.151 reales), en 10 categorías
  (apple2orange, horse2zebra, summer2winter, cityscapes, facades, map2sat, Ukiyoe,
  Van Gogh, Cezanne, Monet).
- **StarGAN**: 19.990 imágenes. 1.999 reales de CelebA y 17.991 generadas con 5 cambios de
  atributos faciales (pelo, género, edad) y combinaciones.
- Split 50% train / 25% validación / 25% test, 50 épocas, batch 40.
- Resultados en test: 99,71% (CycleGAN) y 99,37% (StarGAN).
- Cruce: entrenar en CycleGAN y probar en StarGAN da 99,49% (Tabla 1; el texto dice 99,45%).
  Entrenar en StarGAN y probar en CycleGAN da 93,42%.
- Tabla 3 (JPEG, en CycleGAN): sin entrenar con JPEG, la accuracy cae a 74,5 / 69,5 / 64,5%
  con calidad 95 / 85 / 75. Entrenando con JPEG sube a 93,8 / 91,6 / 87,3%.

**Observación nuestra (interpretación, no está en el paper):** en StarGAN las reales de CelebA
son JPEG y las generadas probablemente se guardaron en PNG, y las clases están desbalanceadas
1 a 9. Parte del 99% podría venir de detectar la compresión y no la huella de la GAN.
Eso sería coherente con nuestro ~77% en el dataset de Kaggle, donde todo es JPEG. Hay que
verificarlo (ver `diagnostico_jpeg.py` más abajo).

## 2026-12-04 · Decisiones de implementación

El paper no especifica estos detalles, así que los decidimos nosotros:

- **Vecino de la co-ocurrencia**: horizontal, a distancia 1 (`offset = (0, 1)`).
- **Normalización**: cuentas / cantidad de pares × 256², para que el valor medio de una celda sea 1
  y no dependa del tamaño de la imagen. Alternativa disponible: `--norm log`.
- **Imagen completa**: no se redimensiona antes de calcular la co-ocurrencia, porque eso borraría
  la huella que busca el método.
- **CNN**: la del paper (3 bloques conv 3x3 + conv 5x5 + max pool con 32/64/128 filtros, densas
  de 256 y 256). Agregamos ReLU después de cada conv y de cada densa, convoluciones sin padding.
  Queda con ~22 M de parámetros, casi todos en la primera densa (128×26×26 → 256).
- **Optimizador**: el paper dice "una variante de SGD adaptativo". Usamos Adam, lr 1e-4, pérdida BCE
  sobre un logit.
- **Variante liviana**: SVM con kernel RBF sobre la co-ocurrencia agrupada a 32×32 por canal
  (3.072 valores, en log), calibrada para dar probabilidades.
- **Entorno**: proyecto Python con scripts (no notebook). Se desarrolla en una Mac y se entrena en
  un servidor con una H100 compartida, así que `entrenar.py` limita la VRAM con `--max-vram-gb`
  (8 GB por defecto).

## 2026-12-04 · Bug: tope de VRAM en el servidor

`torch.cuda.set_per_process_memory_fraction` falló con
`ValueError: Expected a torch.device with a specified index`, porque le pasábamos
`torch.device("cuda")` sin número de placa. Arreglo: `pick_device` ahora devuelve siempre
`cuda:N` con índice explícito (commit 72c2591). Servidor con Python 3.14.

## 2026-12-04 · Corrida 1: CNN, 10.000 imágenes por clase

Configuración: `python3 entrenar.py` con los valores por defecto (10.000 por clase en train,
2.000 por clase en validación, batch 40, lr 1e-4, sin dropout). ~20 s por época en la H100.

| Época | train loss | train acc | val loss | val acc |
|---|---|---|---|---|
| 1 | 0,683 | 0,557 | 0,656 | 0,627 |
| 4 | 0,523 | 0,734 | 0,542 | 0,721 |
| 7 | 0,409 | 0,810 | **0,489** | 0,764 |
| 11 | 0,212 | 0,913 | 0,663 | **0,772** |
| 15 | 0,064 | 0,977 | 0,934 | 0,770 |
| 19 | 0,039 | 0,987 | 1,042 | 0,763 |

(Se cortó a mano en la época 19.)

**Lectura:** overfitting claro. Train llega a 99% y validación se estanca en 76-77%.
La pérdida de validación tiene su mínimo en la época 7 y después sube sin parar: el modelo se
vuelve cada vez más confiado en predicciones que fallan. Lejos del 99% del paper.

**Hipótesis:**
1. Las imágenes del 140k de Kaggle son todas JPEG, y la compresión borra parte de la huella
   de la GAN (como en la Tabla 3 del paper).
2. La primera densa tiene ~22 M de parámetros para 20.000 imágenes: mucha capacidad para memorizar.

**Próximos pasos:**
- Corte temprano por pérdida de validación (agregado: `--paciencia`, 10 por defecto).
- Regularización: `--dropout 0.5`, `--weight-decay 1e-4` (agregados).
- Más datos: `--max-por-clase 0` usa las 50.000 por clase del train.
- Probar `--norm log`.
- Revisar con qué calidad JPEG viene cada clase: `python diagnostico_jpeg.py`.
- Probar con imágenes sin comprimir (PNG) para separar el efecto de la compresión.

## 2026-12-04 · Diagnóstico de compresión del dataset de Kaggle

`python3 diagnostico_jpeg.py` (300 imágenes por clase del train):

| Clase | Formato | Calidad JPEG estimada | Tamaño |
|---|---|---|---|
| real | JPEG (300/300) | 95 (300/300) | 256x256 |
| generada | JPEG (300/300) | 95 (300/300) | 256x256 |

**Lectura:** las dos clases están guardadas igual (JPEG calidad 95, 256x256). No hay un atajo
por diferencia de formato o de compresión: el detector tiene que encontrar la huella del generador.

**Comparación con el paper (Tabla 3, calidad 95):** entrenando sin compresión y probando con JPEG
daba 74,5%; entrenando con JPEG daba 93,8%. Nosotros entrenamos y probamos con JPEG 95 y
quedamos en ~77%, más cerca del primer caso que del segundo. Ojo: el paper mide en CycleGAN,
no en caras de StyleGAN, así que la comparación es orientativa.

**Hipótesis nueva (a verificar):** en este dataset tanto las caras reales (FFHQ) como las generadas
(StyleGAN) se habrían reducido de 1024x1024 a 256x256. Ese remuestreo promedia píxeles vecinos y
puede borrar buena parte de la huella de la GAN antes de la compresión JPEG. Si es así, la pérdida
de señal viene de dos lados: achicado y JPEG. Para probarlo haría falta conseguir imágenes en
resolución original o generar imágenes propias sin achicar.

## 2026-12-04 · Corrida 2 (parcial): CNN con todo el train y regularización

Configuración: `python3 entrenar.py --max-por-clase 0 --dropout 0.5 --weight-decay 1e-4 --salida resultados/cnn_full`
(50.000 imágenes por clase en train, 2.000 por clase en validación). ~70 s por época en la H100.

| Época | train loss | train acc | val loss | val acc |
|---|---|---|---|---|
| 1 | 0,627 | 0,633 | 0,528 | 0,734 |
| 3 | 0,412 | 0,811 | 0,403 | 0,816 |
| 5 | 0,323 | 0,861 | 0,350 | 0,848 |
| 7 | 0,255 | 0,894 | **0,329** | 0,865 |
| 9 | 0,187 | 0,925 | 0,364 | **0,866** |

(Datos hasta la época 9; la corrida sigue.)

**Lectura:** 5 veces más datos más regularización suben la validación de ~77% a ~86,5%. La mejora
más grande parece venir de los datos (la corrida 1 no tenía regularización, así que no podemos
separar los dos efectos todavía). El overfitting vuelve a aparecer desde la época 7: la pérdida de
validación sube mientras la de train sigue bajando, aunque más despacio que en la corrida 1.

**Criterio de selección del modelo (aclaración):** `mejor.pt` se guarda cuando mejora la
**accuracy** de validación, y el corte temprano mira la **pérdida** de validación (para con 10 épocas
sin mejorar). Por eso la época 9 figura como "mejor" (accuracy 0,8658 > 0,8648) aunque su pérdida
subió. Lo dejamos así a propósito: la accuracy es la métrica que reportamos, y la pérdida es más
sensible para detectar que el modelo empieza a memorizar. Contra: un modelo elegido por accuracy
puede estar más sobreconfiado (probabilidades cerca de 0 o 1 cuando se equivoca), lo que importa si
después elegimos un umbral para controlar los falsos positivos.

## 2026-12-04 · Réplica del paper con StarGAN: armado del dataset

Para validar la implementación con el mismo tipo de datos del paper:

- `descargar_stargan.py` baja de Dropbox las caras de CelebA (versión de los autores de StarGAN,
  1,4 GB, 202.599 caras) y el generador de StarGAN preentrenado (`200000-G.ckpt`, 197 MB).
- `gandetect/stargan_generator.py`: la red generadora de StarGAN, escrita a partir de la descripción
  del paper de StarGAN, para cargar esos pesos públicos. Usar el generador preentrenado es lo mismo
  que hicieron Nataraj et al.; no entrenamos ninguna GAN.
  Detalle: InstanceNorm en modo "train" (normaliza con las estadísticas de cada imagen), como el
  código de prueba de StarGAN. Verificado a ojo con `python3 -m gandetect.stargan_generator`:
  la grilla de 3 caras x 9 cambios sale bien, con artefactos tipo tablero de ajedrez visibles en el
  pelo rubio (la huella que busca la co-ocurrencia).
- `preparar_stargan.py`:
  - **Reales:** las 1.999 caras de test de StarGAN (mezcla con semilla 1234, como su código). El número
    coincide con las 1.999 reales del paper. Recorte central 178x178 y achicado a 128x128.
  - **Falsas:** 9 por cara = 17.991. 5 cambios simples (pelo negro, rubio, castaño, género, edad) y 4
    combinaciones elegidas por nosotros, porque el paper no dice cuáles: género+edad, pelo negro+género,
    pelo rubio+edad, pelo castaño+género+edad.
  - **Split por cara 50/25/25** (semilla 0): train 999 reales / 8.991 falsas, validación 499 / 4.491,
    test 501 / 4.509. Una cara y sus 9 falsas siempre en el mismo split.
  - **Formato:** reales en JPEG 95, falsas en PNG (suponemos que así era el dataset del paper).

**Sobre el desbalance en el paper:** el paper no lo corrige ni lo tiene en cuenta en las métricas.
Solo reporta accuracy (sin AUC, precisión, recall ni errores sobre reales). Lo menciona una sola
vez, como posible causa del 93,42% al entrenar en StarGAN y probar en CycleGAN.

## 2026-12-04 · Corrida 3: réplica en StarGAN

Configuración, lo más parecida al paper (50 épocas, batch 40, lr 1e-4, sin regularización, todas
las imágenes, sin corte temprano):

    python3 entrenar.py --datos datos/stargan --max-por-clase 0 --max-val-por-clase 0 --paciencia 0 --salida resultados/cnn_stargan
    python3 evaluar.py --modelo resultados/cnn_stargan/mejor.pt --datos datos/stargan

~8 s por época en la H100. Train 9.990 imágenes, validación 4.990.

| Época | train loss | train acc | val loss | val acc |
|---|---|---|---|---|
| 1 | 0,305 | 0,906 | 0,355 | 0,893 |
| 4 | 0,164 | 0,951 | 0,168 | 0,952 |
| 8 | 0,068 | 0,978 | 0,138 | 0,964 |
| 11 | 0,021 | 0,994 | **0,120** | 0,961 |
| 12 | 0,016 | 0,995 | 0,139 | **0,969** |
| 17 | 0,000 | 1,000 | 0,258 | 0,968 |
| 20 | 0,000 | 1,000 | 0,316 | 0,966 |

(El log que tenemos llega a la época 20 de 50. `mejor.pt` es la época 12, la de mejor accuracy de validación.)

**Test (501 reales, 4.509 falsas), umbral 0,5:**

| Métrica | Nosotros | Paper |
|---|---|---|
| Accuracy | 96,9% | 99,37% |
| AUC | 0,971 | no reporta |
| Falsas detectadas | 99,3% | no reporta |
| Reales marcadas como IA | **24,5%** (~123 de 501) | no reporta |
| Accuracy balanceada (promedio de las dos clases) | 87,4% | no reporta |

**Lectura:**
- La accuracy (96,9%) queda 2,5 puntos debajo del paper, pero con 90% de falsas la base de "decir
  siempre falsa" ya es 90%, así que la accuracy sola es engañosa.
- El modelo detecta casi todas las falsas, pero marca como IA **una de cada cuatro caras reales**. Para el
  diario, que pregunta justamente cuánto se equivoca con fotos reales, eso es un problema serio. El paper
  no permite saber si a ellos les pasaba lo mismo, porque solo reporta accuracy.
- El AUC de 0,971 sugiere que el modelo ordena bien (las falsas suelen tener más probabilidad que las
  reales), y que parte del problema es el umbral de 0,5 con clases desbalanceadas. Un umbral más alto
  bajaría las reales marcadas a cambio de detectar menos falsas.
- Overfitting claro: train llega a 100% en la época 17 y la pérdida de validación tiene su mínimo en la
  época 11 (0,120) y después crece, aunque la accuracy de validación se mantiene en ~96-97%.
- Aun con reales en JPEG y falsas en PNG (el posible atajo de formato), el modelo no llega al 99%.
  Esto se contrasta en el paso siguiente.

**Próximos pasos:**
- Paso 5: repetir con las dos clases en el mismo formato (`preparar_stargan.py --formato-real png`).
- Elegir el umbral en validación para fijar la tasa de reales marcadas como IA (por ejemplo, 5%).
- Balancear el train con más caras reales de CelebA (hay 200 mil) o con pesos por clase.

## 2026-12-04 · Corrida 4 (parcial): StarGAN con las dos clases en JPEG 95

Objetivo: sacar el posible atajo de formato. Las reales de CelebA ya vienen en JPEG desde el origen
(guardarlas en PNG no borra esos rastros), y las falsas de StarGAN nunca pasaron por JPEG. Guardando
las dos clases en JPEG 95, las dos tienen la misma compresión encima.

    python3 preparar_stargan.py --formato-falsa jpg --salida datos/stargan_jpg
    python3 entrenar.py --datos datos/stargan_jpg --max-por-clase 0 --max-val-por-clase 0 --paciencia 0 --salida resultados/cnn_stargan_jpg

Resultado parcial (según Luca): la accuracy de validación se estanca en ~93%, contra ~96,9% con
reales JPEG y falsas PNG. Falta la evaluación en test (AUC y reales marcadas como IA).

**Lectura preliminar:** con 90% de falsas, la base de "decir siempre falsa" es 90%. Medido como
margen sobre esa base, el modelo pasa de ~6,9 puntos a ~3 puntos, y el error se duplica (de ~3% a ~7%).
Es decir, una parte importante de lo que el modelo "detectaba" en la corrida 3 parece haber sido la
diferencia de formato y no la huella de StarGAN. Hay que confirmarlo con las métricas de test.

## 2026-12-04 · Corrida 4: resultado en test (StarGAN, las dos clases en JPEG 95)

    python3 evaluar.py --modelo <modelo de la corrida 4>/mejor.pt --datos datos/stargan_jpg

Test (501 reales, 4.509 falsas), umbral 0,5, comparado con la corrida 3:

| Métrica | Corrida 3: reales JPEG, falsas PNG | Corrida 4: las dos en JPEG 95 | Paper |
|---|---|---|---|
| Accuracy | 96,9% | 94,75% | 99,37% |
| AUC | 0,971 | 0,886 | no reporta |
| Falsas detectadas | 99,3% | 99,84% | no reporta |
| Reales marcadas como IA | 24,5% | **51,1%** | no reporta |
| Accuracy balanceada | 87,4% | 74,4% | no reporta |

**Conclusión:** cuando las dos clases tienen el mismo formato, el modelo marca como IA **la mitad de
las caras reales**, y el AUC cae de 0,97 a 0,89. La accuracy baja solo 2 puntos porque el 90% de las
imágenes son falsas y las sigue detectando casi todas: es el ejemplo perfecto de por qué la accuracy
sola engaña con clases desbalanceadas. Buena parte del desempeño de la corrida 3 venía del atajo de
formato (JPEG contra PNG) y no de la huella de StarGAN. Como el paper solo reporta accuracy sobre un
dataset con este mismo desbalance y probablemente la misma diferencia de formato, su 99,37% podría
estar inflado por el mismo efecto. Es una hipótesis nuestra: no tenemos su dataset para comprobarlo.

**A confirmar:** en qué carpeta quedó el modelo de la corrida 4. Si se entrenó con
`--salida resultados/cnn_stargan`, pisó el modelo de la corrida 3 (los números de la corrida 3 ya
están anotados arriba, pero para regenerar sus figuras habría que reentrenarla).

## 2026-12-04 · Corridas 3 y 4 definitivas (reemplazan los números de arriba)

Se reentrenaron las dos variantes en carpetas separadas (así ninguna pisa a la otra) y con corte
temprano de 5 épocas:

    python3 entrenar.py --datos datos/stargan     --max-por-clase 0 --max-val-por-clase 0 --paciencia 5 --salida resultados/cnn_stargan_png
    python3 entrenar.py --datos datos/stargan_jpg --max-por-clase 0 --max-val-por-clase 0 --paciencia 5 --salida resultados/cnn_stargan_jpg
    python3 evaluar.py --modelo resultados/cnn_stargan_png/mejor.pt --datos datos/stargan
    python3 evaluar.py --modelo resultados/cnn_stargan_jpg/mejor.pt --datos datos/stargan_jpg

(`cnn_stargan_png` es la variante "reales JPEG, falsas PNG", la que suponemos igual al paper.)

Test (501 reales, 4.509 falsas), umbral 0,5:

| Métrica | Reales JPEG, falsas PNG | Las dos en JPEG 95 | Paper |
|---|---|---|---|
| Accuracy | 96,93% | 94,09% | 99,37% |
| AUC | 0,971 | 0,867 | no reporta |
| Falsas detectadas | 99,31% | 99,11% | no reporta |
| Reales marcadas como IA | 24,55% | **51,10%** | no reporta |
| Accuracy balanceada | 87,4% | 74,0% | no reporta |

- La variante JPEG+PNG da exactamente lo mismo que con 50 épocas: misma semilla y el mejor modelo de
  validación (época 12) cae antes del corte, así que el corte temprano no cambia nada.
- La variante JPEG queda un poco peor que la corrida 4 anterior (AUC 0,867 contra 0,886). Las dos
  corridas JPEG coinciden en 51,1% de reales marcadas como IA (256 de 501).
- La conclusión de la corrida 4 se mantiene: con el mismo formato en las dos clases, el detector marca
  como IA la mitad de las caras reales. Buena parte del desempeño con JPEG+PNG venía del atajo de formato.

## 2026-12-05 · Reorganización del repositorio

Para cumplir con "código limpio" y "las tablas y figuras del informe tienen que salir del código":

- `gandetect/` sigue siendo el método. Se le sumó la lógica que antes estaba en los scripts:
  `entrenamiento.py`, `evaluacion.py`, `svm.py`, `datasets.py` (descargas y armado de StarGAN),
  `diagnostico.py` y `rutas.py`. Se instala con `pip install -e .` (`pyproject.toml`, que
  reemplaza a `requirements.txt`).
- Los scripts pasaron a `scripts/` y quedaron como envoltorios finitos. `descargar_datos.py` ahora
  es `scripts/descargar_140k.py`; `prueba_rapida.py` es `tests/test_humo.py`.
- Nuevo `experimentos/`: un script por experimento del informe con la configuración exacta de las
  corridas de esta bitácora (`01_replica_stargan.py`: corridas 3 y 4 definitivas;
  `02_140k.py`: corridas 1 y 2 y la SVM) y `tablas_informe.py`, que arma los cuadros del informe
  desde `resultados/`. El informe ya no tiene números de tablas escritos a mano.
- Los comandos de las entradas anteriores quedan como se corrieron: `python3 entrenar.py ...`
  ahora es `python scripts/entrenar.py ...` con los mismos argumentos.

Dos cosas que aparecieron al reorganizar:

- **Bug con Python 3.14:** `evaluar --jpeg/--escala` con `--workers` > 0 fallaba con
  `PicklingError`. Desde Python 3.14, Linux arranca los procesos del DataLoader con
  "forkserver", que tiene que serializar la transformación, y era una función local.
  Ahora es una clase (`transforms.WhatsApp`). Afectaba justo a la evaluación tipo WhatsApp.
- **Redondeo:** las reales marcadas como IA en StarGAN JPEG/PNG son 123 de 501 = 24,55%, que
  redondeado a un decimal da 24,6% (el informe decía 24,5%).

## 2026-12-07 · Modelos publicados y experimentos de WhatsApp y umbral

**Modelos en la release.** Luca subió tres modelos a la release `models` del repositorio:
`cnn_startgan_png.pt` (corrida 3; el nombre tiene una errata), `cnn_stargan_jpg.pt` (corrida 4) y
`cnn_stylegan.pt` (corrida 2, 140k Faces). `scripts/descargar_modelos.py` los baja a
`resultados/<corrida>/mejor.pt`. Lo que guardan los checkpoints:

| Modelo | Época elegida | Acc. validación |
|---|---|---|
| corrida 3 (StarGAN JPEG/PNG) | 12 | 96,9% |
| corrida 4 (StarGAN JPEG/JPEG) | 7 | 93,6% |
| corrida 2 (140k) | 10 | **87,0%** |

La corrida 2 había quedado anotada como parcial (86,6% en la época 9); terminó con 87,0% en la
época 10. La release no trae `historial.csv` ni `metricas.json`, así que la columna de validación
del cuadro general sigue saliendo como "falta" hasta tenerlos.

Como los modelos ahora se bajan de internet, `load_cnn` los carga con `weights_only=True`: solo
tensores y tipos simples, sin ejecutar código del archivo. Los tres checkpoints cargan así.

**Experimento 3, WhatsApp (`experimentos/03_whatsapp.py`).** Sin reentrenar, cada modelo se prueba
en su conjunto de prueba con las imágenes recomprimidas en JPEG 95/85/75/50, achicadas al 75% y
al 50%, y achicadas al 50% + JPEG 75. Escribe `informe/figs/whatsapp.png` y el cuadro
`tab:whatsapp` (AUC y accuracy balanceada).

**Experimento 4, umbral (`experimentos/04_umbral.py`).** El umbral se elige con las reales de
validación para que, como mucho, 10%, 5% o 1% queden marcadas como IA, y se mide en prueba (limpia
y tipo WhatsApp). También informa "alertas falsas": de las fotos marcadas, qué fracción es real,
**suponiendo** que 1 de cada 10 fotos que llegan es generada (supuesto nuestro, no del diario).
Escribe `resultados/<corrida>/umbral.json`, `informe/figs/umbral.png` y el cuadro `tab:umbral`.

Los dos se pueden correr sin token de Kaggle con `--modelos stargan_jpg stargan_png`.

**StarGAN reconstruido en otra máquina (CPU).** Para correr los experimentos 3 y 4 sin el servidor,
`01_replica_stargan.py` volvió a armar los dos datasets StarGAN y evaluó los modelos de la release.
Las reales salen idénticas (mismas semillas): 123 y 256 de 501 marcadas, como antes. Las generadas
difieren en unas pocas imágenes, probablemente porque acá se generaron en CPU y en el servidor en
GPU, y al guardar a 8 bits algunos píxeles redondean distinto:

| Prueba | JPEG/PNG servidor | JPEG/PNG local | JPEG/JPEG servidor | JPEG/JPEG local |
|---|---|---|---|---|
| Accuracy | 96,93% | 96,83% | 94,09% | 94,13% |
| AUC | 0,971 | 0,972 | 0,867 | 0,866 |
| Generadas detectadas | 99,31% | 99,20% | 99,11% | 99,16% |
| Reales marcadas | 24,55% | 24,55% | 51,10% | 51,10% |
| Acc. balanceada | 87,4% | 87,3% | 74,0% | 74,0% |

El informe pasa a usar los números locales, porque sus tablas salen de estos resultados y los
experimentos 3 y 4 usan estos mismos datos. Ninguna conclusión cambia.

## 2026-12-07 · 140k Faces en prueba, SVM en StarGAN, y WhatsApp y umbral con 140k

Corrido en una PC con RTX 5060 Ti (16 GB), con el modelo de la corrida 2 bajado de la release y el
dataset bajado con `kagglehub`. Diagnóstico de compresión en train, valid y test: las dos clases en
JPEG 95 y 256x256 en los tres splits. Comparando los hashes de las 140.000 imágenes, no hay ninguna
repetida entre train, valid y test.

**Prueba (5.000 por clase), umbral 0,5:**

| Modelo | Accuracy | AUC | Reales marcadas | Generadas detectadas |
|---|---|---|---|---|
| CNN corrida 2 | 86,7% | 0,938 | 15,0% | 88,4% |
| SVM (32x32, 3.000 por clase) | 70,0% | 0,770 | 28,1% | 68,0% |

La CNN generaliza: 87,0% en validación, 86,7% en prueba (87,1% con otra muestra de prueba).

**SVM en StarGAN** (`01_replica_stargan.py` ahora la entrena; 999 reales y 3.000 generadas):

| Variante | CNN AUC | SVM AUC | SVM reales marcadas |
|---|---|---|---|
| JPEG/PNG | 0,972 | 0,961 | 20,0% |
| JPEG/JPEG | 0,866 | 0,787 | 65,7% |

Con el atajo de formato la SVM casi iguala a la CNN; sin él, la CNN aporta (igual que en 140k).

**WhatsApp con 140k:** JPEG 95 no cambia nada (AUC 0,937); JPEG 85/75/50 dan AUC 0,881/0,800/0,617
y detectan 72,8/49,0/10,8% de las generadas. Achicar al 75/50% da AUC 0,854/0,806 y detecta 61,3/23,5%.
Achicada al 50% + JPEG 75: AUC 0,645, detecta 8,7%. Las reales marcadas también bajan (15,0% → 2,6%):
el modelo pasa a ver todo como real. En StarGAN, en cambio, el achicado subía las reales marcadas.

**Umbral con 140k:** 5% de reales en validación → umbral 0,928, prueba 4,9% reales / 67,6%
detectadas (40% de alertas falsas con 1 de cada 10 generadas); 1% → 0,995, 1,1% / 33,8% (22%).
Con fotos tipo WhatsApp y el umbral del 5%: 0,7% reales / 3,2% detectadas.

La fila de la corrida 1 (sin regularización) sale del cuadro general: su modelo no está en la
release y la reemplazó la corrida 2. Su 77,2% de validación queda en el texto.

**Métricas con nombres clásicos.** Las tablas, la figura de WhatsApp y el texto pasan a precisión,
recall y FPR (clase positiva: generada), en lugar de "generadas detectadas" (= recall), "reales
marcadas" (= FPR) y "alertas falsas" (= 1 − precisión con 1 de cada 10 generadas, que se sacó junto
con ese supuesto). `umbral.json` guarda `fpr`, `recall` y `precision`. La precisión se informa con la
proporción de cada conjunto de prueba (50% generadas en 140k, 90% en StarGAN); el texto aclara una
vez cuánto bajaría con 1 de cada 10 (60% con FPR 5% en 140k).

## 2026-12-07 · Experimento 5: generadores actuales (SFHQ-T2I)

`experimentos/05_generadores_actuales.py`: el modelo de 140k (corrida 2), sin reentrenar, con caras
de SFHQ-T2I (Kaggle, `selfishgene/sfhq-t2i-synthetic-faces-from-text-2-image-models`, versión 1):
FLUX.1 pro/dev/schnell, SDXL y DALL-E 3, 1024x1024 en JPEG. El dataset entero son ~122.000 caras y
~23 GB, así que `datasets.descargar_sfhq` baja archivos sueltos elegidos con el CSV de metadatos:
cada generador se mezcla con semilla fija y se toman las primeras n (las muestras son anidadas),
bajando en ronda para que un corte deje cantidades parejas.

**Límite de Kaggle:** la API corta con error 429 (demasiados pedidos). Con 16 hilos cortó enseguida;
con 4 hilos, versión fija del dataset (un pedido por archivo) y reintentos anduvo a ~0,7 caras/s
hasta ~1.170 caras, y después Kaggle dejó de responder aun reintentando 8 veces. Se corrió con lo
bajado: 233 a 236 caras por generador (se pidieron 300).

Reales: las 5.000 de prueba de 140k. Umbral FPR 5%: el elegido en validación (0,928).

| Generador | AUC tal cual | Recall 0,5 | Recall FPR 5% | AUC igualadas (256, JPEG 95) | Recall 0,5 | Recall FPR 5% |
|---|---|---|---|---|---|---|
| StyleGAN (referencia) | 0,938 | 88,4% | 67,6% | — | — | — |
| FLUX.1 pro | 0,454 | 9,4% | 2,6% | 0,239 | 1,3% | 0,4% |
| FLUX.1 dev | 0,204 | 3,4% | 0,9% | 0,164 | 0,9% | 0,4% |
| FLUX.1 schnell | 0,257 | 3,8% | 0,9% | 0,308 | 4,7% | 1,7% |
| SDXL | 0,436 | 18,9% | 5,6% | 0,381 | 6,0% | 1,3% |
| DALL-E 3 | 0,443 | 11,9% | 3,0% | 0,285 | 3,0% | 0,4% |

**Lectura:** no detecta ninguno. AUC < 0,5 en todos: les da menos probabilidad de ser generadas que a
las fotos reales. Igualar tamaño y formato no ayuda, así que no es el formato: el modelo aprendió la
huella de StyleGAN, no una de "imagen generada".

**Actualización (2026-12-08): 300 caras por generador.** Al día siguiente Kaggle volvió a responder
y se completó la muestra a 300 por generador (el experimento ahora recalcula si cambia la cantidad
de caras, y el valor por defecto es 300). Los números casi no cambian:

| Generador | AUC tal cual | Recall 0,5 | Recall FPR 5% | AUC igualadas | Recall 0,5 | Recall FPR 5% |
|---|---|---|---|---|---|---|
| FLUX.1 pro | 0,442 | 9,0% | 2,0% | 0,236 | 1,3% | 0,3% |
| FLUX.1 dev | 0,214 | 3,7% | 0,7% | 0,168 | 0,7% | 0,3% |
| FLUX.1 schnell | 0,256 | 3,3% | 0,7% | 0,311 | 4,3% | 1,3% |
| SDXL | 0,441 | 20,0% | 7,0% | 0,380 | 7,0% | 2,3% |
| DALL-E 3 | 0,441 | 11,3% | 2,7% | 0,286 | 2,3% | 0,3% |

## 2026-12-08 · Saliencia: qué mira la CNN de 140k

`experimentos/06_saliencia.py`, con 1.000 imágenes de prueba por clase. La CNN ve la matriz de
co-ocurrencia, así que la saliencia es gradiente × entrada del logit respecto de cada celda (i, j),
sumado sobre R, G y B. Para volver a la imagen, cada par de vecinos recibe la saliencia de su celda
por 256² / cantidad de pares; la suma sobre la imagen da exactamente la suma sobre la matriz
(verificado). Es una aproximación de primer orden: su suma tiene el signo del logit pero no su valor.

- Los mapas de reales y generadas son casi iguales: bandas paralelas a la diagonal que alternan de
  signo. Por diferencia entre vecinos: ±1 empuja a "generada", 3 a 5 a "real", 7 a 12 a "generada"
  (débil). Vecinos idénticos empujan a "real" en las reales (−5,2) pero no en las generadas (+0,6):
  las reales tienen más (13,0% de los pares contra 12,4%), sobre todo en tonos oscuros.
- Bordes: los pares con |j − i| > 16 son el 11,6% de la matriz de las reales pero el 30,8% de la
  importancia. Valores saturados (0 o 255): 0,4% de la importancia. Canales: G 42%, R 32%, B 26%.
- Sobre la imagen: el cuarto central tiene el 25,0% de la importancia, igual que su área. Aporta lo
  que tiene textura y bordes (pelo, ojos, anteojos, barba); la piel y los fondos lisos casi no.
- Falta la prueba causal (borrar bandas de la matriz y medir la caída de la AUC).

## 2026-12-08 · SVM con features de la diagonal (exploratorio)

`experimentos/07_svm_diagonal.py`. La saliencia muestra que la CNN decide por la diferencia j − i y, en
segundo lugar, por el tono. En lugar de las celdas sueltas (la importancia está muy repartida: hacen
falta ~9.000 celdas para cubrir el 50%), se resume cada matriz a lo largo de la diagonal, en log y
estandarizado. Grilla: lineal (LinearSVC, C 0,01 a 10) y RBF (C 1 a 10.000, gamma 0,01 a 1 vez
1/n.º de features), elegida por AUC en validación (2.000 por clase), entrenada con 3.000 por clase.
Resultados en held-out (5.000 por clase), umbral 0 de la SVM:

| Features | Mejor (validación) | AUC held-out | Accuracy | Recall | FPR |
|---|---|---|---|---|---|
| A (diferencias, 99) | rbf, C=100, gamma 0,001 | 0,712 | 66,3% | 78,5% | 45,9% |
| B (banda x 8 tonos, 408) | rbf, C=100, gamma 0,00074 | 0,793 | 71,9% | 74,3% | 30,4% |
| C (banda x 16 tonos, 816) | rbf, C=100, gamma 0,00012 | 0,805 | 72,5% | 75,3% | 30,3% |

Referencia: SVM anterior (matriz 32x32, 3.072 features) AUC 0,770; CNN 0,938. La banda con el tono
(C, 816 features) supera a la SVM anterior con un cuarto de las features, pero queda lejos de la CNN.
La primera corrida se trabó con SVC(kernel="linear") y C alto; con LinearSVC tarda segundos. Las
features quedan en resultados/svm_diagonal/features_*.npz.

## 2026-12-13 · Experimento 8: la huella del upsampling en el espectro

`experimentos/08_frecuencias.py`, con StarGAN y las dos clases en JPEG 95 (sin atajo de formato).
Antes se probaron variantes en scripts sueltos; acá queda solo la elegida.

**Frecuencias de la teoría.** El generador de StarGAN agranda con dos capas x2: patrones de período
2 y 4 píxeles, o sea 0, ±1/4 y 1/2 ciclos por píxel en cada eje (9 frecuencias contando una de cada
par simétrico). Se compararon con 9 frecuencias elegidas por datos (máximos locales de la diferencia
de espectros en train): las de la teoría rinden igual o mejor. Los datos eligen 4 o 5 de las mismas
frecuencias y el resto en manchas difusas, a veces varios puntos de la misma mancha.

**Espectro sin residuo.** Primero se usó el residuo (imagen menos mediana 3x3). Sin residuo, sobre la
luminancia menos su media con ventana de Hann, rinde mejor (AUC 0,806 → 0,871 con teoría y energía):
la mediana resalta los bordes, que meten energía en todas las frecuencias altas. Promediar los tres
canales en lugar de usar la luminancia da 0,851.

**SVM (RBF, C=1, clases balanceadas)** sobre el log de la energía en esas 9 frecuencias, entrenada con
las 999 reales y 3.000 generadas de train: **AUC held-out 0,871**, a la par de la CNN de la réplica
(0,866). Con 501 reales en held-out la diferencia no es significativa.

**Ejemplos amplificados.** Multiplicando las 9 frecuencias, la grilla aparece igual en reales y
generadas: las de período 4 horizontales y verticales coinciden con los bloques de 8x8 del JPEG.
Amplitud media del patrón en los 501 pares held-out (real / su versión de pelo rubio):

| Frecuencias | Reales | Generadas | Generada > su real |
|---|---|---|---|
| Período 4 en ejes | 0,78 | 0,90 (x1,14) | 77% |
| Período 4 diagonal | 0,24 | 0,45 (x1,87) | 88% |
| Período 2 | 0,15 | 0,29 (x1,90) | 94% |
| Mixtas | 0,10 | 0,11 (x1,06) | 61% |

Para la figura se amplifican solo la diagonal de período 4 y el período 2 (el tablero), por 15.
El patrón también aparece en las reales, más débil.

**Relación con la CNN (pruebas sueltas, no en el repo).** Sumarle a una real el tablero de su versión
generada sube P(IA), pero sumarle la componente en esas frecuencias de otra real, con la misma energía,
la sube igual: el modelo reacciona a la energía en esas frecuencias, no al patrón de StarGAN en sí.
Y la fracción de pares de vecinos iguales sola no explica la CNN (AUC 0,54 en 140k, 0,64 en StarGAN).
