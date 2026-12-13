# Guión de la presentación (15 min)

**¿Real o generada? Detección de imágenes de GAN con matrices de co-ocurrencia**

Cada bloque tiene: tiempo aproximado, qué va en la diapositiva y qué decir. Los números son los
que vale la pena decir en voz alta; el resto queda en el informe.

| # | Bloque | Tiempo | Acumulado |
|---|--------|--------|-----------|
| 1 | El caso: La Lupa | 1:00 | 1:00 |
| 2 | Qué es una GAN y por qué deja huella | 2:30 | 3:30 |
| 3 | La co-ocurrencia y lo que hace el paper | 2:00 | 5:30 |
| 4 | Réplica en StarGAN y el atajo del formato | 2:00 | 7:30 |
| 5 | La huella en el espectro | 1:00 | 8:30 |
| 6 | Un dataset sin atajo y qué mira el detector | 2:00 | 10:30 |
| 7 | ¿Sirve con los generadores de hoy? | 1:15 | 11:45 |
| 8 | ¿Aguanta WhatsApp? | 1:15 | 13:00 |
| 9 | ¿Cuántas fotos reales marca como falsas? | 1:15 | 14:15 |
| 10 | Conclusión | 0:45 | 15:00 |

---

## 1. El caso: La Lupa (1:00)

**En pantalla:** título, el cliente y las tres preguntas.

**Qué decir:**

> El problema que se planteaba era de un diario al que le llegan por WhatsApp
> muchísimas fotos virales por día, y, como cada vez más son generadas por IA, no pueden distinguir las reales. Nos pasaron un paper de 2019, que plantea un método para detectar imágenes generadas con IA con más de 99% de accuracy.
>
> Nos hicieron tres preguntas: si sirve con los generadores de hoy, si aguanta las fotos que llegan
> comprimidas y achicadas por WhatsApp, y cuántas fotos reales marca como falsas. 
>
> Antes de responder, queremos explicar por qué este método funciona: por qué una red neuronal de tipo GAN deja una huella en la imagen que se puede medir.

---

## 2. Qué es una GAN y por qué deja huella (2:30)

**En pantalla:** el diagrama del generador y el diagrama del upsampling.

### 2a. Cómo arma la imagen una GAN

```mermaid
flowchart LR
    z["Ruido / imagen de entrada"] --> f0["Mapa de características<br/>chico"]
    f0 --> u1["Upsampling ×2"]
    u1 --> u2["Upsampling ×2"]
    u2 --> img["Imagen generada<br/>tamaño completo"]
    img --> D{"Discriminador:<br/>¿real o generada?"}
    real["Fotos reales"] --> D
    D -.->|corrige al generador| f0
```

**Qué decir:**

> Una GAN son dos redes que compiten. El generador fabrica imágenes y el discriminador intenta
> distinguirlas de fotos reales; el generador aprende a engañarlo. Lo importante para nosotros es
> *cómo* fabrica la imagen el generador: comienza de un mapa de features
> chico y lo agranda varias veces, duplicando el tamaño en cada paso. Esas capas que agrandan se
> llaman capas de *upsampling*, y ahí esto es lo que genera la huella.

### 2b. El artefacto del upsampling

Ejemplo en una dimensión: una convolución transpuesta que duplica el tamaño (paso 2) con un filtro
de 3 pesos `w0, w1, w2`. Cada valor de entrada se "reparte" en 3 píxeles de salida.

```mermaid
flowchart LR
    subgraph E["Entrada"]
        direction TB
        a((a))
        b((b))
        c((c))
    end
    subgraph S["Salida, el doble de grande"]
        direction TB
        y1["y1 = w1·a"]
        y2["y2 = w2·a + w0·b"]
        y3["y3 = w1·b"]
        y4["y4 = w2·b + w0·c"]
        y5["y5 = w1·c"]
    end
    a -- w1 --> y1
    a -- w2 --> y2
    b -- w0 --> y2
    b -- w1 --> y3
    b -- w2 --> y4
    c -- w0 --> y4
    c -- w1 --> y5

    classDef uno fill:#dbeafe,stroke:#1e40af,color:#000
    classDef dos fill:#fecaca,stroke:#991b1b,color:#000
    class y1,y3,y5 uno
    class y2,y4 dos
```

Los píxeles azules salen de **un** valor de entrada y los rojos de la **suma de dos**. En una imagen
(dos dimensiones) eso se combina en filas y columnas, y la cantidad de aportes por píxel queda así:

```
1 2 1 2 1 2
2 4 2 4 2 4
1 2 1 2 1 2
2 4 2 4 2 4
```

Un patrón que se repite cada 2 píxeles: el **tablero de ajedrez**.

**Qué decir:**

> Miren este ejemplo en una dimensión. Para duplicar el tamaño, cada valor de entrada se reparte en
> tres píxeles de salida con los mismos tres pesos. Los píxeles azules reciben un solo aporte; los
> rojos, la suma de dos. Entonces los píxeles pares y los impares se calculan *distinto*, y eso se
> repite en toda la imagen con los mismos pesos. En dos dimensiones queda un patrón de 1, 2 y 4
> aportes que genera un patrón como si fuera un tablero de ajedrez.
>
> El entrenamiento intenta disimularlo, pero no lo borra del todo: queda una correlación periódica
> entre píxeles vecinos que no se ve a simple vista. Y si hay dos capas que duplican, como en
> StarGAN, aparece un patrón cada 2 píxeles y otro cada 4. Esto lo vamos a ver medido más adelante.
>
> Una foto de cámara también tiene estructura entre vecinos, por el sensor, la interpolación de
> colores o el JPEG, pero es otra. La idea del paper es medir esa diferencia.

*(Si se puede, mostrar `figs/stargan_grilla.png`: en el pelo rubio se ve el tablero a simple vista.)*

---

## 3. La co-ocurrencia y lo que hace el paper (2:00)

**En pantalla:** ejemplo chico de co-ocurrencia y el pipeline.

Ejemplo: una fila de píxeles `10 10 11 13` da los pares de vecinos `(10,10)`, `(10,11)`, `(11,13)`.
La matriz de co-ocurrencia suma 1 en cada una de esas celdas.

```mermaid
flowchart LR
    img["Imagen RGB"] --> R["Canal R"] & G["Canal G"] & B["Canal B"]
    R --> cR["Co-ocurrencia<br/>256×256"]
    G --> cG["Co-ocurrencia<br/>256×256"]
    B --> cB["Co-ocurrencia<br/>256×256"]
    cR & cG & cB --> T["Tensor 3×256×256"]
    T --> cnn["CNN chica<br/>3 bloques conv + 2 densas"]
    cnn --> out{"¿Real o generada?"}
```

**Qué decir:**

> ¿Cómo se mide una correlación entre vecinos? Con la matriz de co-ocurrencia. Para cada canal de
> color se cuenta cuántas veces un píxel de valor *i* tiene a su derecha un píxel de valor *j*. Es un
> histograma de 256 por 256 de pares de vecinos.
>
> Lo clave es que tira a la basura *dónde* está cada par. Por eso no tiene en cuenta si la foto es una
> cara o un paisaje, sino cómo se formaron los píxeles. Si el upsampling hace que los vecinos se
> parezcan de una forma particular, eso cambia cómo se reparte la masa cerca de la diagonal.
>
> El paper calcula la matriz para R, G y B, las apila y se las da a una CNN chica con 3 capas convolucionales y 2 capas densas. Reporta 99,4% en caras de StarGAN. Pero en su propia tabla hay un aviso: si
> entrenan con imágenes originales y prueban con JPEG de calidad 95, baja a 74,5% la accuracy.

---

## 4. Réplica en StarGAN y el atajo del formato (2:00)

**En pantalla:** la grilla de StarGAN (`figs/stargan_grilla.png`) y tres números grandes:
96,8% accuracy · FPR 24,6% → 51,1% · AUC 0,972 → 0,866.

Poner imagen real vs imagenes generadas a partir de la real

**Qué decir:**

> Implementamos todo desde cero, sin el código de los autores, y armamos el dataset como el paper:
> 2.000 caras reales de CelebA y 18.000 generadas con StarGAN, nueve cambios por cara.
>
> Llegamos a 96,8% de accuracy, a 2,5 puntos del paper: la implementación anda. Pero ojo: hay 9
> generadas por cada real, así que decir siempre "generada" ya da 90%, por lo que la accuracy no es una buena métrica en este caso. Por eso preferimos medir el AUC que es la probabilidad de que una generada reciba más puntaje que una real, donde el 0.5 es azar, y este modelo tiene un AUC de 0.97, lo cual es muy bueno.
> Pero hay un detalle que vimos en donde el modelo podría estar haciendo trampa: en este dataset las reales están en JPEG y las generadas en PNG. Entonces la pregunta es ¿El modelo detecta las imágenes de IA o detecta el formato?  Para ver esto, guardamos las generadas también en JPEG y volvimos a entrenar la red. La AUC baja de 0,97 a 0,87. Osea buena parte de lo que separaba las clases era el formato, y creemos que parte del 99% de accuracy del paper viene de ese atajo.

---

## 5. La huella en el espectro (1:00)

**En pantalla:** `figs/frecuencias_espectro.png` y `figs/frecuencias_ejemplos.png`.

**Qué decir:**

>Para entender mejor la huella hicimos lo siguiente: como StarGAN duplica el tamaño dos veces porque tiene dos capas de upsampling, la teoría dice que debería haber un patrón
> cada 2 píxeles y cada 4 píxeles, lo que genera máximos en frecuencias altas que podríamos utilizar para diferenciar las imágenes generadas y las reales y ver qué tan fuerte es la huella. 
> 
> Esta es la diferencia entre el espectro medio de las generadas y el de las reales, con las dos clases en
> JPEG. Los picos caen justo en los círculos que predice la teoría.
>
> Una SVM que recibe solo 9 frecuencias por imagen llega a la misma AUC que la CNN: 0,87, osea que el patrón es bastante fuerte y se puede diferenciar las imágenes bastante bien con él si utilizamos Fourier y un modelo simple. 
> 
> Y si amplificamos esas frecuencias, a la derecha, aparece el tablero: en las generadas es en promedio casi el doble de intenso que en su foto real. La huella existe y es la que explica la teoría.

---

## 6. Un dataset sin atajo y qué mira el detector (2:00)

**En pantalla:** AUC 0,938 en grande; `figs/saliencia_diferencia.png` y `figs/saliencia_caras.png`.

**Qué decir:**

> Entonces, volviendo a los modelos, para poder mejorarlos, quisimos sacarnos los 2 atajos que tenía el modelo original, por lo que usamos el dataset de *140k Real and Fake Faces*: 70.000 caras reales y 70.000 de StyleGAN, mitad y mitad, todas en JPEG 95. Acá la única forma de separarlas es la huella del generador.
>
> Con 100.000 imágenes de entrenamiento y regularización llegamos a **86,7% de accuracy y AUC 0,94**.
> Lejos del 99%, pero sin trampa. Una SVM simple se queda en 0,77: osea que sin ningún atajo, y usando sólo la matriz de co-ocurrencia la CNN sí aporta, e incluso le gana a la SVM que utilizaba el espectro de Fourier
>
> Para poder entender mejor qué está haciendo la red, calculamos mapas de saliencia sobre la matriz.
> Un mapa de saliencia es el gradiente de la salida de la red respecto de cada valor de la entrada:
> dice cuánto cambia la decisión si ese valor sube un poco. Acá la entrada es la matriz, así que
> calculamos el gradiente para cada celda y vemos si empuja hacia generada o hacia real, promediado sobre mil imágenes de cada clase.
> 
> Vemos que en los mapas de saliencia, tenemos diagonales paralelas en la matriz de co-ocurrencia, osea que la red no utiliza el tono de la imagen y decide únicamente por la diferencia entre un píxel y su vecino: vecinos que difieren en **un nivel** empujan hacia
> "generada", y los que no difieren entre sí o los que difieren entre 3 y 5 niveles, empujan hacia "real". Es lo que esperábamos del upsampling: los píxeles generados quedan con diferencias muy pequeñas.
>
> Como la matriz es una suma de pares de píxeles vecinos, a cada par le asignamos la saliencia de
> su celda (i, j) y la pintamos en la posición de ese píxel en la foto, así que cada punto de la
> imagen muestra cuánto empujó su par hacia "generada" o hacia "real".
>
> Si pintamos ese aporte sobre la foto, no hay una zona delatora: está repartido en toda la imagen, en bordes y texturas como el pelo, los ojos o la barba, y no en la piel ni en fondos lisos.

---

## 7. ¿Sirve con los generadores de hoy? (1:15)

**En pantalla:** barras de AUC: StyleGAN 0,94 contra FLUX.1, SDXL y DALL-E 3 entre 0,17 y 0,44,
con una línea en 0,5 (azar).

**Qué decir:**

> Ahora que tenemos un modelo que no hace trampa y entendemos mejor lo que hace, pasamos a las preguntas originales del problema. La primera era si los generadores actuales que no son GAN, sino modelos de difusión que igualmente hacen upsampling, rompen a nuestro modelo. Tomamos el detector de StyleGAN entrenado sobre el dataset de 140k faces, sin reentrenar, y le pasamos caras de 3 generadores distintos basados en difusión.
>
> El resultado es que no reconoce ninguno. La AUC queda entre **0,17 y 0,44**, por debajo del azar: osea que el modelo ve estas caras *más reales que las fotos reales*. El modelo aprendió la huella de StyleGAN, no una huella general de "imagen generada".
>
> Osea que este detector, así entrenado, no sirve para los generadores de hoy.

---

## 8. ¿Aguanta WhatsApp? (1:15)

**En pantalla:** `figs/whatsapp.png` (solo el panel de AUC si se puede).

**Qué decir:**

> La segunda pregunta era si aguanta el formato de tipo WhatsApp: recomprimimos y achicamos las fotos de prueba como lo haría WhatsApp, sin reentrenar.
>
> Con JPEG 95 aguanta: AUC 0,94. Con **JPEG 75 o achicando a la mitad, baja a 0,80**. Con JPEG 50, o achicada y recomprimida, se acerca al azar: 0,62 y 0,65.
>
> Lo interesante es *cómo* falla. No da más falsas alarmas: pasa a ver todo como real, porque la
> compresión borra la huella que busca. Con una AUC de 0,80 todavía ordena bien, las generadas
> reciben más puntaje que las reales, pero las dos quedan por debajo del umbral original de 0.5. Entonces, con el umbral fijo, una foto generada que llega por WhatsApp probablemente pase como real, a no ser que re-ajustemos este umbral.

---

## 9. ¿Cuántas fotos reales marca como falsas? (1:15)

**En pantalla:** la tabla de abajo (140k Faces, held-out) o `figs/umbral.png`.

| Umbral elegido para | FPR (reales marcadas) | Recall (generadas detectadas) | Precisión |
|---|---|---|---|
| 0,5 (fijo) | 15,0% | 88,4% | 85,5% |
| FPR 5% en validación | 4,9% | 67,6% | 93,2% |
| FPR 1% en validación | 1,1% | 33,8% | 96,9% |

**Qué decir:**

> La tercera pregunta era cuántas imágenes reales marca como generadas, es decir, el False Positive Rate. Con el umbral en 0,5 el detector marca como falsa el 15% de las fotos reales.
>
> Pero el umbral se puede elegir al revés: el diario dice cuántas falsas alarmas tolera, y elegimos
> el umbral en base a eso. Si bajamos las falsas alarmas a 5%, baja el recall bastante y pasamos de detectar el 88% de las generadas a solo el 67%. Si somos mucho más estrictos y bajamos el False Positive Rate a 1%, detectamos solo una de cada tres imágenes generadas. Esto termina siendo un trade-off clásico entre recall y precision: a medida que baja el recall aumentamos la precision. El punto óptimo dependerá de cuántas imágenes reales es viable marcar como IA.

---

## 10. Conclusión (0:45)

**En pantalla:** las tres preguntas con su respuesta corta y la recomendación.

- **¿Funciona?** Contra el generador con el que se entrenó, sí (AUC 0,94), pero lejos del 99% del
  paper, que en parte venía del formato.
- **¿Generadores de hoy?** No.
- **¿WhatsApp?** La señal se debilita; con el umbral fijo, casi todo pasa como real.
- **¿Falsas alarmas?** Se pueden bajar, a costa de detectar menos.

**Qué decir:**

> En conclusión, la huella del upsampling de las redes GAN existe y el método la encuentra consistentemente: contra StyleGAN funciona y sabemos qué
> mira. Pero no transfiere a los generadores actuales y se debilita al cambiar el formato de las imágenes.
>
> En la práctica una foto marcada como IA merece que un editor la revise dado que el modelo está lejos de tener una performance perfecta, por lo que seguramente se usaría más que nada como una alerta. Para que sirva de verdad habría que reentrenarlo con fotos
> degradadas como las de WhatsApp, con diferentes formatos de compresión y con imágenes de generadores actuales, y calibrar el umbral con fotos que lleguen por el mismo camino teniendo en cuenta el trade-off entre recall y precision
