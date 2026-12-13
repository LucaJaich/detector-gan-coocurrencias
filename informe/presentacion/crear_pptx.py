"""Arma presentacion.pptx a partir del guión (informe/guion_presentacion.md).

Usa las figuras del informe (informe/figs/) y las de esta carpeta (figs/, generadas con
figuras.py). Los diagramas son formas nativas de PowerPoint y las notas del orador salen de los
bloques "Qué decir" del guión, así que si se edita el guión basta con volver a correr esto.

Uso (necesita python-pptx):
    python informe/presentacion/crear_pptx.py
"""
from __future__ import annotations

import re
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

AQUI = Path(__file__).resolve().parent
INFORME = AQUI.parent
FIGS_INF = INFORME / "figs"
FIGS = AQUI / "figs"
GUION = INFORME / "guion_presentacion.md"
SALIDA = AQUI / "presentacion.pptx"

# Paleta: azul = real y naranja = generada, como en las figuras del informe (matplotlib).
INK = "1B2233"
MUTED = "5B6475"
TINT = "F1F4F8"
BORDE = "D5DBE5"
AZUL = "1F77B4"
AZUL_CLARO = "DCEAF6"
NARANJA = "E8740C"
NARANJA_CLARO = "FFE6D1"
ROJO_CLARO = "FECACA"
ROJO_MEDIO = "F59E9E"
ROJO_OSCURO = "991B1B"
AZUL_UNO = "DBEAFE"
AZUL_UNO_BORDE = "1E40AF"
CLARO_EN_OSCURO = "B8C2D6"
ACENTO_OSCURO = "F2A65A"

TITULOS = "Cambria"
CUERPO = "Calibri"
ESCALA_TABLA = 1.6  # las tablas LaTeX (10 pt, 400 dpi) quedan a ~16 pt


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


# ---------------------------------------------------------------------------- helpers de dibujo

def texto(slide, x, y, w, h, parrafos, size=16, color=INK, bold=False, font=CUERPO, align=PP_ALIGN.LEFT,
          anchor=MSO_ANCHOR.TOP, italic=False, espacio=0, margen=0.0):
    """parrafos: str, o lista de str / lista de runs [(texto, {opciones})]."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for lado in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, lado, Inches(margen))
    _llenar(tf, parrafos, size, color, bold, font, align, italic, espacio)
    return tb


def _llenar(tf, parrafos, size, color, bold, font, align, italic=False, espacio=0):
    if isinstance(parrafos, str):
        parrafos = [parrafos]
    for k, par in enumerate(parrafos):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        if espacio and k < len(parrafos) - 1:
            p.space_after = Pt(espacio)
        runs = [(par, {})] if isinstance(par, str) else par
        for t, op in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(op.get("size", size))
            f.bold = op.get("bold", bold)
            f.italic = op.get("italic", italic)
            f.name = op.get("font", font)
            f.color.rgb = rgb(op.get("color", color))


def caja(slide, x, y, w, h, fill=TINT, line=None, forma=MSO_SHAPE.ROUNDED_RECTANGLE, radio=0.08,
         txt=None, size=16, color=INK, bold=False, font=CUERPO, align=PP_ALIGN.CENTER, ancho_linea=1.25,
         margen=0.08, dash=None):
    s = slide.shapes.add_shape(forma, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    if forma == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radio
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(ancho_linea)
        if dash:
            s.line.dash_style = dash
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for lado in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, lado, Inches(margen))
    if txt is not None:
        _llenar(tf, txt, size, color, bold, font, align)
    return s


def flecha(slide, x1, y1, x2, y2, color=MUTED, ancho=1.75, punta=True, dash=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(ancho)
    if dash:
        c.line.dash_style = dash
    if punta:
        ln = c.line._get_or_add_ln()
        cola = etree.SubElement(ln, qn("a:tailEnd"))
        cola.set("type", "triangle")
        cola.set("w", "med")
        cola.set("len", "med")
    return c


def imagen(slide, ruta, x, y, w=None, h=None):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(ruta), Inches(x), Inches(y), **kw)


def tabla(slide, nombre, x, y):
    """Tabla LaTeX renderizada a 400 dpi, a la misma escala en todas las diapositivas."""
    ruta = FIGS / f"{nombre}.png"
    ancho_px, alto_px = Image.open(ruta).size
    w, h = ancho_px / 400 * ESCALA_TABLA, alto_px / 400 * ESCALA_TABLA
    imagen(slide, ruta, x, y, w=w)
    return w, h


def ecuacion(slide, nombre, cx, cy, escala=ESCALA_TABLA):
    """Fórmula LaTeX (PNG transparente a 400 dpi) centrada en (cx, cy), a la escala de las tablas."""
    ruta = FIGS / f"{nombre}.png"
    ancho_px, alto_px = Image.open(ruta).size
    w, h = ancho_px / 400 * escala, alto_px / 400 * escala
    return imagen(slide, ruta, cx - w / 2, cy - h / 2, w=w)


def titulo(slide, t, oscuro=False):
    texto(slide, 0.6, 0.35, 12.1, 0.85, t, size=32, bold=True, font=TITULOS,
          color="FFFFFF" if oscuro else INK, anchor=MSO_ANCHOR.MIDDLE)


def fondo(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = rgb(color)


def stat(slide, x, y, w, numero, etiqueta, color=NARANJA, size_num=48, fill=TINT, h=1.9):
    caja(slide, x, y, w, h, fill=fill)
    texto(slide, x + 0.3, y + 0.15, w - 0.6, 0.95, numero, size=size_num, bold=True, font=TITULOS, color=color,
          anchor=MSO_ANCHOR.MIDDLE)
    texto(slide, x + 0.3, y + 1.1, w - 0.6, h - 1.2, etiqueta, size=15, color=MUTED)


def tablero(slide, x, y, celda, filas, cols, colores, con_numeros=False, color_txt=INK, size=14):
    """Grilla de aportes del upsampling 2D: 1, 2 y 4 según paridad de fila y columna."""
    for i in range(filas):
        for j in range(cols):
            v = (1 + (i % 2)) * (1 + (j % 2))
            caja(slide, x + j * celda, y + i * celda, celda, celda, fill=colores[v], line="FFFFFF",
                 forma=MSO_SHAPE.RECTANGLE, ancho_linea=1.0, margen=0,
                 txt=str(v) if con_numeros else None, size=size, color=color_txt, bold=True)


# ---------------------------------------------------------------------------- notas desde el guión

def leer_guion() -> dict[str, list[str]]:
    """{'1': [párrafos], '2a': [...], '2b': [...], '3': [...], ...} con el texto de los bloques citados."""
    bloques: dict[str, list[str]] = {}
    clave = None
    parrafo: list[str] = []

    def cerrar():
        if clave and parrafo:
            bloques.setdefault(clave, []).append(" ".join(parrafo))
        parrafo.clear()

    for linea in GUION.read_text().splitlines():
        m2 = re.match(r"^## (\d+)\.", linea)
        m3 = re.match(r"^### (\d+[a-z])\.", linea)
        if m2 or m3:
            cerrar()
            clave = (m3 or m2).group(1)
            continue
        if linea.startswith(">"):
            contenido = linea.lstrip(">").strip()
            if contenido:
                parrafo.append(contenido)
            else:
                cerrar()
        else:
            cerrar()
    cerrar()
    # Sin markdown en las notas.
    return {k: [re.sub(r"\*+", "", p) for p in v] for k, v in bloques.items()}


def notas(slide, parrafos):
    slide.notes_slide.notes_text_frame.text = "\n\n".join(parrafos)


# ---------------------------------------------------------------------------- diapositivas

def s_titulo(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    fondo(s, INK)
    texto(s, 0.8, 1.55, 8.0, 0.5, "Trabajo Práctico Final · Reconocimiento de Elementos Visuales 2026",
          size=16, color=CLARO_EN_OSCURO)
    texto(s, 0.8, 2.15, 8.0, 1.2, "¿Real o generada?", size=54, bold=True, font=TITULOS, color="FFFFFF")
    texto(s, 0.8, 3.35, 7.8, 1.2, "Detección de imágenes de GAN con matrices de co-ocurrencia",
          size=26, font=TITULOS, color=ACENTO_OSCURO)
    texto(s, 0.8, 5.55, 8.0, 0.9, ["Luca Jaichenco · Juan Cruz Mendoza", "Juan Ignacio Catania · Ivo Lamonica"],
          size=16, color=CLARO_EN_OSCURO, espacio=4)
    tablero(s, 9.35, 1.75, 0.55, 7, 6, {1: "2B3550", 2: "3E4A6B", 4: NARANJA})
    return s


def s_caso(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "El caso: un diario y sus fotos virales")
    caja(s, 0.6, 1.55, 5.4, 2.4, fill=TINT)
    texto(s, 0.9, 1.65, 4.8, 1.2, ">99%", size=66, bold=True, font=TITULOS, color=NARANJA, anchor=MSO_ANCHOR.MIDDLE)
    texto(s, 0.9, 2.85, 4.8, 1.0, "de accuracy reporta el paper (Nataraj et al., 2019) detectando imágenes de GAN",
          size=16, color=MUTED)
    texto(s, 0.6, 4.3, 5.4, 2.4,
          ["Al diario le llegan por WhatsApp muchísimas fotos virales por día.",
           "Cada vez más son generadas por IA, y no pueden distinguirlas de las reales."],
          size=17, color=INK, espacio=10)
    preguntas = ["¿Sirve con los generadores de hoy?",
                 "¿Aguanta las fotos que llegan comprimidas y achicadas por WhatsApp?",
                 "¿Cuántas fotos reales marca como falsas?"]
    for k, q in enumerate(preguntas):
        y = 1.55 + k * 1.65
        caja(s, 6.6, y, 6.1, 1.35, fill="FFFFFF", line=BORDE)
        caja(s, 6.85, y + 0.32, 0.7, 0.7, fill=INK, forma=MSO_SHAPE.OVAL, txt=str(k + 1), size=20, bold=True,
             color="FFFFFF", font=TITULOS, margen=0)
        texto(s, 7.8, y + 0.1, 4.7, 1.15, q, size=18, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    notas(s, g.get("1", []))


def s_gan(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "Cómo arma la imagen una GAN")
    # Generador
    caja(s, 0.6, 1.5, 8.5, 3.2, fill=TINT, radio=0.05)
    texto(s, 0.85, 1.6, 3.0, 0.4, "Generador", size=16, bold=True, color=MUTED)
    cy = 3.2
    caja(s, 0.9, cy - 0.5, 1.55, 1.0, fill="FFFFFF", line=BORDE, txt="Ruido / imagen de entrada", size=14)
    cuadrados = [(3.05, 0.7, "mapa chico"), (4.65, 1.1, "upsampling ×2"), (6.65, 1.6, "upsampling ×2")]
    prev_x = 2.45
    for k, (x, lado, etiqueta) in enumerate(cuadrados):
        flecha(s, prev_x + 0.05, cy, x - 0.08, cy)
        if k > 0:
            texto(s, prev_x, cy - 0.5, x - prev_x, 0.35, "×2", size=14, bold=True, color=NARANJA, align=PP_ALIGN.CENTER)
        n = 2 ** (k + 1)
        celda = lado / n
        for i in range(n):
            for j in range(n):
                caja(s, x + j * celda, cy - lado / 2 + i * celda, celda, celda, fill=AZUL_CLARO if (i + j) % 2 else "C7DDF0",
                     line="FFFFFF", forma=MSO_SHAPE.RECTANGLE, ancho_linea=0.5, margen=0)
        texto(s, x - 0.35, cy + 0.88, lado + 0.7, 0.4, etiqueta, size=13, color=MUTED, align=PP_ALIGN.CENTER)
        prev_x = x + lado
    flecha(s, prev_x + 0.05, cy, 9.45, cy)
    caja(s, 9.5, cy - 0.8, 1.6, 1.6, fill=NARANJA_CLARO, line=NARANJA, forma=MSO_SHAPE.RECTANGLE,
         txt="Imagen generada", size=15, bold=True)
    # Discriminador
    caja(s, 8.75, 4.8, 3.1, 1.7, fill="FFFFFF", line=INK, forma=MSO_SHAPE.DIAMOND,
         txt=["Discriminador:", "¿real o generada?"], size=13, bold=True, margen=0.02)
    flecha(s, 10.3, cy + 0.8, 10.3, 4.8)
    caja(s, 11.45, 2.6, 1.25, 1.2, fill=AZUL_CLARO, line=AZUL, forma=MSO_SHAPE.RECTANGLE, txt="Fotos reales",
         size=14, bold=True, margen=0.05)
    flecha(s, 12.07, 3.8, 11.5, 5.4)
    flecha(s, 8.75, 5.65, 4.9, 5.65, punta=False, dash=MSO_LINE.DASH, color=MUTED)
    flecha(s, 4.9, 5.65, 4.9, 4.72, dash=MSO_LINE.DASH, color=MUTED)
    texto(s, 5.0, 5.72, 4.0, 0.4, "corrige al generador", size=13, italic=True, color=MUTED, align=PP_ALIGN.CENTER)
    texto(s, 0.6, 6.45, 8.3, 0.8,
          [[("No dibuja la imagen de una vez: ", {"bold": True}),
            ("agranda un mapa chico duplicando el tamaño en cada capa de upsampling. Ahí nace la huella.", {})]],
          size=16)
    notas(s, g.get("2a", []))


def s_upsampling(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "El artefacto del upsampling: un tablero de ajedrez")
    texto(s, 0.6, 1.3, 6.6, 0.4, "Convolución transpuesta, paso 2, filtro de 3 pesos (w₀, w₁, w₂)",
          size=14, color=MUTED, italic=True)
    texto(s, 0.75, 1.75, 1.4, 0.35, "Entrada", size=14, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    texto(s, 4.3, 1.75, 2.6, 0.35, "Salida, el doble de grande", size=14, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    ys = [2.45 + 0.78 * k for k in range(5)]
    for k, yc in enumerate(ys):
        dos = k % 2 == 1
        caja(s, 4.3, yc - 0.28, 2.6, 0.56, fill=ROJO_CLARO if dos else AZUL_UNO,
             line=ROJO_OSCURO if dos else AZUL_UNO_BORDE, forma=MSO_SHAPE.RECTANGLE)
        ecuacion(s, f"eq_y{k + 1}", 4.3 + 1.3, yc)
    entradas = {"a": (ys[0] + ys[1]) / 2, "b": ys[2], "c": (ys[3] + ys[4]) / 2}
    for nombre, yc in entradas.items():
        caja(s, 1.1, yc - 0.35, 0.7, 0.7, fill="FFFFFF", line=INK, forma=MSO_SHAPE.OVAL)
        ecuacion(s, f"eq_{nombre}", 1.45, yc, escala=2.0)
    conexiones = [("a", 0, "w1"), ("a", 1, "w2"), ("b", 1, "w0"), ("b", 2, "w1"), ("b", 3, "w2"),
                  ("c", 3, "w0"), ("c", 4, "w1")]
    for e, k, w in conexiones:
        y0, y1 = entradas[e], ys[k]
        flecha(s, 1.8, y0, 4.27, y1, ancho=1.25)
        t = 0.72
        lx, ly = 1.8 + t * (4.27 - 1.8), y0 + t * (y1 - y0)
        caja(s, lx - 0.17, ly - 0.12, 0.34, 0.24, fill="FFFFFF", forma=MSO_SHAPE.RECTANGLE)
        ecuacion(s, f"eq_{w}", lx, ly, escala=1.25)
    # leyenda
    caja(s, 0.75, 6.35, 0.3, 0.3, fill=AZUL_UNO, line=AZUL_UNO_BORDE, forma=MSO_SHAPE.RECTANGLE)
    texto(s, 1.15, 6.3, 2.3, 0.4, "sale de 1 valor", size=14, anchor=MSO_ANCHOR.MIDDLE)
    caja(s, 3.35, 6.35, 0.3, 0.3, fill=ROJO_CLARO, line=ROJO_OSCURO, forma=MSO_SHAPE.RECTANGLE)
    texto(s, 3.75, 6.3, 2.8, 0.4, "suma de 2 valores", size=14, anchor=MSO_ANCHOR.MIDDLE)
    # 2D
    caja(s, 7.6, 1.5, 5.1, 5.4, fill=TINT, radio=0.05)
    texto(s, 7.9, 1.65, 4.5, 0.4, "En 2D: aportes por píxel", size=16, bold=True)
    tablero(s, 8.45, 2.2, 0.56, 4, 6, {1: AZUL_UNO, 2: ROJO_CLARO, 4: ROJO_MEDIO}, con_numeros=True, size=15)
    texto(s, 7.9, 4.6, 4.6, 2.2,
          ["Un patrón que se repite cada 2 píxeles.",
           "Con dos capas ×2 (StarGAN): un patrón cada 2 y otro cada 4.",
           "El entrenamiento lo disimula, pero queda una correlación entre vecinos invisible a simple vista."],
          size=14, espacio=6)
    notas(s, g.get("2b", []))


def s_coocurrencia(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "La matriz de co-ocurrencia")
    texto(s, 0.6, 1.4, 6.0, 0.4, "Una fila de píxeles de un canal", size=15, color=MUTED)
    valores = [10, 10, 11, 13]
    grises = ["5A5A5A", "5A5A5A", "6A6A6A", "8A8A8A"]
    x0, lado = 1.0, 1.0
    for k, (v, gr) in enumerate(zip(valores, grises)):
        caja(s, x0 + k * lado, 1.95, lado, lado, fill=gr, line="FFFFFF", forma=MSO_SHAPE.RECTANGLE,
             txt=str(v), size=20, bold=True, color="FFFFFF", ancho_linea=2)
    pares = ["(10, 10)", "(10, 11)", "(11, 13)"]
    for k, p in enumerate(pares):
        cx = x0 + (k + 1) * lado
        flecha(s, cx, 3.0, cx, 3.45, ancho=1.25)
        caja(s, cx - 0.47, 3.5, 0.94, 0.5, fill=NARANJA_CLARO, line=NARANJA, txt=p, size=13, bold=True, margen=0.01)
    texto(s, 0.6, 4.1, 6.0, 0.4, "pares (píxel i, vecino de la derecha j)", size=14, italic=True, color=MUTED)
    flecha(s, 5.25, 2.45, 6.6, 2.45, ancho=2)
    # mini matriz
    idx = [10, 11, 12, 13]
    unos = {(10, 10), (10, 11), (11, 13)}
    mx, my, c = 7.9, 2.0, 0.62
    texto(s, mx, my - 0.75, 4 * c, 0.35, "j", size=15, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    texto(s, mx - 0.95, my + 1.5 * c, 0.35, 0.4, "i", size=15, bold=True, color=MUTED)
    for k, v in enumerate(idx):
        texto(s, mx + k * c, my - 0.4, c, 0.35, str(v), size=13, color=MUTED, align=PP_ALIGN.CENTER)
        texto(s, mx - 0.6, my + k * c, 0.5, c, str(v), size=13, color=MUTED, align=PP_ALIGN.RIGHT,
              anchor=MSO_ANCHOR.MIDDLE)
        for j, w in enumerate(idx):
            uno = (v, w) in unos
            caja(s, mx + j * c, my + k * c, c, c, fill=NARANJA if uno else "FFFFFF", line=BORDE,
                 forma=MSO_SHAPE.RECTANGLE, txt="1" if uno else "0", size=14, bold=uno,
                 color="FFFFFF" if uno else "A0A7B4", margen=0, ancho_linea=1)
    texto(s, 10.6, 2.0, 2.2, 2.5, "… una porción de la matriz de 256 × 256", size=14, italic=True, color=MUTED)
    caja(s, 0.6, 4.75, 12.1, 2.15, fill=TINT, radio=0.05)
    texto(s, 0.95, 4.95, 11.4, 1.8,
          [[("Cuenta pares de vecinos: ", {"bold": True}),
            ("cuántas veces un píxel de valor i tiene a su derecha uno de valor j. Una matriz por canal.", {})],
           [("Descarta dónde está cada par: ", {"bold": True}),
            ("le importa poco si la foto es una cara o un paisaje, y mucho cómo se formaron los píxeles.", {})],
           [("Si el upsampling hace que los vecinos se parezcan de una forma particular, ", {}),
            ("cambia cómo se reparte la masa cerca de la diagonal.", {"bold": True})]],
          size=16, espacio=8)
    notas(s, g.get("3", [])[:2])


def s_paper(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "Lo que hace el paper")
    w, gap, x0 = 1.65, 0.42, 0.6
    xs = [x0 + k * (w + gap) for k in range(6)]
    yc = 2.85
    caja(s, xs[0], yc - 0.65, w, 1.3, fill="FFFFFF", line=BORDE, txt="Imagen RGB", size=15, bold=True)
    canales = [("R", "FDE2E2", "B91C1C"), ("G", "DCFCE7", "15803D"), ("B", AZUL_UNO, AZUL_UNO_BORDE)]
    ys = [yc - 0.8, yc, yc + 0.8]
    for (n, f, l), y in zip(canales, ys):
        caja(s, xs[1], y - 0.27, w, 0.54, fill=f, line=l, forma=MSO_SHAPE.RECTANGLE, txt=f"Canal {n}", size=14)
        caja(s, xs[2], y - 0.27, w, 0.54, fill=f, line=l, forma=MSO_SHAPE.RECTANGLE, txt="256 × 256", size=14)
        flecha(s, xs[0] + w, yc, xs[1] - 0.03, y, ancho=1.25)
        flecha(s, xs[1] + w, y, xs[2] - 0.03, y, ancho=1.25)
        flecha(s, xs[2] + w, y, xs[3] - 0.03, yc, ancho=1.25)
    texto(s, xs[2], yc - 1.55, w, 0.4, "co-ocurrencia", size=13, italic=True, color=MUTED, align=PP_ALIGN.CENTER)
    caja(s, xs[3], yc - 0.65, w, 1.3, fill="FFFFFF", line=BORDE, txt="Tensor 3 × 256 × 256", size=15, bold=True)
    caja(s, xs[4], yc - 0.65, w, 1.3, fill=INK, txt=[[("CNN chica", {"bold": True})], "3 conv + 2 densas"],
         size=14, color="FFFFFF")
    caja(s, xs[5], yc - 0.65, w, 1.3, fill=NARANJA_CLARO, line=NARANJA, txt="¿Real o generada?", size=15, bold=True)
    flecha(s, xs[3] + w, yc, xs[4] - 0.03, yc)
    flecha(s, xs[4] + w, yc, xs[5] - 0.03, yc)
    stat(s, 0.6, 4.55, 5.85, "99,4%", "accuracy del paper en caras de StarGAN", color=AZUL)
    stat(s, 6.85, 4.55, 5.85, "74,5%",
         "su propia tabla: entrenado con imágenes originales y probado con JPEG de calidad 95", color=NARANJA)
    notas(s, g.get("3", [])[2:])


def s_replica(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "Réplica en StarGAN: ¿detecta la IA o el formato?")
    imagen(s, FIGS_INF / "stargan_grilla.png", 0.6, 1.35, w=8.3)
    texto(s, 9.2, 1.45, 3.5, 2.3,
          ["Cada fila: una cara real de CelebA (izquierda) y 9 versiones generadas con StarGAN.",
           "2.000 reales y 18.000 generadas."],
          size=15, color=MUTED, espacio=8)
    w, h = tabla(s, "tabla_replica", 0.6, 4.25)
    caja(s, 7.15, 4.05, 5.55, 2.45, fill=TINT, radio=0.05)
    texto(s, 7.45, 4.2, 5.0, 2.2,
          [[("9 generadas por cada real: ", {"bold": True}), ("decir siempre «generada» ya da 90% de accuracy.", {})],
           [("AUC: ", {"bold": True}),
            ("probabilidad de que una generada reciba más puntaje que una real (0,5 = azar).", {})],
           [("Reales en JPEG y generadas en PNG: ", {"bold": True}),
            ("con las dos en JPEG la AUC baja de 0,97 a 0,87.", {"bold": True, "color": NARANJA})]],
          size=15, espacio=8)
    texto(s, 0.6, 4.35 + h, 6.3, 0.8, "Accuracy en held-out. El paper no dice en qué formato guardó cada clase.",
          size=12, color=MUTED, italic=True)
    notas(s, g.get("4", []))


def s_espectro(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "La huella en el espectro")
    imagen(s, FIGS_INF / "frecuencias_espectro.png", 0.6, 1.4, h=3.3)
    imagen(s, FIGS_INF / "frecuencias_ejemplos.png", 4.3, 1.4, w=8.3)
    texto(s, 0.6, 4.8, 3.4, 0.9, "Espectro medio: generadas − reales. Círculos: frecuencias que predice el upsampling.",
          size=12, color=MUTED, italic=True)
    texto(s, 4.3, 4.66, 8.3, 0.4, "Caras generadas y un zoom con esas frecuencias multiplicadas por 15.",
          size=12, color=MUTED, italic=True)
    stat(s, 4.2, 5.15, 4.1, "0,87", "AUC de una SVM con solo 9 frecuencias: igual que la CNN",
         color=NARANJA, h=1.85, size_num=40)
    stat(s, 8.6, 5.15, 4.1, "≈ 2×", "más intenso el tablero en las generadas que en su foto real",
         color=NARANJA, h=1.85, size_num=40)
    notas(s, g.get("5", []))


def s_140k(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "Sin atajos: 140k Real and Fake Faces")
    filas = [("70.000 + 70.000", "caras reales (FFHQ) y generadas con StyleGAN, mitad y mitad"),
             ("JPEG 95", "las dos clases en el mismo formato"),
             ("Solo la huella", "es lo único que queda para separarlas")]
    for k, (a, b) in enumerate(filas):
        y = 1.55 + k * 1.0
        caja(s, 0.6, y, 0.6, 0.6, fill=AZUL if k < 2 else NARANJA, forma=MSO_SHAPE.OVAL, txt=str(k + 1), size=16,
             bold=True, color="FFFFFF", margen=0)
        texto(s, 1.45, y - 0.12, 5.4, 0.9, [[(a, {"bold": True, "size": 18})], b], size=15, color=INK)
    stat(s, 7.4, 1.5, 5.3, "AUC 0,94", "y 86,7% de accuracy en held-out, con 100.000 imágenes de entrenamiento y regularización",
         color=AZUL, h=2.4, size_num=48)
    w, h = tabla(s, "tabla_140k", 0.6, 4.75)
    caja(s, 7.4, 4.55, 5.3, 1.45, fill=TINT, radio=0.05)
    texto(s, 7.7, 4.7, 4.8, 1.2,
          ["Lejos del 99% del paper, pero sin trampa.",
           [("Sin atajo de formato, la CNN aporta mucho ", {"bold": True}), ("sobre un clasificador simple.", {})]],
          size=16, espacio=8)
    notas(s, g.get("6", [])[:2])


def s_saliencia(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "¿Qué mira el detector? Mapas de saliencia")
    imagen(s, FIGS / "saliencia_sin_media.png", 2.15, 1.3, h=3.55)
    caja(s, 0.6, 5.0, 5.9, 1.55, fill=TINT, radio=0.05)
    texto(s, 0.9, 5.15, 5.3, 1.3,
          [[("Saliencia = gradiente ", {"bold": True}),
            ("de la salida de la red respecto de cada celda de la matriz.", {})],
           [("Rojo", {"bold": True, "color": "B91C1C"}), (" empuja hacia «generada», ", {}),
            ("azul", {"bold": True, "color": AZUL}), (" hacia «real».", {})]],
          size=16, espacio=6)
    caja(s, 6.8, 5.0, 5.9, 1.55, fill=TINT, radio=0.05)
    texto(s, 7.1, 5.15, 5.3, 1.3,
          [[("Bandas paralelas a la diagonal: ", {"bold": True}),
            ("decide por la diferencia j − i entre un píxel y su vecino, no por el tono.", {})]],
          size=16)
    notas(s, g.get("6", [])[2:4])


def s_caras(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "Diferencias chicas, repartidas en toda la foto")
    caja(s, 0.6, 1.4, 5.9, 1.2, fill=TINT, radio=0.08)
    texto(s, 0.9, 1.5, 5.3, 1.0,
          [[("1 nivel de diferencia", {"bold": True, "color": "B91C1C"}), (" entre vecinos → «generada»", {})],
           [("Idénticos o 3 a 5 niveles", {"bold": True, "color": AZUL}), (" → «real»", {})]],
          size=17, espacio=6, anchor=MSO_ANCHOR.MIDDLE)
    texto(s, 6.9, 1.4, 5.8, 1.2,
          ["Lo esperable del upsampling: vecinos con diferencias muy pequeñas.",
           "En la foto: bordes y texturas (pelo, ojos, barba), no la piel ni los fondos lisos."],
          size=16, espacio=6, anchor=MSO_ANCHOR.MIDDLE)
    imagen(s, FIGS_INF / "saliencia_caras.png", 0.6, 3.0, w=12.1)
    texto(s, 0.6, 6.55, 12.1, 0.4, "Arriba reales, abajo generadas: cada foto con el aporte de sus pares de vecinos.",
          size=12, color=MUTED, italic=True)
    notas(s, g.get("6", [])[4:])


def s_actuales(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "¿Sirve con los generadores de hoy?")
    w, h = tabla(s, "tabla_actuales", 0.6, 1.6)
    texto(s, 0.6, 1.7 + h, w, 0.8, "Detector de 140k Faces sin reentrenar. AUC contra las reales held-out.",
          size=12, color=MUTED, italic=True)
    x = 6.7
    texto(s, x, 1.45, 6.0, 1.2, "No.", size=60, bold=True, font=TITULOS, color=NARANJA)
    stat(s, x, 2.75, 6.0, "AUC 0,17 – 0,44", "por debajo del azar (0,5): ve estas caras más reales que las fotos reales",
         color=NARANJA, size_num=36, h=1.9)
    texto(s, x, 4.95, 6.0, 1.8,
          ["FLUX.1, SDXL y DALL-E 3 son modelos de difusión.",
           [("Aprendió la huella de StyleGAN, ", {"bold": True}), ("no una huella general de «imagen generada».", {})]],
          size=16, espacio=8)
    notas(s, g.get("7", []))


def s_whatsapp(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "¿Aguanta WhatsApp?")
    imagen(s, FIGS / "whatsapp_auc.png", 0.6, 1.4, w=8.4)
    chips = [("0,94", "JPEG 95"), ("0,80", "JPEG 75 o achicada al 50%"), ("0,62 / 0,65", "JPEG 50 / achicada y JPEG 75")]
    for k, (n, e) in enumerate(chips):
        y = 1.45 + k * 1.05
        caja(s, 9.35, y, 3.35, 0.9, fill=TINT, radio=0.1)
        texto(s, 9.5, y + 0.05, 1.35, 0.8, n, size=22 if k < 2 else 16, bold=True, font=TITULOS,
              color=AZUL if k == 0 else NARANJA, anchor=MSO_ANCHOR.MIDDLE)
        texto(s, 10.85, y + 0.05, 1.8, 0.8, e, size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    texto(s, 9.35, 4.6, 3.35, 0.4, "AUC del modelo de 140k Faces", size=12, italic=True, color=MUTED)
    caja(s, 0.6, 5.2, 12.1, 1.4, fill=TINT, radio=0.05)
    texto(s, 0.95, 5.35, 11.4, 1.1,
          [[("No da más falsas alarmas: pasa a ver todo como real. ", {"bold": True}),
            ("Las generadas siguen recibiendo más puntaje que las reales, pero todo queda por debajo del umbral de 0,5.", {})],
           [("Con el umbral fijo, una foto generada que llega por WhatsApp probablemente pase como real.", {"color": NARANJA, "bold": True})]],
          size=16, espacio=8)
    notas(s, g.get("8", []))


def s_umbral(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    titulo(s, "¿Cuántas fotos reales marca como falsas?")
    imagen(s, FIGS / "umbral_140k.png", 0.6, 1.4, w=5.7)
    w, h = tabla(s, "tabla_umbral", 6.75, 1.55)
    texto(s, 6.75, 1.65 + h, w, 0.5, "140k Faces, held-out. Umbral elegido con las reales de validación.",
          size=12, color=MUTED, italic=True)
    stat(s, 6.75, 3.45, 2.75, "15%", "de las reales marcadas con el umbral en 0,5", color=NARANJA, size_num=40, h=2.15)
    stat(s, 9.75, 3.45, 2.95, "1 de cada 3", "generadas detectadas si se exige un FPR de 1%", color=AZUL,
         size_num=30, h=2.15)
    caja(s, 0.6, 5.95, 12.1, 1.0, fill=INK, radio=0.08)
    texto(s, 0.95, 6.0, 11.4, 0.9,
          [[("Trade-off: ", {"bold": True, "color": ACENTO_OSCURO}),
            ("menos falsas alarmas → se detectan menos generadas, pero lo que se marca es más confiable.",
             {"color": "FFFFFF"})]],
          size=17, anchor=MSO_ANCHOR.MIDDLE)
    notas(s, g.get("9", []))


def s_conclusion(prs, g):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    fondo(s, INK)
    titulo(s, "Conclusión", oscuro=True)
    filas = [("¿Funciona?", "Contra el generador con el que se entrenó, sí (AUC 0,94). Lejos del 99% del paper, que en parte venía del formato."),
             ("¿Generadores de hoy?", "No: no transfiere de StyleGAN a los modelos de difusión."),
             ("¿WhatsApp?", "La señal se debilita; con el umbral fijo casi todo pasa como real."),
             ("¿Falsas alarmas?", "Se pueden bajar, a costa de detectar menos generadas.")]
    for k, (q, a) in enumerate(filas):
        y = 1.45 + k * 0.92
        caja(s, 0.6, y, 2.9, 0.72, fill="2B3550", radio=0.15, txt=q, size=16, bold=True, color=ACENTO_OSCURO)
        texto(s, 3.8, y, 8.9, 0.72, a, size=16, color="FFFFFF", anchor=MSO_ANCHOR.MIDDLE)
    caja(s, 0.6, 5.3, 12.1, 1.35, fill="2B3550", radio=0.06)
    texto(s, 0.95, 5.42, 11.4, 1.15,
          [[("Hoy: una alerta. ", {"bold": True, "color": ACENTO_OSCURO}),
            ("Una foto marcada la revisa un editor.", {"color": "FFFFFF"})],
           [("Para que sirva de verdad: ", {"bold": True, "color": ACENTO_OSCURO}),
            ("reentrenar con fotos degradadas como las de WhatsApp y con generadores actuales, y calibrar el umbral con fotos que lleguen por el mismo camino.",
             {"color": "FFFFFF"})]],
          size=16, espacio=8)
    notas(s, g.get("10", []))


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    g = leer_guion()
    s_titulo(prs)
    for f in (s_caso, s_gan, s_upsampling, s_coocurrencia, s_paper, s_replica, s_espectro, s_140k,
              s_saliencia, s_caras, s_actuales, s_whatsapp, s_umbral, s_conclusion):
        f(prs, g)
    prs.core_properties.title = "¿Real o generada? Detección de imágenes de GAN con matrices de co-ocurrencia"
    prs.save(SALIDA)
    print(f"Presentación en {SALIDA}")


if __name__ == "__main__":
    main()
