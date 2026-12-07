"""
Estilo de gráficas de la tesina (matplotlib), basado en estilo_graficas_referencia.py.

Reglas:
1. Colores
   - Cada experimento tiene su color fijo (COLORES) y siempre aparece en la leyenda.
     Tic-Tac-Toe: T0 rojo, T1 verde, T2 azul (Q-Learning); T3 naranja, T5 morado, T4 cian (DQN).
     Frozen Lake: A0 rojo, A1 verde, A2 azul (mapa fijo); B0 naranja, B1 morado, B2 cian (aleatorios).
     Los experimentos con LLM son los dos tonos de azul (azul y cian).
   - Resultados de una partida: victoria verde, empate amarillo, derrota rojo.
   - Barras, áreas y violines: relleno con alpha 0.35 y borde sólido del mismo color.
   - Texto principal #0b0b0b, secundario #52514e, grid #e1e0d9, fondo #fcfcfb.
2. Tipografía: DejaVu Sans. Título 15 negrita, subtítulo 11, ejes 11, ticks 10, datos 9, pie 8.5.
3. Estructura: la arma terminar() al final de cada gráfica (subtítulo, regla, leyenda horizontal y pie). El título no se
   dibuja (MOSTRAR_TITULO = False) porque va como caption en Overleaf.
4. Datos: etiqueta de valor al final de cada barra; porcentajes con un decimal.
"""

import textwrap

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


# ---------------------------------------------------------------------------
# Estilo
# ---------------------------------------------------------------------------
PALETA = ["#E24A4A", "#2CA02C", "#3B7DD8", "#E8821E", "#D4B106", "#9B59D0", "#17A2B8"]
ROJO, VERDE, AZUL, NARANJA, AMARILLO, MORADO, CIAN = PALETA
COLOR_OK = "#2CA02C"
COLOR_REVISAR = "#E24A4A"
COLOR_SIN_VALOR = "#9e9e9e"

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_CELDA = "#222222"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"
FILL_ALPHA = 0.35

MARGEN_X = 0.34     # margen lateral en pulgadas
ANCHO = 11          # ancho de las figuras en pulgadas (en Overleaf se escalan a \textwidth)
MOSTRAR_TITULO = False  # el título va como caption en Overleaf; se sigue pasando a cada gráfica para tenerlo a la mano

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


COLORES = {
    "T0": ROJO, "T1": VERDE, "T2": AZUL, "T3": NARANJA, "T5": MORADO, "T4": CIAN,
    "A0": ROJO, "A1": VERDE, "A2": AZUL, "B0": NARANJA, "B1": MORADO, "B2": CIAN,
}
NOMBRES = {
    "T0": "T0 · Q-Learning, estándar por jugada",
    "T1": "T1 · Q-Learning, estándar por partida",
    "T2": "T2 · Q-Learning, LLM por partida",
    "T3": "T3 · DQN, estándar por jugada",
    "T5": "T5 · DQN, estándar por partida",
    "T4": "T4 · DQN, LLM por partida",
    "A0": "A0 · Q-Learning, Gym, mapa fijo",
    "A1": "A1 · DQN, Gym, mapa fijo",
    "A2": "A2 · DQN, LLM, mapa fijo",
    "B0": "B0 · Q-Learning, Gym, aleatorios",
    "B1": "B1 · DQN, Gym, aleatorios",
    "B2": "B2 · DQN, LLM, aleatorios",
}
RESULTADOS = {"Victorias": VERDE, "Empates": AMARILLO, "Derrotas": ROJO}


# ---------------------------------------------------------------------------
# Base: encabezado, leyenda, pie y marco
# ---------------------------------------------------------------------------
def _envolver(texto, ancho_in, fs, negrita=False):
    """Parte el texto en líneas que caben en ancho_in pulgadas a ese tamaño de letra."""
    chars = max(8, int(ancho_in * 72 / (fs * (0.61 if negrita else 0.55))))
    lineas = []
    for linea in str(texto).split("\n"):
        lineas.extend(textwrap.wrap(linea, chars) or [""])
    return lineas


def _caja_negra(ax):
    """Ejes con fondo claro, sin grid y con los cuatro bordes negros."""
    ax.set_facecolor(SURFACE)
    ax.grid(False)
    ax.tick_params(colors=TEXT_PRIMARY, labelsize=10)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(1)


def _items(etiquetas, colores, tipo="barra"):
    """Elementos de leyenda: parche relleno+borde para barras, línea con punto para series, línea punteada para referencias."""
    if tipo == "linea":
        return [(Line2D([0], [0], color=c, lw=2.2, marker="o", markersize=5), e) for e, c in zip(etiquetas, colores)]
    if tipo == "referencia":
        return [(Line2D([0], [0], color=c, lw=2, ls="--"), e) for e, c in zip(etiquetas, colores)]
    return [(Patch(facecolor=to_rgba(c, FILL_ALPHA), edgecolor=c, linewidth=1.8), e) for e, c in zip(etiquetas, colores)]


def terminar(fig, titulo, subtitulo=None, items=None, fuente=None):
    """Encabezado (subtítulo y, si MOSTRAR_TITULO, título), regla, leyenda y pie. Va al final de cada gráfica."""
    w, h = fig.get_size_inches()
    util = w - 2 * MARGEN_X
    y = 0.22
    if MOSTRAR_TITULO and titulo:
        lt = _envolver(titulo, util, 15, negrita=True)
        fig.text(MARGEN_X / w, 1 - y / h, "\n".join(lt), ha="left", va="top", fontsize=15, fontweight="bold", color=TEXT_PRIMARY,
                 linespacing=1.2)
        y += 15 / 72 * (1.18 + (len(lt) - 1) * 1.2) + 0.08
    if subtitulo:
        ls = _envolver(subtitulo, util, 11)
        fig.text(MARGEN_X / w, 1 - y / h, "\n".join(ls), ha="left", va="top", fontsize=11, color=TEXT_SECONDARY, linespacing=1.35)
        y += 11 / 72 * (1.18 + (len(ls) - 1) * 1.35)
    y += 0.16
    fig.add_artist(Line2D([MARGEN_X / w, 1 - MARGEN_X / w], [1 - y / h] * 2, transform=fig.transFigure, color=GRIDLINE, lw=1.2))
    y += 0.14
    if items:
        etiquetas = [e for _, e in items]
        ancho_item = max(len(e) for e in etiquetas) * 10 * 0.56 / 72 + 0.75
        ncol = int(max(1, min(len(items), util // ancho_item)))
        leg = fig.legend([hd for hd, _ in items], etiquetas, loc="upper left", bbox_to_anchor=(MARGEN_X / w, 1 - y / h), ncol=ncol,
                         frameon=False, fontsize=10, borderaxespad=0, borderpad=0, handlelength=1.6, columnspacing=1.8)
        leg.set_in_layout(False)
        y += int(np.ceil(len(items) / ncol)) * 10 * 1.75 / 72 + 0.14
    abajo = 0.14
    if fuente:
        fig.text(MARGEN_X / w, 0.17 / h, f"Fuente: {fuente}", ha="left", va="bottom", fontsize=8.5, color=TEXT_SECONDARY)
        abajo = 0.46
    fig.tight_layout(rect=(0.012, abajo / h, 0.988, 1 - (y + 0.04) / h))
    plt.show()
    return fig


def _ejes_valor(ax, eje="y", fmt="{:,.0f}"):
    """Grid solo en el eje de valores y formato de sus ticks."""
    eje_ax = ax.yaxis if eje == "y" else ax.xaxis
    eje_ax.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt.format(v)))
    ax.grid(axis=eje, color=GRIDLINE, lw=0.8, zorder=0)


def _etiquetas_ejes(ax, xlabel="", ylabel=""):
    ax.set_xlabel(xlabel, fontsize=11, color=TEXT_SECONDARY, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=11, color=TEXT_SECONDARY, labelpad=8)


def guardar(fig, nombre, carpeta="figs"):
    """PDF para Overleaf y PNG para revisar."""
    import os
    os.makedirs(carpeta, exist_ok=True)
    fig.savefig(f"{carpeta}/{nombre}.pdf", facecolor=SURFACE)
    fig.savefig(f"{carpeta}/{nombre}.png", dpi=200, facecolor=SURFACE)


# ---------------------------------------------------------------------------
# Tipos de gráfica
# ---------------------------------------------------------------------------
def grafica_curvas(curvas, titulo, subtitulo=None, ylabel="Victorias", ylim=(0, 100), fuente=None, colores=None, nombres=None):
    """Una línea por serie a lo largo de las épocas. curvas = {clave: Serie indexada por época, en %}.
    Por defecto la clave es un experimento (color y nombre de COLORES y NOMBRES); con colores y nombres se puede
    graficar otra cosa, por ejemplo victorias, empates y derrotas de un solo experimento.
    Los marcadores se alternan entre series para que se vean aunque las líneas se encimen."""
    colores = colores or COLORES
    nombres = nombres or NOMBRES
    fig, ax = plt.subplots(figsize=(ANCHO, 5.6))
    fig.patch.set_facecolor(SURFACE)
    _caja_negra(ax)
    for k, (clave, serie) in enumerate(curvas.items()):
        ax.plot(serie.index, serie.to_numpy(dtype=float), color=colores[clave], lw=2.2, marker="o", markersize=5,
                markevery=(k * 2, 5 * len(curvas)), zorder=3 + k)
    ax.set_xlim(0, max(s.index.max() for s in curvas.values()) + 1)
    ax.set_ylim(*ylim)
    _ejes_valor(ax, "y", "{:.0f}%")
    _etiquetas_ejes(ax, "Época", ylabel)
    items = _items([nombres[c] for c in curvas], [colores[c] for c in curvas], "linea")
    return terminar(fig, titulo, subtitulo, items, fuente)


def _referencias(ax, referencias):
    """Líneas punteadas, en el color de cada experimento, para valores constantes (Q-Learning)."""
    for exp, v in referencias.items():
        ax.axhline(v, color=COLORES[exp], lw=2, ls="--", zorder=1)
        ax.text(-0.55, v, f" {exp}  {v:.1f}% ", va="center", ha="left", fontsize=9, fontweight="bold", color=TEXT_CELDA,
                bbox=dict(boxstyle="square,pad=0.2", fc=SURFACE, ec=COLORES[exp], lw=1.2), zorder=5)


def _cierre_distribucion(ax, muestras, referencias, ylim, ylabel):
    """Ejes, etiquetas con mediana y P25–P75 bajo cada experimento, y leyenda para violines y cajas."""
    exps = list(muestras)
    stats = {e: np.percentile(np.asarray(muestras[e], dtype=float), [25, 50, 75]) for e in exps}
    ax.set_xticks(range(len(exps)))
    ax.set_xticklabels([f"{NOMBRES[e]}\nmediana {stats[e][1]:.1f}%  ·  P25–P75 {stats[e][0]:.0f}–{stats[e][2]:.0f}%"
                        for e in exps], fontsize=10)
    ax.set_xlim(-0.6, len(exps) - 0.4)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
    _ejes_valor(ax, "y", "{:.0f}%")
    _etiquetas_ejes(ax, "", ylabel)
    items = _items([NOMBRES[e] for e in exps], [COLORES[e] for e in exps])
    return items + _items([NOMBRES[e] + " (constante)" for e in referencias], [COLORES[e] for e in referencias], "referencia")


def grafica_violines(muestras, referencias, titulo, subtitulo=None, ylabel="Victorias", ylim=(70, 100), fuente=None):
    """Violín por experimento con la distribución de sus valores por época (DQN oscila), con mediana y P25–P75.
    referencias = {id: valor} para experimentos estables (Q-Learning), dibujados como líneas punteadas."""
    exps = list(muestras)
    fig, ax = plt.subplots(figsize=(ANCHO, 6))
    fig.patch.set_facecolor(SURFACE)
    _caja_negra(ax)
    _referencias(ax, referencias)
    for i, exp in enumerate(exps):
        c = COLORES[exp]
        v = np.asarray(muestras[exp], dtype=float)
        partes = ax.violinplot(v, positions=[i], widths=0.7, showextrema=False)
        for cuerpo in partes["bodies"]:
            cuerpo.set_facecolor(to_rgba(c, FILL_ALPHA))
            cuerpo.set_edgecolor(c)
            cuerpo.set_linewidth(1.8)
            cuerpo.set_alpha(None)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.2, i + 0.2], [med, med], color=TEXT_PRIMARY, lw=2, zorder=4)
        ax.plot([i, i], [q1, q3], color=TEXT_PRIMARY, lw=1.2, zorder=4)
    items = _cierre_distribucion(ax, muestras, referencias, ylim, ylabel)
    return terminar(fig, titulo, subtitulo, items, fuente)


def grafica_cajas(muestras, referencias, titulo, subtitulo=None, ylabel="Victorias", ylim=(70, 100), fuente=None):
    """Caja por experimento (P25–P75, mediana, bigotes a 1.5 RIC y valores atípicos) con sus valores por época.
    referencias = {id: valor} para experimentos estables (Q-Learning), dibujados como líneas punteadas."""
    exps = list(muestras)
    fig, ax = plt.subplots(figsize=(ANCHO, 6))
    fig.patch.set_facecolor(SURFACE)
    _caja_negra(ax)
    _referencias(ax, referencias)
    for i, exp in enumerate(exps):
        c = COLORES[exp]
        ax.boxplot(np.asarray(muestras[exp], dtype=float), positions=[i], widths=0.45, patch_artist=True,
                   boxprops=dict(facecolor=to_rgba(c, FILL_ALPHA), edgecolor=c, linewidth=1.8),
                   medianprops=dict(color=TEXT_PRIMARY, linewidth=2), whiskerprops=dict(color=c, linewidth=1.6),
                   capprops=dict(color=c, linewidth=1.6),
                   flierprops=dict(marker="o", markersize=5, markerfacecolor=to_rgba(c, FILL_ALPHA), markeredgecolor=c))
    items = _cierre_distribucion(ax, muestras, referencias, ylim, ylabel)
    return terminar(fig, titulo, subtitulo, items, fuente)


def grafica_resultados(df, titulo, subtitulo=None, xlabel="% de las partidas de evaluación", fuente=None):
    """Barras 100% apiladas: una fila por experimento (índice = id), columnas Victorias / Empates / Derrotas en %."""
    cats = list(RESULTADOS)
    fig, ax = plt.subplots(figsize=(ANCHO, 0.75 * len(df) + 3.6))
    fig.patch.set_facecolor(SURFACE)
    _caja_negra(ax)
    y = np.arange(len(df))[::-1]
    izq = np.zeros(len(df))
    ancho_in = ANCHO * 0.62
    for c in cats:
        p = df[c].to_numpy(dtype=float) / 100
        col = RESULTADOS[c]
        ax.barh(y, p, left=izq, height=0.6, color=to_rgba(col, FILL_ALPHA), edgecolor=col, linewidth=1.5, zorder=2)
        for yi, l, pv in zip(y, izq, p):
            t = f"{pv:.1%}"
            if pv * ancho_in >= len(t) * 9 * 0.62 / 72 + 0.1:      # solo si cabe
                ax.text(l + pv / 2, yi, t, ha="center", va="center", fontsize=9, fontweight="bold", color=TEXT_CELDA)
        izq += p
    for yi, exp in zip(y, df.index):
        ax.add_patch(Rectangle((-0.035, yi - 0.3), 0.018, 0.6, color=COLORES[exp], transform=ax.get_yaxis_transform(),
                               clip_on=False))
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1))
    ax.set_yticks(y)
    ax.set_yticklabels([NOMBRES[e] for e in df.index], fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", pad=16)
    ax.set_ylim(-0.6, len(df) - 0.4)
    _etiquetas_ejes(ax, xlabel=xlabel)
    return terminar(fig, titulo, subtitulo, _items(cats, [RESULTADOS[c] for c in cats]), fuente)


def grafica_aciertos(df, titulo, subtitulo=None, color=AZUL, fuente=None):
    """Barras horizontales de aciertos (%) con su intervalo de confianza, en el color del experimento.
    df: columnas grupo, categoria, aciertos, bajo, alto."""
    fig, ax = plt.subplots(figsize=(ANCHO, 0.5 * len(df) + 3.6))
    fig.patch.set_facecolor(SURFACE)
    _caja_negra(ax)
    pos, cur, previo = [], 0.0, None
    for g in df["grupo"]:                                  # espacio extra entre grupos
        cur += 0.9 if previo is not None and g != previo else 0
        pos.append(cur)
        cur, previo = cur + 1, g
    y = max(pos) - np.array(pos)
    grupos = list(dict.fromkeys(df["grupo"]))
    for yi, (_, r) in zip(y, df.iterrows()):
        c = color
        ax.barh(yi, r["aciertos"], height=0.62, color=to_rgba(c, FILL_ALPHA), edgecolor=c, linewidth=1.6, zorder=2)
        ax.plot([r["bajo"], r["alto"]], [yi, yi], color=TEXT_PRIMARY, lw=1.2, zorder=3)
        ax.plot([r["bajo"]] * 2, [yi - 0.12, yi + 0.12], color=TEXT_PRIMARY, lw=1.2, zorder=3)
        ax.plot([r["alto"]] * 2, [yi - 0.12, yi + 0.12], color=TEXT_PRIMARY, lw=1.2, zorder=3)
        ax.text(max(r["alto"], r["aciertos"]), yi, f"  {r['aciertos']:.1f}%", va="center", ha="left", fontsize=9,
                fontweight="bold", color=TEXT_CELDA)
    for g in grupos:
        ys = y[(df["grupo"] == g).to_numpy()]
        ax.text(-0.01, ys.max() + 0.55, g.upper(), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9.5, fontweight="bold", color=TEXT_SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels(df["categoria"], fontsize=10)
    ax.set_ylim(y.min() - 0.6, y.max() + 1.0)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    _ejes_valor(ax, "x", "{:.0f}%")
    _etiquetas_ejes(ax, xlabel="Aciertos")
    items = _items(["Aciertos del LLM"], [color])
    items += [(Line2D([0], [0], color=TEXT_PRIMARY, lw=1.2, marker="|", markersize=9), "Intervalo de confianza al 95% (Wilson)")]
    return terminar(fig, titulo, subtitulo, items, fuente)


def grafica_heatmap(df, titulo, subtitulo=None, fmt="{:,.0f}", color=PALETA[2], xlabel="", ylabel="", fuente=None):
    """Heatmap de fondo claro al color del experimento que se analiza (color=COLORES[id]), con el valor en cada celda."""
    cmap = LinearSegmentedColormap.from_list("escala", [SURFACE, color])
    nr, nc = df.shape
    fig, ax = plt.subplots(figsize=(ANCHO, 0.62 * nr + 4.2))
    fig.patch.set_facecolor(SURFACE)
    _caja_negra(ax)
    v = df.to_numpy(dtype=float)
    ax.imshow(v, cmap=cmap, aspect="auto", vmin=0, vmax=np.nanmax(v))
    for i in range(nr):
        for j in range(nc):
            oscuro = v[i, j] > 0.6 * np.nanmax(v)
            ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if oscuro else TEXT_CELDA, fontweight="bold" if oscuro else "normal")
    ax.set_xticks(range(nc))
    ax.set_xticklabels(df.columns, fontsize=10)
    ax.set_yticks(range(nr))
    ax.set_yticklabels(df.index, fontsize=10)
    ax.tick_params(length=0)
    _etiquetas_ejes(ax, xlabel, ylabel)
    return terminar(fig, titulo, subtitulo, None, fuente)


def grafica_barras_exp(serie, titulo, subtitulo=None, xlabel="", fmt="{:,.0f}", textos=None, log=False, fuente=None):
    """Barras horizontales, una por experimento (índice = id), cada una en su color; textos opcionales al final."""
    exps = list(serie.index)
    fig, ax = plt.subplots(figsize=(ANCHO, 0.6 * len(exps) + 3.4))
    fig.patch.set_facecolor(SURFACE)
    _caja_negra(ax)
    y = np.arange(len(exps))[::-1]
    base = 1 if log else 0
    for yi, exp, v in zip(y, exps, serie):
        c = COLORES[exp]
        ax.barh(yi, v - base, left=base, height=0.62, color=to_rgba(c, FILL_ALPHA), edgecolor=c, linewidth=1.6, zorder=2)
        t = textos[exp] if textos else fmt.format(v)
        ax.text(v, yi, "  " + t, va="center", ha="left", fontsize=9, fontweight="bold", color=TEXT_CELDA)
    ax.set_yticks(y)
    ax.set_yticklabels([NOMBRES[e] for e in exps], fontsize=10)
    ax.set_ylim(-0.6, len(exps) - 0.4)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(1, serie.max() * 40)
        marcas = [m for m in [1, 10, 60, 600, 3600, 36000, 360000] if m <= serie.max() * 40]
        nombres = {1: "1 s", 10: "10 s", 60: "1 min", 600: "10 min", 3600: "1 h", 36000: "10 h", 360000: "100 h"}
        ax.set_xticks(marcas, [nombres[m] for m in marcas])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.grid(axis="x", color=GRIDLINE, lw=0.8, zorder=0)
    else:
        ax.set_xlim(0, serie.max() * 1.25)
        _ejes_valor(ax, "x", fmt)
    _etiquetas_ejes(ax, xlabel=xlabel)
    return terminar(fig, titulo, subtitulo, _items([NOMBRES[e] for e in exps], [COLORES[e] for e in exps]), fuente)



def grafica_tableros(tableros, titulo, subtitulo=None, fmt="{:.0f}%", fuente=None):
    """Tableros de 3x3 con el % de veces que se juega cada casilla. Una columna por experimento (en su color) y una
    fila por vista. tableros = {etiqueta de la fila: {id: Serie o arreglo de 9 valores, casillas 0–8}}.
    La escala de color es común dentro de cada fila, para comparar experimentos."""
    filas = list(tableros)
    exps = list(tableros[filas[0]])
    nf, nc = len(filas), len(exps)
    lado = 3.1
    fig, axs = plt.subplots(nf, nc, figsize=(ANCHO, lado * nf + 2.6), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for i, fila in enumerate(filas):
        vmax = max(np.nanmax(np.asarray(tableros[fila][e], dtype=float)) for e in exps)
        for j, exp in enumerate(exps):
            ax = axs[i, j]
            v = np.asarray(tableros[fila][exp], dtype=float).reshape(3, 3)
            cmap = LinearSegmentedColormap.from_list("escala", [SURFACE, COLORES[exp]])
            ax.imshow(v, cmap=cmap, vmin=0, vmax=vmax)
            for r in range(3):
                for c in range(3):
                    oscuro = v[r, c] > 0.6 * vmax
                    ax.text(c, r, fmt.format(v[r, c]), ha="center", va="center", fontsize=11,
                            color="white" if oscuro else TEXT_CELDA, fontweight="bold" if oscuro else "normal")
            for k in (0.5, 1.5):
                ax.axhline(k, color=TEXT_PRIMARY, lw=1.2)
                ax.axvline(k, color=TEXT_PRIMARY, lw=1.2)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(NOMBRES[exp], fontsize=10, fontweight="bold", color=TEXT_PRIMARY, pad=8)
            if j == 0:
                ax.set_ylabel(fila, fontsize=11, color=TEXT_SECONDARY, labelpad=10)
    items = _items([NOMBRES[e] for e in exps], [COLORES[e] for e in exps])
    return terminar(fig, titulo, subtitulo, items, fuente)