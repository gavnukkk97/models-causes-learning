"""Единый стиль рисунков курса.

Использование в практике:

    from lib import style
    style.setup()
    fig, ax = style.figure()
    ax.plot(x, y, color=style.C1)
    style.title(ax, "Что показывает рисунок", "подзаголовок: условия, n, seed")
    style.save(fig, IMG / "b1_garden.png")

Цвета — по ролям, а не по вкусу:
  C1, C2, C3 — категориальные серии в фиксированном порядке (синий, оранжевый, бирюзовый);
  на одном рисунке не больше трёх серий, иначе — малые множители или «прочее».
  GREY — фон, контекст, «всё остальное»; TRUTH — истинное значение в симуляциях.
  SEQ — последовательная шкала одного оттенка (синий) для величин.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Категориальная палитра: первые три слота проходят проверку на дальтонизм попарно.
C1 = "#257de0"  # синий
C2 = "#f47230"  # оранжевый
C3 = "#00b894"  # бирюзовый
C4 = "#6a4ce2"  # фиолетовый — только в линейных/столбчатых рядах рядом с C1–C3
SERIES = [C1, C2, C3, C4]

INK = "#191919"        # основной текст
INK2 = "#666666"       # вторичный текст, подписи осей
GRID = "#e6e6e6"       # сетка
GREY = "#b8b8b8"       # контекст, фон, «остальное»
GREY_LIGHT = "#e9e9e9"
TRUTH = "#191919"      # истинное значение в симуляции — тёмная пунктирная линия
SURFACE = "#ffffff"

# Последовательная шкала (синий, светлый → тёмный) и расходящаяся (синий ↔ серый ↔ красный).
SEQ_STEPS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("course_seq", SEQ_STEPS)
DIV = LinearSegmentedColormap.from_list("course_div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#c62f30"])

FIGSIZE = (8.0, 4.5)
DPI = 150


def setup() -> None:
    """Глобальные настройки matplotlib: шрифт с кириллицей, тонкие оси, приглушённая сетка."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10.5,
        "axes.labelcolor": INK2,
        "axes.edgecolor": GREY,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "patch.linewidth": 0,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def figure(nrows: int = 1, ncols: int = 1, size: tuple[float, float] | None = None, **kw):
    """Фигура в стандартном размере курса. Возвращает (fig, ax) или (fig, axes)."""
    setup()
    fig, ax = plt.subplots(nrows, ncols, figsize=size or FIGSIZE, constrained_layout=True, **kw)
    return fig, ax


def title(ax, text: str, subtitle: str | None = None) -> None:
    """Заголовок говорит, что показано (а не вывод); подзаголовок — условия и оговорки."""
    if subtitle:
        ax.set_title(text + "\n", loc="left")
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    else:
        ax.set_title(text, loc="left")


def label(ax, x, y, text: str, color: str = INK, **kw) -> None:
    """Прямая подпись серии или точки. Текст — цветом текста; цвет серии несёт маркер."""
    kw.setdefault("fontsize", 9.5)
    kw.setdefault("va", "center")
    ax.text(x, y, text, color=color, **kw)


def note(fig_or_ax, text: str) -> None:
    """Оговорка под всем рисунком (например, «данные синтетические»). Не наезжает на подписи осей."""
    fig = fig_or_ax.figure if hasattr(fig_or_ax, "transAxes") else fig_or_ax
    fig.text(0.01, -0.01, text, fontsize=8.5, color=INK2, va="top", ha="left")


def fmt(x: float, d: int = 2) -> str:
    """Число по-русски: десятичная запятая, узкий пробел между разрядами."""
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def pct(x: float, d: int = 0) -> str:
    """Доля → проценты по-русски: 0.183 → «18%», d=1 → «18,3%»."""
    return fmt(100 * x, d) + "%"


def save(fig, path: str | Path) -> Path:
    """Сохраняет PNG; в ноутбуке ещё и показывает рисунок."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    if "inline" in matplotlib.get_backend().lower():
        plt.show()
    else:
        plt.close(fig)
    print(f"рисунок: {path.name}")
    return path
