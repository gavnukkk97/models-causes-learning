"""Практика Н1. Тензоры: ранг, форма, расширение функций и векторизация.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n1.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н1. Тензоры
#
# В треке Н мы соберём модель машинного обучения своими руками. Всё, с чем она работает, —
# данные, параметры, предсказания, ошибки, градиенты — хранится в тензорах. Прежде чем
# строить модель, научимся с ними обращаться.
#
# В этой практике мы:
# 1. разложим цены «Чемодана» по скалярам, векторам, матрицам и тензору третьего ранга;
# 2. увидим правило однородности формы и что бывает, когда оно нарушено;
# 3. разберём, как функции «расширяются» на тензоры и как numpy выравнивает формы;
# 4. посчитаем суммы по последней оси — так ошибки превращаются в одно число;
# 5. замерим, во сколько раз векторный расчёт быстрее цикла на таблице бронирований.

# %%
import sys
import time
from pathlib import Path


def find_root() -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parents[4]
    here = Path.cwd()
    return next((p for p in [here, *here.parents] if (p / "course" / "lib").is_dir()), here)


ROOT = find_root()
sys.path.insert(0, str(ROOT / "course"))
IMG = ROOT / "course" / "tracks" / "nn" / "images"

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from lib import style, world

style.setup()

# %% [markdown]
# ## 1. Скаляр, вектор, матрица, тензор
#
# Возьмём четыре направления «Чемодана», ближайшие 7 дат вылета и три платформы.
# Цена билета складывается из базовой цены направления, множителя дня недели и
# сервисного сбора платформы. Сначала соберём цены обычными циклами — так видно, что
# лежит в каждой ячейке.

# %%
ROUTES = ["Москва — Сочи", "Москва — Казань", "Москва — Ереван", "Москва — Стамбул"]
DAYS = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
PLATFORMS = world.PLATFORMS                       # iOS, Android, Веб

base = [world.ROUTES[r] for r in ROUTES]          # базовая цена направления, ₽
day_factor = [1.00, 0.97, 0.96, 1.02, 1.10, 1.15, 1.06]   # пятница и суббота дороже
platform_factor = [1.00, 1.00, 1.02]              # на вебе сервисный сбор 2%

prices_loop = []
for b in base:
    by_day = []
    for d in day_factor:
        by_day.append([round(b * d * p, -1) for p in platform_factor])
    prices_loop.append(by_day)
prices = np.array(prices_loop)                    # тензор цен: направление × день × платформа

one_price = prices[0, 4, 0]                       # Москва — Сочи, пятница, iOS
week_sochi = prices[0, :, 0]                      # Москва — Сочи, 7 дней, iOS
week_ios = prices[:, :, 0]                        # 4 направления × 7 дней, iOS

for name, t in [("скаляр", one_price), ("вектор", week_sochi), ("матрица", week_ios), ("тензор", prices)]:
    t = np.asarray(t)
    print(f"{name:<8} ранг {t.ndim}  форма {t.shape!s:<10} элементов {t.size}")
print("Пятничный билет Москва — Сочи на iOS:", f"{one_price:,.0f} ₽".replace(",", " "))

# %% [markdown]
# **Ранг** — сколько индексов нужно, чтобы добраться до одного числа; **форма** — длины
# всех осей. Элементы тензора ранга 3 — матрицы, элементы матрицы — векторы, элементы
# вектора — скаляры. Каждое «снятие» индекса понижает ранг на единицу.

# %%
print("prices        :", prices.shape)
print("prices[0]     :", prices[0].shape, "— все дни и платформы одного направления")
print("prices[0, 4]  :", prices[0, 4].shape, "— пятница: три платформы")
print("prices[0, 4, 2]:", np.shape(prices[0, 4, 2]), "— одно число:", prices[0, 4, 2])

# %%
def draw_grid(ax, x0, y0, nrows, ncols, cell=1.0, fc=None, ec=None, values=None, ghost=False, fs=8):
    """Рисует сетку ячеек: левый верхний угол (x0, y0), ось y направлена вниз."""
    fc = fc or style.SEQ_STEPS[0]
    ec = ec or style.C1
    for i in range(nrows):
        for j in range(ncols):
            ax.add_patch(Rectangle((x0 + j * cell, y0 - (i + 1) * cell), cell, cell,
                                   facecolor="white" if ghost else fc, edgecolor=style.GREY if ghost else ec,
                                   lw=0.9, ls="--" if ghost else "-"))
            if values is not None:
                ax.text(x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell, values[i][j], ha="center", va="center",
                        fontsize=fs, color=style.INK2 if ghost else style.INK)


fig, ax = style.figure(size=(10.5, 3.3))
ax.set_xlim(-0.3, 30.0)
ax.set_ylim(-5.2, 3.6)
ax.set_aspect("equal")
ax.axis("off")
k = lambda v: f"{v / 1000:.1f}".replace(".", ",")
# скаляр
draw_grid(ax, 0, 0, 1, 1, cell=1.4, values=[[k(one_price)]], fs=8)
style.label(ax, 0, 2.6, "скаляр\nранг 0, форма ()")
# вектор (7,) — рисуем строкой: у вектора numpy нет «строк» и «столбцов», только одна ось
draw_grid(ax, 4.2, 0, 1, 7, values=[[k(v) for v in week_sochi]], fs=7)
style.label(ax, 4.2, 2.6, "вектор\nранг 1, форма (7,)")
# матрица (4, 7)
draw_grid(ax, 12.2, 0, 4, 7, values=[[k(v) for v in row] for row in week_ios], fs=7)
style.label(ax, 12.2, 2.6, "матрица\nранг 2, форма (4, 7)")
# тензор (4, 7, 3): три слоя-матрицы (по платформам) со сдвигом
for layer in (2, 1):
    draw_grid(ax, 20.2 + 0.7 * layer, 0.7 * layer, 4, 7, fc=style.SEQ_STEPS[layer])
draw_grid(ax, 20.2, 0, 4, 7, values=[[k(v) for v in row] for row in prices[:, :, 0]], fs=7)
style.label(ax, 21.6, 2.6, "тензор\nранг 3, форма (4, 7, 3)")
for x, y, lab in [(0.7, -2.0, "одна цена"), (7.7, -1.6, "7 дней"),
                  (15.7, -4.6, "4 направления × 7 дней"), (23.7, -4.6, "× 3 платформы (слои)")]:
    style.label(ax, x, y, lab, ha="center", color=style.INK2)
style.title(ax, "Цены билетов как тензоры разного ранга",
            "тыс. ₽; направление × день недели × платформа; данные синтетические")
style.save(fig, IMG / "n1_ranks.png")

# %% [markdown]
# ## 2. Правило однородности формы
#
# Тензор — это «прямоугольная» таблица любой размерности: все элементы на одной оси имеют
# одинаковую форму. Матрица, у которой в одной строке 3 числа, а в другой 2, — не
# тензор. numpy откажется такую собирать.

# %%
try:
    np.array([[14_000, 9_000, 24_000], [32_000, 41_000]], dtype=float)
except ValueError as e:
    print("Ошибка numpy:", str(e).split(".")[0])

# Если данных за день нет, дыру заполняют явно — пропуском, а не «короткой строкой»
ragged_fixed = np.array([[14_000, 9_000, 24_000], [32_000, 41_000, np.nan]])
print("Форма после заполнения пропуска:", ragged_fixed.shape)

# %% [markdown]
# > **Правило.** У всех элементов тензора одинаковая форма. Поэтому форма тензора — это
# > просто список длин осей, а ранг — длина этого списка.
#
# ## 3. Расширение функций на тензоры
#
# Функцию, написанную для одного числа, numpy применяет к каждому элементу тензора:
# форма сохраняется. Скидка 5% одинаково работает для одной цены и для всего тензора.

# %%
def discount(price):
    """Скидка 5% и округление до 10 ₽ — функция, написанная «для одного числа»."""
    return np.round(price * 0.95, -1)


for t in [one_price, week_sochi, prices]:
    print(f"discount: форма {np.shape(t)!s:<10} → {np.shape(discount(t))}")

# %% [markdown]
# С двумя аргументами интереснее. Если формы совпадают, операция идёт поэлементно.
# Если нет — numpy пытается **расширить** (broadcasting) меньший тензор:
#
# 1. выравнивает формы **по правому краю**;
# 2. недостающие оси слева считает осями длины 1;
# 3. на каждой оси длины должны совпадать, или одна из них должна быть равна 1 —
#    ось длины 1 «растягивается» копиями;
# 4. иначе — ошибка.

# %%
markup_route = np.array([300.0, 250.0, 500.0, 600.0])     # сбор за направление, ₽ — форма (4,)
day_extra = np.array([0, 0, 0, 0, 200, 300, 100.0])         # доплата за день, ₽ — форма (7,)

print("week_ios", week_ios.shape, "+ day_extra", day_extra.shape, "→", (week_ios + day_extra).shape)
try:
    week_ios + markup_route
except ValueError as e:
    print("week_ios", week_ios.shape, "+ markup_route", markup_route.shape, "→ ошибка:", str(e).split("\n")[0])
col = markup_route[:, None]                                  # форма (4, 1)
print("week_ios", week_ios.shape, "+ markup_route[:, None]", col.shape, "→", (week_ios + col).shape)

# %% [markdown]
# Таблица примеров: какие формы совместимы и что получится.

# %%
pairs = [((4, 7), ()), ((4, 7), (7,)), ((4, 7), (4,)), ((4, 7), (4, 1)), ((4, 7), (1, 7)),
         ((4, 1), (1, 7)), ((4, 7, 3), (3,)), ((4, 7, 3), (4, 7)), ((4, 7, 3), (4, 7, 1)),
         ((5,), (5, 1))]
print(f"{'A':<12}{'B':<12}результат")
for a, b in pairs:
    try:
        res = str(np.broadcast_shapes(a, b))
    except ValueError:
        res = "ошибка"
    print(f"{str(a):<12}{str(b):<12}{res}")

# %% [markdown]
# Расширение работает и как «внешнее произведение»: вектор-столбец (4, 1) на вектор-строку
# (1, 7) даёт матрицу (4, 7). Наш тензор цен из раздела 1 собирается одной строкой без
# циклов — и совпадает с циклической версией.

# %%
base_v = np.array(base, dtype=float)
prices_bc = np.round(base_v[:, None, None] * np.array(day_factor)[None, :, None]
                     * np.array(platform_factor)[None, None, :], -1)
print("Форма:", prices_bc.shape, "| совпадает с циклами:", np.array_equal(prices_bc, prices))

# %%
fig, ax = style.figure(size=(10, 4.6))
ax.set_xlim(-0.5, 25)
ax.set_ylim(-11.3, 1.3)
ax.set_aspect("equal")
ax.axis("off")
# Совместимые формы: (4, 7) + (4, 1) → (4, 7)
draw_grid(ax, 0, 0, 4, 7)
style.label(ax, 0, 0.7, "цены (4, 7)")
ax.text(7.6, -2, "+", fontsize=16, ha="center", va="center", color=style.INK)
draw_grid(ax, 8.2, 0, 4, 1, fc=style.SEQ_STEPS[3])
draw_grid(ax, 9.2, 0, 4, 6, ghost=True)
style.label(ax, 8.2, 0.7, "сбор (4, 1) → растянут до (4, 7)")
ax.text(15.8, -2, "=", fontsize=16, ha="center", va="center", color=style.INK)
draw_grid(ax, 16.4, 0, 4, 7, fc=style.SEQ_STEPS[1])
style.label(ax, 16.4, 0.7, "результат (4, 7)")
# Несовместимые формы: (4, 7) + (4,) → ошибка
y2 = -6
draw_grid(ax, 0, y2, 4, 7)
style.label(ax, 0, y2 + 0.7, "цены (4, 7)")
ax.text(7.6, y2 - 2, "+", fontsize=16, ha="center", va="center", color=style.INK)
draw_grid(ax, 8.2, y2, 1, 4, fc="#fcd9c4", ec=style.C2)
style.label(ax, 8.2, y2 + 0.7, "сбор (4,): у вектора одна ось")
ax.text(15.8, y2 - 2, "→", fontsize=16, ha="center", va="center", color=style.INK)
style.label(ax, 16.4, y2 - 1.0, "выравниваем по правому краю:", color=style.INK2)
style.label(ax, 16.4, y2 - 2.0, "цены:  4  7", family="monospace")
style.label(ax, 16.4, y2 - 2.9, "сбор:     4", family="monospace")
style.label(ax, 16.4, y2 - 4.0, "7 ≠ 4 и ни одна не равна 1 → ошибка", weight="bold")
style.title(ax, "Расширение форм: когда numpy растягивает тензор, а когда отказывается",
            "пунктир — копии, которые numpy «додумывает», не создавая их в памяти")
style.save(fig, IMG / "n1_broadcasting.png")

# %% [markdown]
# ### Тихая ловушка: (n,) минус (n, 1)
#
# Самая дорогая ошибка с формами не падает, а молча даёт неверное число. Пусть ys — цены
# пяти билетов формы (5,), а предсказания модели случайно пришли столбцом формы (5, 1).

# %%
ys = np.array([14.2, 15.1, 13.8, 16.0, 14.9])               # тыс. ₽, форма (5,)
pred_col = np.array([[14.0], [15.0], [14.0], [15.5], [15.0]])   # форма (5, 1)
diff = ys - pred_col
print("Форма разности:", diff.shape, "— вместо (5,)")
print(f"Квадратичная ошибка с ловушкой: {np.sum(diff ** 2):.2f}")
print(f"Правильная (после ravel):       {np.sum((ys - pred_col.ravel()) ** 2):.2f}")

# %% [markdown]
# Вместо пяти отклонений numpy посчитал все 25 попарных разностей «каждый билет минус
# каждое предсказание». Защита — проверять формы (`assert pred.shape == ys.shape`) там,
# где они меняются.
#
# ## 4. Сумма по последней оси
#
# Сумма (среднее, максимум) по оси убирает эту ось из формы. Чаще всего суммируют по
# **последней** оси: внутри неё лежат «самые мелкие» элементы — платформы внутри дня,
# отклонения внутри набора данных.
#
# Соберём из таблицы бронирований тензор счётчиков: направление × неделя до вылета ×
# платформа.

# %%
N = 100_000
r = world.rng(11)
route_id = r.choice(4, size=N, p=[0.40, 0.25, 0.20, 0.15])
p_days = np.exp(-np.arange(56) / 18)
days_before = r.choice(56, size=N, p=p_days / p_days.sum())             # 0–55 дней, чаще — ближе к вылету
week = days_before // 7                                                 # 0–7
p_web = 0.12 + 0.03 * week                                              # дальние брони чаще с компьютера
u = r.random(N)
platform_id = np.where(u < p_web, 2, np.where(u < p_web + (1 - p_web) * 0.55, 0, 1))
price = (base_v[route_id] * (1.35 - 0.006 * days_before) * np.array(platform_factor)[platform_id]
         * r.lognormal(0, 0.08, N)).round(-1)
bookings = pd.DataFrame({
    "route": np.array(ROUTES)[route_id], "platform": np.array(PLATFORMS)[platform_id],
    "days_before": days_before, "price": price,
})
print(bookings.head().to_string())

counts = np.zeros((4, 8, 3), dtype=int)
np.add.at(counts, (route_id, week, platform_id), 1)
print("\nТензор счётчиков:", counts.shape, "| всего броней:", counts.sum())

by_week = counts.sum(axis=-1)                          # сумма по последней оси: (4, 8, 3) → (4, 8)
print("Сумма по последней оси:", by_week.shape)
share = counts / counts.sum(axis=-1, keepdims=True)    # (4, 8, 3) / (4, 8, 1) → (4, 8, 3)
print("Доли платформ (keepdims):", share.shape, "| суммы долей:", np.unique(share.sum(-1).round(12)))
try:
    counts / counts.sum(axis=-1)
except ValueError:
    print("Без keepdims: (4, 8, 3) / (4, 8) → ошибка: справа 3 против 8")
print("Доля веба, Москва — Сочи, недели 0–7:", np.round(share[0, :, 2], 2).tolist())

# %%
fig, axes = style.figure(1, 2, size=(10.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
im = ax.imshow(by_week, cmap=style.SEQ, aspect="auto")
for i in range(4):
    for j in range(8):
        v = by_week[i, j]
        ax.text(j, i, f"{v:,}".replace(",", " "), ha="center", va="center", fontsize=8,
                color="white" if v > by_week.max() * 0.55 else style.INK)
ax.set_xticks(range(8), [str(w) for w in range(8)])
ax.set_yticks(range(4), ROUTES)
ax.set_xlabel("недель до вылета")
ax.grid(False)
ax.set_title("counts.sum(axis=-1): форма (4, 8)", fontsize=11)
ax = axes[1]
weeks = np.arange(8)
bottom = np.zeros(8)
for pid, (name, c) in enumerate(zip(PLATFORMS, [style.C1, style.C3, style.C2])):
    ax.bar(weeks, share[0, :, pid], bottom=bottom, color=c, width=0.75)
    style.label(ax, 7.5, bottom[-1] + share[0, -1, pid] / 2, name)
    bottom += share[0, :, pid]
ax.set_xlim(-0.6, 8.6)
ax.set_xticks(range(8))
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("недель до вылета")
ax.set_title("доли платформ, Москва — Сочи (keepdims)", fontsize=11)
fig.suptitle("Сумма по последней оси: брони по направлениям и неделям", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Тензор счётчиков направление × неделя × платформа, " + style.fmt(N, 0) + " синтетических броней.")
style.save(fig, IMG / "n1_axis_sum.png")

# %% [markdown]
# Та же операция будет главной в Н2: квадратичная ошибка модели — это сумма по последней
# оси вектора квадратов отклонений. Тензор отклонений любой формы → одно число.
#
# ## 5. Векторизация: цикл против numpy
#
# Правило кэшбэка: 5% от цены, если бронь сделана за 14 дней и раньше, иначе 2%; в
# приложении (iOS, Android) ещё +1 п. п.; не больше 1 500 ₽ за бронь. Сколько кэшбэка
# начислим по 100 000 броням? Посчитаем тремя способами.

# %%
def cashback_one(price, days_before, platform):
    """Кэшбэк по одной брони — так правило обычно пишут сначала."""
    rate = 0.05 if days_before >= 14 else 0.02
    if platform != "Веб":
        rate += 0.01
    return min(price * rate, 1500.0)


def timed(f, repeat=1):
    best, out = np.inf, None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t0)
    return best, out


t_apply, cb_apply = timed(lambda: bookings.apply(
    lambda row: cashback_one(row["price"], row["days_before"], row["platform"]), axis=1).to_numpy())
t_loop, cb_loop = timed(lambda: np.array([cashback_one(p, d, pl) for p, d, pl in zip(
    bookings["price"].tolist(), bookings["days_before"].tolist(), bookings["platform"].tolist())]), repeat=3)


def cashback_vec(price, days_before, platform_id):
    """То же правило для целых столбцов: условия через np.where, потолок через np.minimum."""
    rate = np.where(days_before >= 14, 0.05, 0.02) + np.where(platform_id != 2, 0.01, 0.0)
    return np.minimum(price * rate, 1500.0)


t_vec, cb_vec = timed(lambda: cashback_vec(price, days_before, platform_id), repeat=20)
print(f"df.apply по строкам: {t_apply:8.3f} с")
print(f"цикл Python по спискам: {t_loop:5.3f} с")
print(f"numpy столбцами:     {t_vec * 1000:8.2f} мс")
print("Результаты совпадают:", np.allclose(cb_apply, cb_vec), np.allclose(cb_loop, cb_vec))
print(f"numpy быстрее apply в {style.fmt(t_apply / t_vec, 0)} раз, быстрее цикла в {style.fmt(t_loop / t_vec, 0)} раз")
print(f"Кэшбэк по {style.fmt(N, 0)} броням: {style.fmt(cb_vec.sum(), 0)} ₽")

# %%
fig, ax = style.figure(size=(8, 3.2))
names = ["df.apply по строкам", "цикл Python по спискам", "numpy столбцами"]
times = np.array([t_apply, t_loop, t_vec])
ax.barh(names, times, color=[style.GREY, style.GREY, style.C1], height=0.55)
ax.set_xscale("log")
ax.invert_yaxis()
for i, t in enumerate(times):
    txt = f"{style.fmt(t, 2)} с" if t >= 0.1 else f"{style.fmt(t * 1000, 1)} мс"
    style.label(ax, t * 1.15, i, txt)
ax.set_xlim(times.min() / 3, times.max() * 8)
ax.xaxis.set_major_formatter(lambda v, _: f"{style.fmt(v * 1000, 0)} мс" if v < 0.1 else f"{style.fmt(v, 1 if v < 1 else 0)} с")
ax.set_xlabel("время, секунды (логарифмическая шкала)")
ax.grid(axis="y", visible=False)
style.title(ax, "Время расчёта кэшбэка по 100 000 броням",
            "одно и то же правило; время зависит от компьютера, порядок разницы — нет")
style.save(fig, IMG / "n1_timing.png")

# %% [markdown]
# Векторный код быстрее не из-за «магии», а потому что цикл по элементам идёт внутри numpy
# на C, без интерпретатора Python на каждой строке. И короче: правило уместилось в две
# строки, и его легко сверить с текстом условия.
#
# ## 6. Как это выглядит во фреймворке (необязательно)
#
# В PyTorch тензоры устроены так же: ранг, форма, те же правила расширения. Ячейка
# сработает, только если PyTorch установлен (в Colab он есть).

# %%
try:
    import torch

    t = torch.tensor(prices)
    print("torch:", t.shape, "| сумма по последней оси:", t.sum(dim=-1).shape,
          "| расширение (4, 7, 3) + (3,):", (t + torch.tensor([0.0, 0.0, 100.0])).shape)
except ImportError:
    print("PyTorch не установлен — пропускаем.")

# %% [markdown]
# ## Задания
#
# 1. Какой формы будет `prices[:, 4]` и `prices[..., 0]`? Сначала ответьте, потом проверьте.
# 2. Сбор за направление нужно прибавить к тензору `prices` формы (4, 7, 3). Какой формы
#    должен быть тензор сбора? Получите его из `markup_route` и проверьте.
# 3. Посчитайте среднюю цену каждого направления по всем дням и платформам одной строкой,
#    затем отклонение каждой цены от средней своего направления. Какие формы у вас вышли?
# 4. Перепишите правило кэшбэка так, чтобы на вебе потолок был 1 000 ₽, а в приложении
#    1 500 ₽. Сравните время цикла и векторной версии.
