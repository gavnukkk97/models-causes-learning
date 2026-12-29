"""Практика Н2. Прямая, параметры и потери.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n2.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н2. Прямая, параметры и потери
#
# Продакт «Чемодана» хочет подсказку в поиске: «купите сейчас — через неделю будет дороже
# примерно на N ₽». Для этого нужна модель цены билета от глубины бронирования — сколько
# недель осталось до вылета.
#
# В этой практике мы:
# 1. запишем прямую как функцию параметров, которая возвращает функцию данных;
# 2. запишем квадратичную ошибку как функцию данных, которая возвращает функцию параметров;
# 3. нарисуем рельеф потерь по двум параметрам;
# 4. подберём параметры «на ощупь» — перебором по сетке — и посчитаем, сколько это стоит.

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

from lib import style, world

style.setup()

# %% [markdown]
# ## 1. Данные: 40 броней Москва — Сочи
#
# Механизм синтетических данных задаём явно. Глубина бронирования — от 1 до 56 дней;
# меряем её в неделях, чтобы наклон читался как «насколько дешевле билет за каждую неделю
# ранней покупки». Цена — в тысячах рублей, округлена до 10 ₽.
#
# Истина симуляции: в день вылета билет стоит 18,5 тыс. ₽ и дешевеет на 0,65 тыс. ₽ за
# каждую неделю до вылета; остальное — шум со стандартным отклонением 1,3 тыс. ₽
# (разные авиакомпании, время вылета, остаток мест). В жизни истину не знает никто.

# %%
W_TRUE, B_TRUE, SIGMA = -0.65, 18.5, 1.3   # тыс. ₽ за неделю; тыс. ₽ в день вылета; шум
N = 40
r = world.rng(3)
days = r.integers(1, 57, N)                     # дней до вылета
xs = days / 7                                   # недель до вылета
ys = np.round(B_TRUE + W_TRUE * xs + r.normal(0, SIGMA, N), 2)   # цена, тыс. ₽

data = pd.DataFrame({"дней до вылета": days, "недель": xs.round(2), "цена, тыс. ₽": ys})
print(data.head(6).to_string(index=False))
print(f"\nБроней: {N}; недель до вылета: от {xs.min():.2f} до {xs.max():.2f}; "
      f"цена: от {ys.min():.2f} до {ys.max():.2f}, средняя {ys.mean():.2f} тыс. ₽")
print("xs:", xs.shape, " ys:", ys.shape)

# %% [markdown]
# ## 2. Модель — функция параметров, которая возвращает функцию данных
#
# Прямая задаётся двумя числами: наклоном w и сдвигом b. Пока они не выбраны, «прямой»
# нет — есть семейство прямых. Запишем это буквально: `line(theta)` получает параметры
# θ = (w, b) и возвращает функцию, которая по глубине x считает цену.

# %%
def line(theta):
    """Модель: параметры θ = (w, b) → функция x ↦ w·x + b."""
    w, b = theta

    def predict(x):
        return w * x + b

    return predict


guess = line(np.array([-0.3, 17.0]))            # конкретная прямая из семейства
print("Прогноз на 0, 2 и 4 недели:", guess(np.array([0.0, 2.0, 4.0])))
print("Форма прогноза для всех броней:", guess(xs).shape, "— как у ys:", ys.shape)

# %% [markdown]
# Благодаря расширению из Н1 одна и та же функция работает и для одного числа, и для
# вектора из 40 глубин.
#
# ## 3. Потери — функция данных, которая возвращает функцию параметров
#
# Насколько прямая плоха? Для каждой брони считаем отклонение факта от прогноза, возводим
# в квадрат и складываем: **квадратичная ошибка** (L2). Квадрат делает все отклонения
# положительными и сильнее штрафует большие промахи.
#
# Важно, *чего* эта ошибка функция. Данные у нас фиксированы — мы их уже собрали.
# Меняться будут параметры. Поэтому `l2_loss(model)(xs, ys)` возвращает функцию θ:
# число, которое мы будем уменьшать.

# %%
def l2_loss(model):
    """Потери: модель → (данные → (θ → число))."""
    def on_data(xs, ys):
        def at(theta):
            pred = model(theta)(xs)
            assert pred.shape == ys.shape          # урок Н1: формы должны совпадать
            return np.sum((ys - pred) ** 2)        # сумма по последней оси
        return at
    return on_data


loss = l2_loss(line)(xs, ys)                    # функция одного аргумента — θ

# Контрольный ответ: для прямой минимум известен в явном виде (метод наименьших квадратов)
w_best, b_best = np.polyfit(xs, ys, 1)
theta_best = np.array([w_best, b_best])
candidates = {
    "средняя цена (w = 0)": np.array([0.0, ys.mean()]),
    "на глаз": np.array([-0.3, 17.0]),
    "наименьшие квадраты": theta_best,
    "истина симуляции": np.array([W_TRUE, B_TRUE]),
}
print(f"{'прямая':<22}{'w':>8}{'b':>8}{'L2':>9}{'RMSE, ₽':>10}")
for name, th in candidates.items():
    L = loss(th)
    print(f"{name:<22}{th[0]:8.3f}{th[1]:8.3f}{L:9.2f}{np.sqrt(L / N) * 1000:10.0f}")
L_best = loss(theta_best)

# %%
fig, ax = style.figure(size=(8, 4.4))
ax.scatter(xs, ys, s=28, color=style.INK2, alpha=0.75, zorder=3, lw=0)
grid_x = np.array([0, 8.4])
show = [("средняя цена (w = 0)", style.GREY), ("на глаз", style.C2), ("наименьшие квадраты", style.C1)]
for name, c in show:
    th = candidates[name]
    ax.plot(grid_x, line(th)(grid_x), color=c, lw=2.2 if c == style.C1 else 1.8)
    style.label(ax, 8.5, line(th)(8.4), f"{name}: L2 = {style.fmt(loss(th), 1)}")
ax.set_xlim(0, 13.2)
ax.set_xticks(range(0, 9))
ax.set_xlabel("недель до вылета")
ax.set_ylabel("цена билета, тыс. ₽")
style.title(ax, "Три прямые из одного семейства и их квадратичная ошибка",
            f"{N} синтетических броней Москва — Сочи, seed 3")
style.save(fig, IMG / "n2_lines.png")

# %% [markdown]
# Горизонтальная прямая «средняя цена» — лучшее, что можно сделать без глубины
# бронирования. Прямая «на глаз» уже лучше. Наименьшие квадраты дают минимум — но так
# просто только у прямой; у нейросети формулы для минимума не будет.

# %%
fig, axes = style.figure(1, 2, size=(10, 3.8), sharey=True)
for ax, name in zip(axes, ["средняя цена (w = 0)", "наименьшие квадраты"]):
    th = candidates[name]
    pred = line(th)(xs)
    ax.vlines(xs, pred, ys, color=style.C2, lw=1.2, alpha=0.9)
    ax.scatter(xs, ys, s=22, color=style.INK2, zorder=3, lw=0)
    ax.plot(grid_x, line(th)(grid_x), color=style.C1)
    ax.set_xlabel("недель до вылета")
    ax.set_title(f"{name}: L2 = {style.fmt(loss(th), 1)}", fontsize=11)
axes[0].set_ylabel("цена билета, тыс. ₽")
fig.suptitle("Отклонения факта от прогноза: их квадраты и складывает L2", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Оранжевые отрезки — отклонения ys − прогноз. Данные синтетические.")
style.save(fig, IMG / "n2_residuals.png")

# %% [markdown]
# ## 4. Рельеф потерь
#
# Функция `loss` принимает точку на плоскости (w, b) и возвращает число. Посчитаем её на
# сетке и нарисуем линии уровня, как высоты на карте. Минимум — дно рельефа.

# %%
W_RANGE, B_RANGE = (-2.5, 1.5), (12.0, 25.0)
wg = np.linspace(*W_RANGE, 201)
bg = np.linspace(*B_RANGE, 201)
WW, BB = np.meshgrid(wg, bg)
# Векторизованный расчёт (Н1): (201, 201, 1) против (40,) → (201, 201, 40) → сумма по последней оси
LL = np.sum((ys - (WW[..., None] * xs + BB[..., None])) ** 2, axis=-1)
print("Рельеф:", LL.shape, f"| минимум на сетке {LL.min():.2f}, точный минимум {L_best:.2f}")

levels = L_best * np.array([1.05, 1.25, 1.6, 2.5, 4, 7, 12, 20, 35, 60])
fig, ax = style.figure(size=(8, 5))
cf = ax.contourf(WW, BB, LL, levels=np.r_[L_best, levels, LL.max()], cmap=style.SEQ.reversed(), alpha=0.85)
ax.contour(WW, BB, LL, levels=levels, colors=style.SURFACE, linewidths=0.6)
ax.plot(*theta_best, marker="*", ms=14, color=style.C2, mec="white", zorder=5)
style.label(ax, theta_best[0] + 0.08, theta_best[1] + 0.5, "минимум", color=style.SURFACE, weight="bold")
for name, mk in [("средняя цена (w = 0)", "o"), ("на глаз", "s")]:
    th = candidates[name]
    ax.plot(*th, marker=mk, ms=8, color=style.SURFACE, mec=style.INK, zorder=5)
    style.label(ax, th[0] + 0.1, th[1] - 0.45, name, color=style.INK)
ax.set_xlabel("наклон w, тыс. ₽ за неделю")
ax.set_ylabel("сдвиг b, тыс. ₽")
ax.grid(False)
style.title(ax, "Рельеф квадратичной ошибки по параметрам (w, b)",
            "чем темнее, тем меньше L2; линии уровня: минимум × 1,05; 1,25; 1,6; 2,5; 4…")
style.save(fig, IMG / "n2_relief.png")

# %% [markdown]
# Рельеф — вытянутый овраг: вдоль одного направления стенки крутые, вдоль другого дно
# почти плоское. Срезы через минимум показывают это численно.

# %%
delta = np.linspace(-3, 3, 241)
L_w = np.array([loss(theta_best + np.array([d, 0.0])) for d in delta])   # двигаем только w
L_b = np.array([loss(theta_best + np.array([0.0, d])) for d in delta])   # двигаем только b
# Насколько вырастут потери, если сдвинуться от минимума на 1 по каждому параметру
dw = loss(theta_best + np.array([1.0, 0])) - L_best
db = loss(theta_best + np.array([0, 1.0])) - L_best
print(f"Сдвиг w на 1: потери растут на {dw:.1f}; сдвиг b на 1: на {db:.1f} (в {dw / db:.1f} раза меньше)")

fig, ax = style.figure(size=(8, 3.9))
ax.plot(delta, L_w, color=style.C1)
ax.plot(delta, L_b, color=style.C2)
style.label(ax, 1.45, 1400, "двигаем только наклон w", ha="left")
style.label(ax, -3.0, 470, "двигаем только сдвиг b", ha="left", va="bottom")
ax.axvline(0, color=style.INK2, lw=1, ls="--")
ax.set_ylim(0, 1500)
ax.set_xlabel("отступ от минимума по одному параметру")
ax.set_ylabel("L2")
style.title(ax, "Срезы рельефа через минимум: потери при сдвиге одного параметра",
            "те же 40 броней; пунктир — минимум")
style.save(fig, IMG / "n2_slices.png")

# %% [markdown]
# ## 5. Подбор «на ощупь»: перебор по сетке
#
# Самый прямолинейный способ найти дно — посчитать потери во всех узлах сетки и взять
# наименьшее. Сравним три шага сетки на том же прямоугольнике.

# %%
rows = []
t_eval = None
for step in [0.5, 0.1, 0.01]:
    wv = np.arange(W_RANGE[0], W_RANGE[1] + 1e-9, step)
    bv = np.arange(B_RANGE[0], B_RANGE[1] + 1e-9, step)
    t0 = time.perf_counter()
    best_L, best_th = np.inf, None
    for w in wv:                       # честный перебор: одна оценка потерь на узел
        for b in bv:
            L = loss((w, b))
            if L < best_L:
                best_L, best_th = L, (w, b)
    dt = time.perf_counter() - t0
    n_eval = len(wv) * len(bv)
    t_eval = dt / n_eval
    rows.append((step, n_eval, best_th[0], best_th[1], best_L, best_L - L_best, dt))
print(f"{'шаг':>5}{'узлов':>9}{'w':>8}{'b':>8}{'L2':>9}{'лишнее':>9}{'время, с':>10}")
for step, n_eval, w, b, L, ex, dt in rows:
    print(f"{step:5.2f}{n_eval:9d}{w:8.2f}{b:8.2f}{L:9.2f}{ex:9.3f}{dt:10.2f}")
print(f"Одна оценка потерь на 40 бронях: {t_eval * 1e6:.1f} мкс")

# %% [markdown]
# Сетка с шагом 0,01 находит минимум почти точно, но требует полмиллиона оценок потерь —
# и это для **двух** параметров. Сколько будет стоить сетка из 100 значений на каждый
# параметр, если параметров больше?

# %%
ks = np.arange(1, 9)
n_nodes = 100.0 ** ks
secs = n_nodes * t_eval
for k, n, s in zip(ks, n_nodes, secs):
    if s < 60:
        human = f"{s:.2f} с"
    elif s < 86400:
        human = f"{s / 3600:.1f} ч"
    elif s < 86400 * 365:
        human = f"{s / 86400:.0f} сут"
    else:
        human = f"{style.fmt(s / 86400 / 365, 0)} лет"
    print(f"параметров {k}: узлов 1e{2 * k:<3d} время ≈ {human}")

fig, ax = style.figure(size=(8, 3.8))
ax.plot(ks, secs, color=style.C1, marker="o")
ax.set_yscale("log")
for v, lab in [(60, "минута"), (86400, "сутки"), (86400 * 365, "год"), (86400 * 365 * 1000, "1 000 лет")]:
    ax.axhline(v, color=style.GREY, lw=1, ls="--")
    style.label(ax, 0.85, v * 1.6, lab, color=style.INK2, va="bottom")
ax.plot(2, secs[1], marker="o", ms=11, mfc="none", mec=style.C2, mew=2)
style.label(ax, 2.2, secs[1] / 6, "наша прямая", color=style.INK)
ax.set_xlim(0.8, 8.3)
ax.set_xticks(ks)
ax.set_xlabel("число параметров модели")
ax.set_ylabel("время перебора, с (лог. шкала)")
style.title(ax, "Цена перебора по сетке из 100 значений на параметр",
            f"одна оценка потерь ≈ {style.fmt(t_eval * 1e6, 1)} мкс на 40 бронях; время на этом компьютере")
style.save(fig, IMG / "n2_cost.png")

# %% [markdown]
# Уже на пяти параметрах перебор занимает годы, а у самой маленькой нейросети из Н6
# параметров десятки. Нужен способ не перебирать рельеф, а **спускаться** по нему,
# используя наклон в текущей точке. Это градиентный спуск — урок Н3.
#
# ## 6. Ответ продакту
#
# Наименьшие квадраты дают наклон и сдвиг, а корень из средней квадратичной ошибки
# (RMSE) — типичный промах прогноза в рублях.

# %%
rmse = np.sqrt(L_best / N)
print(f"Билет дешевеет на {-w_best * 1000:.0f} ₽ за каждую неделю ранней покупки")
print(f"Цена в день вылета по модели: {b_best * 1000:.0f} ₽; за 4 недели: {line(theta_best)(4.0) * 1000:.0f} ₽")
print(f"Типичный промах прогноза (RMSE): {rmse * 1000:.0f} ₽")

# Данные для виджета урока (те же 40 броней)
print("\nДля виджета: days =", days.tolist())
print("Для виджета: price =", [int(round(v * 1000)) for v in ys])

# %% [markdown]
# ## Задания
#
# 1. Замените квадратичную ошибку на сумму модулей отклонений. Где теперь минимум? Как
#    изменился рельеф?
# 2. Добавьте в данные одну бронь-выброс: 1 неделя до вылета, цена 45 тыс. ₽. Насколько
#    сдвинулась лучшая прямая по L2 и по сумме модулей?
# 3. Перемерьте глубину в днях (x = days) и нарисуйте рельеф заново. Как изменились
#    наклон, сдвиг и форма оврага?
# 4. Перебор по сетке с шагом 0,01 потребовал полмиллиона оценок. Придумайте, как найти
#    минимум с той же точностью за несколько тысяч оценок, — не заглядывая в Н3.
