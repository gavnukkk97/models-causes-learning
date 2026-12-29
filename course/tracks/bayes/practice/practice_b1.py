"""Практика Б1. Сад расходящихся данных: байес подсчётом путей.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b1.py
Рисунки сохраняются в course/tracks/bayes/images/.
"""

# %% [markdown]
# # Б1. Сад расходящихся данных
#
# «Чемодан» запустил новое предложение — «Ереван на выходные». Первые пользователи
# открывают карточку тура, кто-то бронирует. Какова конверсия из просмотра в бронь и
# окупится ли предложение? Порог окупаемости — **15%**.
#
# В этой практике мы:
# 1. посчитаем пути для пяти «миров» руками;
# 2. перейдём к сетке и получим апостериор;
# 3. посмотрим, как он обновляется с каждым пользователем;
# 4. сравним априоры и ответим на вопрос бизнеса: какова вероятность, что конверсия выше 15%.

# %%
import sys
from pathlib import Path


def find_root() -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parents[4]
    here = Path.cwd()
    return next((p for p in [here, *here.parents] if (p / "course" / "lib").is_dir()), here)


ROOT = find_root()
sys.path.insert(0, str(ROOT / "course"))
IMG = ROOT / "course" / "tracks" / "bayes" / "images"

import numpy as np
from scipy import stats

from lib import style
from lib.bayes import grid_posterior, hpdi, sample_grid

style.setup()

# %% [markdown]
# ## 1. Подсчёт путей: пять миров
#
# Представим, что за предложением стоит «мешок» из четырёх типичных посетителей, и каждый
# либо бронирует (Б), либо нет (Н). Тогда возможны пять миров: в мешке 0, 1, 2, 3 или 4
# бронирующих, то есть конверсия 0%, 25%, 50%, 75% или 100%.
#
# Мы увидели трёх посетителей подряд: **Б, Н, Б**. Сколькими способами это могло случиться
# в каждом мире? Если бронирующих в мешке k, то первое Б можно получить k способами,
# Н — (4 − k) способами, второе Б — снова k способами.

# %%
worlds = np.arange(5)            # число бронирующих из 4
conv = worlds / 4
ways_3 = worlds * (4 - worlds) * worlds
print("Миры (конверсия):", [f"{c:.0%}" for c in conv])
print("Путей для Б, Н, Б:", ways_3.tolist())

# Четвёртый посетитель тоже забронировал: каждый путь ветвится ещё k способами
ways_4 = ways_3 * worlds
print("Путей после ещё одного Б:", ways_4.tolist())
print("Правдоподобность миров:", np.round(ways_4 / ways_4.sum(), 3).tolist())

# %%
fig, ax = style.figure(size=(8, 3.8))
x = np.arange(5)
ax.bar(x - 0.19, ways_3, width=0.36, color=style.GREY, label="после Б, Н, Б")
ax.bar(x + 0.19, ways_4, width=0.36, color=style.C1, label="после ещё одного Б")
for xi, a, b in zip(x, ways_3, ways_4):
    if a:
        style.label(ax, xi - 0.19, a + 0.7, str(a), ha="center", va="bottom", color=style.INK2)
    if b:
        style.label(ax, xi + 0.19, b + 0.7, str(b), ha="center", va="bottom")
ax.set_xticks(x, [f"{c:.0%}" for c in conv])
ax.set_xlabel("мир: доля бронирующих в мешке")
ax.set_ylabel("число путей")
ax.set_ylim(0, 31)
ax.legend(loc="upper left")
style.title(ax, "Сколькими путями могли получиться данные в каждом мире",
            "мешок из 4 посетителей; данные: Б, Н, Б и затем ещё Б")
style.save(fig, IMG / "b1_paths.png")

# %% [markdown]
# Миры 0% и 100% исключены сразу: в них наши данные невозможны. Из оставшихся лучше всего
# объясняет данные мир 75% — у него больше всего путей. Это ещё не вывод «конверсия 75%»:
# у нас всего четыре наблюдения, и мир 50% тоже вполне правдоподобен.
#
# ## 2. От пяти миров к сетке
#
# Конверсия может быть любой от 0 до 1. Берём частую сетку значений p, для каждого
# считаем, насколько правдоподобны данные (биномиальное правдоподобие — это и есть
# число путей, нормированное на все возможные исходы), и умножаем на априор.

# %%
TRUE_P = 0.18          # истинная конверсия; в жизни её не знает никто
THRESHOLD = 0.15       # порог окупаемости предложения
r = np.random.default_rng(1)
visitors = r.random(500) < TRUE_P          # 500 будущих посетителей карточки
n20, k20 = 20, int(visitors[:20].sum())
print(f"Первые {n20} посетителей: броней {k20} ({k20 / n20:.0%})")

grid = np.linspace(0, 1, 1001)
flat = np.zeros_like(grid)                                     # равномерный априор (лог-шкала)
post_flat = grid_posterior(grid, flat, stats.binom.logpmf(k20, n20, grid))

samples = sample_grid(grid, post_flat, 20_000, seed=2)
lo, hi = hpdi(samples, 0.89)
p_above = post_flat[grid > THRESHOLD].sum()
print(f"Апостериор (равномерный априор): среднее {samples.mean():.3f}, 89% HPDI [{lo:.3f}; {hi:.3f}]")
print(f"P(конверсия > {THRESHOLD:.0%}) = {p_above:.2f}")

# %%
fig, axes = style.figure(1, 3, size=(10, 3.4), sharey=False)
for ax, n_pts in zip(axes, [5, 20, 100]):
    g = np.linspace(0, 1, n_pts)
    w = grid_posterior(g, np.zeros_like(g), stats.binom.logpmf(k20, n20, g))
    ax.plot(g, w, color=style.C1, marker="o" if n_pts <= 20 else None, markersize=5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("конверсия p")
    ax.set_title(f"сетка из {n_pts} точек", fontsize=11)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].set_ylabel("вероятность точки сетки")
fig.suptitle(f"Апостериор на сетках разной частоты: {k20} броней из {n20}", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.save(fig, IMG / "b1_grid.png")

# %% [markdown]
# Пять точек дают грубый ответ, двадцать — уже узнаваемую форму, сто — гладкую кривую.
# Сетка работает, пока параметров один-два: при десяти параметрах и 100 точках на каждый
# узлов будет 10^20. Поэтому дальше в треке будут квадратичная аппроксимация (Б3) и MCMC (Б6).
#
# ## 3. Обновление: каждый посетитель — новый апостериор

# %%
steps = [0, 1, 2, 5, 10, 20]
fig, axes = style.figure(2, 3, size=(10, 5.4), sharex=True)
prev = None
for ax, n in zip(axes.flat, steps):
    k = int(visitors[:n].sum())
    dens = stats.beta.pdf(grid, 1 + k, 1 + n - k)     # равномерный априор: апостериор Beta(1+k, 1+n−k)
    if prev is not None:
        ax.plot(grid, prev, color=style.GREY, lw=1.5, ls="--")
    ax.fill_between(grid, dens, color=style.C1, alpha=0.18, lw=0)
    ax.plot(grid, dens, color=style.C1)
    ax.axvline(TRUE_P, color=style.TRUTH, lw=1, ls=":")
    ax.set_title(f"n = {n}, броней {k}", fontsize=11)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    prev = dens
for ax in axes[1]:
    ax.set_xlabel("конверсия p")
fig.suptitle("Апостериор после каждого нового посетителя", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Пунктир — апостериор на предыдущем шаге, точечная линия — истинная конверсия 18% (известна только в симуляции).")
style.save(fig, IMG / "b1_updating.png")

# %% [markdown]
# Вчерашний апостериор — сегодняшний априор. Неважно, обновлять по одному посетителю
# или сразу по двадцати: ответ будет тем же.

# %%
# Проверка: последовательное обновление совпадает с обновлением сразу по всем данным
post_seq = np.ones_like(grid) / len(grid)
for v in visitors[:20]:
    post_seq = grid_posterior(grid, np.log(post_seq + 1e-300), stats.binom.logpmf(int(v), 1, grid))
print("Максимальное расхождение последовательного и разового обновления:",
      f"{np.abs(post_seq - post_flat).max():.1e}")

# %% [markdown]
# ## 4. Априор: что мы знали до данных
#
# У «Чемодана» уже были новые предложения: их конверсия в бронь обычно 5–30%, в среднем
# около 15%. Это знание можно выразить априором Beta(3, 15). Сравним его с равномерным
# априором и с «оптимистом» Beta(6, 6), который верит в конверсию около 50%.

# %%
priors = {
    "равномерный Beta(1, 1)": (1, 1, style.GREY),
    "по истории Beta(3, 15)": (3, 15, style.C1),
    "оптимист Beta(6, 6)": (6, 6, style.C2),
}
fig, axes = style.figure(1, 2, size=(10, 3.8))
rows = []
for ax, n in zip(axes, [20, 500]):
    k = int(visitors[:n].sum())
    for name, (a, b, c) in priors.items():
        post = stats.beta(a + k, b + n - k)
        ax.plot(grid, post.pdf(grid), color=c, label=name)
        rows.append((n, k, name, post.mean(), post.sf(THRESHOLD)))
    ax.axvline(TRUE_P, color=style.TRUTH, lw=1, ls=":")
    ax.set_xlim(0, 0.7 if n == 20 else 0.4)
    ax.set_yticks([])
    ax.set_xlabel("конверсия p")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title(f"{n} посетителей, {k} броней", fontsize=11)
axes[0].legend(loc="upper right")
fig.suptitle("Апостериор при трёх разных априорах", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Точечная линия — истинная конверсия 18% (известна только в симуляции).")
style.save(fig, IMG / "b1_priors.png")

print("\n n   броней  априор                    среднее  P(p > 15%)")
for n, k, name, m, pa in rows:
    print(f"{n:4d} {k:6d}   {name:<25} {m:6.3f}   {pa:6.2f}")

# %% [markdown]
# На 20 посетителях априор заметно влияет на ответ: «оптимист» тянет оценку вверх.
# На 500 посетителях все три апостериора почти совпадают — данные перевешивают.
# Отсюда правило: априор важен на малых данных, и именно там его надо обосновывать.
#
# ## 5. Ответ бизнесу: вероятность окупаемости

# %%
k = k20
post = stats.beta(3 + k, 15 + n20 - k)
p_ok = post.sf(THRESHOLD)
fig, ax = style.figure(size=(8, 3.8))
dens = post.pdf(grid)
ax.plot(grid, dens, color=style.C1)
mask = grid >= THRESHOLD
ax.fill_between(grid[mask], dens[mask], color=style.C1, alpha=0.25, lw=0)
ax.fill_between(grid[~mask], dens[~mask], color=style.GREY, alpha=0.25, lw=0)
ax.axvline(THRESHOLD, color=style.INK2, lw=1.2, ls="--")
style.label(ax, THRESHOLD + 0.01, dens.max() * 0.95, f"порог окупаемости {THRESHOLD:.0%}", color=style.INK2, va="top")
style.label(ax, 0.27, dens.max() * 0.45, f"P(конверсия > 15%) = {style.fmt(p_ok)}", fontsize=11, weight="bold")
ax.set_xlim(0, 0.6)
ax.set_yticks([])
ax.set_xlabel("конверсия p")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
style.title(ax, "Апостериор конверсии и порог окупаемости",
            f"априор по истории Beta(3, 15); данные: броней {k} из {n20} посетителей")
style.save(fig, IMG / "b1_threshold.png")
print(f"\nP(конверсия > 15%) при историческом априоре: {p_ok:.2f}")
lo_h, hi_h = hpdi(post.rvs(200_000, random_state=3), 0.89)
print(f"89% HPDI при историческом априоре: [{lo_h:.3f}; {hi_h:.3f}]")

# %% [markdown]
# Сколько посетителей понадобилось в этой симуляции, чтобы вероятность окупаемости
# впервые превысила 0,9?

# %%
for n in range(n20, len(visitors) + 1):
    kn = int(visitors[:n].sum())
    if stats.beta(3 + kn, 15 + n - kn).sf(THRESHOLD) > 0.9:
        print(f"P(p > 15%) впервые > 0,9 на посетителе №{n} (броней {kn})")
        break

# %% [markdown]
# ## Задания
#
# 1. Повторите подсчёт путей для данных Б, Б, Н, Н. Какой мир теперь лидирует?
# 2. Замените seed в `np.random.default_rng(1)` и посмотрите, как меняется P(p > 15%) на
#    20 посетителях. Насколько ответ зависит от того, кто пришёл первым?
# 3. Повторите поиск «первого посетителя, после которого P(p > 15%) > 0,9» для плоского
#    априора и для «оптимиста». Кому понадобилось меньше посетителей и почему это плохая новость?
# 4. Подберите априор, при котором ответ на 20 посетителях будет «окупится почти наверняка».
#    Как бы вы защищали такой априор перед руководителем?
