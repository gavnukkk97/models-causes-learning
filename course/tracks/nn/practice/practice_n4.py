"""Практика Н4. Гиперпараметры, стандартизация и мини-пакеты.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n4.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н4. Гиперпараметры и мини-пакеты
#
# В Н3 спуск по 40 броням сошёлся за пару сотен итераций. В жизни броней сотни тысяч,
# признаки измерены в разных единицах, а каждый шаг по всем данным дорог. В этой практике:
# 1. разделим параметры и гиперпараметры и посмотрим, как шаг и число итераций работают вместе;
# 2. увидим, почему без стандартизации признаков спуск ползёт, и вылечим это;
# 3. перейдём к плоскости — модели с двумя признаками;
# 4. заменим полный градиент мини-пакетами и разберёмся с шумом, эпохами и размером пакета.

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
from matplotlib.colors import LogNorm

from lib import style, world

style.setup()

# %% [markdown]
# ## 1. Параметры и гиперпараметры
#
# **Параметры** (w, b) подбирает само обучение. **Гиперпараметры** — настройки обучения,
# которые задаёт человек: шаг α, число итераций, размер пакета, способ масштабирования
# признаков, точка старта. Возьмём 40 броней из Н2–Н3 и прогоним спуск на сетке
# «шаг × число итераций».

# %%
W_TRUE, B_TRUE, SIGMA = -0.65, 18.5, 1.3
r = world.rng(3)
days40 = r.integers(1, 57, 40)
weeks40 = days40 / 7
ys40 = np.round(B_TRUE + W_TRUE * weeks40 + r.normal(0, SIGMA, 40), 2)


def mse(x, y, w, b):
    return np.mean((y - w * x - b) ** 2)


def gd(x, y, lr, n_iter, theta0=(0.0, 0.0), target=None):
    """Полный градиентный спуск для прямой; возвращает траекторию и потери по итерациям.
    target — остановиться, как только потери опустились ниже этого уровня."""
    w, b = theta0
    path, losses = [(w, b)], [mse(x, y, w, b)]
    for _ in range(n_iter):
        err = y - w * x - b
        w, b = w + lr * 2 * np.mean(err * x), b + lr * 2 * np.mean(err)
        if not (np.isfinite(w) and abs(w) < 1e8):
            break
        path.append((w, b))
        losses.append(mse(x, y, w, b))
        if target is not None and losses[-1] < target:
            break
    return np.array(path), np.array(losses)


L40 = mse(weeks40, ys40, *np.polyfit(weeks40, ys40, 1))
lrs = np.array([0.002, 0.003, 0.005, 0.008, 0.012, 0.02, 0.03, 0.04, 0.045, 0.048, 0.05, 0.06])
iters = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
grid = np.full((len(lrs), len(iters)), np.nan)
for i, lr in enumerate(lrs):
    _, ls = gd(weeks40, ys40, lr, max(iters))
    for j, n in enumerate(iters):
        if n < len(ls) and ls[n] < ls[0]:
            grid[i, j] = ls[n] - L40
ok = grid < 0.01 * L40
print("Ячеек «шаг × итерации», где спуск подошёл к минимуму на 1%:", int(ok.sum()), "из", grid.size)
print("Расходится при α ≥", np.round(lrs[np.isnan(grid[:, -1])].min(), 4))
for i, lr in enumerate(lrs):
    first = next((iters[j] for j in range(len(iters)) if ok[i, j]), None)
    verdict = first if first else ("не дошёл за 5000" if not np.isnan(grid[i, -1]) else "расходится")
    print(f"α = {lr:.3f}: первое число итераций из сетки, где до минимума меньше 1%, — {verdict}")

# %%
fig, ax = style.figure(size=(8, 4.6))
im = ax.imshow(np.clip(grid, 1e-4, None), cmap=style.SEQ.reversed(), aspect="auto",
               norm=LogNorm(vmin=1e-4, vmax=1e2), origin="lower")
for i in range(len(lrs)):
    for j in range(len(iters)):
        if np.isnan(grid[i, j]):
            ax.text(j, i, "∞", ha="center", va="center", color=style.C2, fontsize=11, weight="bold")
        elif ok[i, j]:
            ax.text(j, i, "✓", ha="center", va="center", color="white", fontsize=10)
ax.set_xticks(range(len(iters)), [str(n) for n in iters])
ax.set_yticks(range(len(lrs)), [style.fmt(v, 3) for v in lrs])
ax.set_xlabel("число итераций")
ax.set_ylabel("шаг обучения α")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("MSE − минимум", color=style.INK2)
style.title(ax, "Два гиперпараметра вместе: шаг обучения и число итераций",
            "40 броней, старт (0, 0); ✓ — до минимума меньше 1%, ∞ — спуск расходится")
style.save(fig, IMG / "n4_hyper_grid.png")

# %% [markdown]
# Маленький шаг можно компенсировать числом итераций — но только до предела: правее
# 0,048 спуск расходится при любом числе итераций. Гиперпараметры подбирают вместе, а не
# по одному.
#
# ## 2. Стандартизация признака
#
# Одна и та же зависимость, три способа измерить глубину бронирования: в днях, в неделях
# и в **стандартизованном** виде z = (x − среднее) / стандартное отклонение. Для честного
# сравнения в каждом случае берём шаг в половину предельного (Н3: предел = 2 / наибольшая
# кривизна).

# %%
def curvature(x):
    """Собственные числа матрицы вторых производных MSE по (w, b)."""
    H = 2 * np.array([[np.mean(x * x), np.mean(x)], [np.mean(x), 1.0]])
    return np.linalg.eigvalsh(H)


mu_w, sd_w = weeks40.mean(), weeks40.std()
scales = {
    "дни": days40.astype(float),
    "недели": weeks40,
    "стандартизованный": (weeks40 - mu_w) / sd_w,
}
scale_runs = {}
print(f"{'признак':<18}{'кривизна max':>13}{'min':>8}{'вытянутость':>13}{'предел α':>10}{'итераций до 1%':>16}")
for name, x in scales.items():
    lam = curvature(x)
    lr = 0.5 * 2 / lam.max()
    w_opt, b_opt = np.polyfit(x, ys40, 1)
    L_opt = mse(x, ys40, w_opt, b_opt)
    path, ls = gd(x, ys40, lr, 100_000, target=1.01 * L_opt)
    hit = len(ls) - 1
    scale_runs[name] = dict(x=x, lr=lr, opt=(w_opt, b_opt), L=L_opt, hit=hit)
    print(f"{name:<18}{lam.max():13.2f}{lam.min():8.3f}{lam.max() / lam.min():13.0f}{2 / lam.max():10.4f}{hit:16d}")

w_z, b_z = scale_runs["стандартизованный"]["opt"]
print(f"\nСтандартизованный признак: w_z = {w_z:.4f}, b_z = {b_z:.4f}")
print(f"Обратно в недели: w = w_z / sd = {w_z / sd_w:.4f}, b = b_z − w_z · mean / sd = {b_z - w_z * mu_w / sd_w:.4f}")
print(f"Обратно в дни:    w = {w_z / sd_w / 7:.4f} тыс. ₽ за день")

# %%
fig, axes = style.figure(1, 3, size=(11, 4.3))
R = 3.0
for ax, (name, run) in zip(axes, scale_runs.items()):
    x = run["x"]
    w0, b0 = run["opt"]
    Wg, Bg = np.meshgrid(np.linspace(w0 - R, w0 + R, 241), np.linspace(b0 - R, b0 + R, 241))
    Lg = np.mean((ys40 - (Wg[..., None] * x + Bg[..., None])) ** 2, axis=-1)
    lv = run["L"] * np.array([1.05, 1.3, 2, 4, 8, 16, 32, 64, 128])
    lv = lv[lv < Lg.max()]
    ax.contourf(Wg, Bg, Lg, levels=np.r_[Lg.min(), lv, Lg.max()], cmap=style.SEQ.reversed(), alpha=0.8)
    ax.contour(Wg, Bg, Lg, levels=lv, colors=style.SURFACE, linewidths=0.6)
    start = (w0 - 2.2, b0 - 2.2)
    path, _ = gd(x, ys40, run["lr"], 100, theta0=start)
    ax.plot(path[:, 0], path[:, 1], "-", color=style.C2, lw=1.6)
    ax.plot(path[:, 0], path[:, 1], "o", color=style.C2, ms=2.5)
    ax.plot(*start, "s", color=style.INK, ms=6)
    ax.plot(w0, b0, "*", color=style.C2, mec="white", ms=13)
    ax.set_aspect("equal")
    ax.set_xlim(w0 - R, w0 + R)
    ax.set_ylim(b0 - R, b0 + R)
    ax.grid(False)
    ax.set_title(f"{name}: до 1% за {style.fmt(run['hit'], 0)} итер.", fontsize=11)
    ax.set_xlabel("наклон w")
axes[0].set_ylabel("сдвиг b")
fig.suptitle("Рельеф потерь при трёх масштабах признака: одинаковый масштаб осей", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Окно ±3 по каждому параметру вокруг минимума; 100 итераций спуска с шагом в половину предельного. "
                "Квадрат — старт, звезда — минимум. 40 синтетических броней.")
style.save(fig, IMG / "n4_scales.png")

# %% [markdown]
# В днях рельеф — почти отрезок: кривизна вдоль одной оси в тысячи раз больше, чем вдоль
# другой. Шаг ограничен крутой стенкой, а двигаться приходится по пологому дну — отсюда
# тысячи итераций. После стандартизации рельеф — круглая чаша, и градиент смотрит прямо
# на минимум.
#
# ## 3. Две переменные: плоскость
#
# Добавим второй признак — есть ли в маршруте пересадка (0 или 1). Модель — плоскость:
# цена = w₁ · дни + w₂ · пересадка + b. Параметры — вектор весов и сдвиг; прогноз для всех
# броней — `X @ w + b`, расширение из Н1.

# %%
def plane(theta):
    """Модель: θ = (w, b), w — вектор весов признаков → функция X ↦ X @ w + b."""
    w, b = theta
    return lambda X: X @ w + b


r = world.rng(5)
n_pl = 2000
d_pl = r.integers(1, 57, n_pl)
transfer = (r.random(n_pl) < 0.35).astype(float)
y_pl = 19.6 - 0.09 * d_pl - 2.0 * transfer + r.normal(0, SIGMA, n_pl)     # истина: −90 ₽ за день, −2 000 ₽ за пересадку
X_raw = np.column_stack([d_pl, transfer])
X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)                  # (2000, 2) − (2,) → расширение по строкам


def gd_plane(X, y, lr, n_iter, target=-1.0):
    """Спуск для плоскости; останавливается, когда потери ниже target. Возвращает θ и число итераций."""
    w, b = np.zeros(X.shape[1]), 0.0
    for k in range(n_iter):
        err = y - plane((w, b))(X)
        if np.mean(err ** 2) < target:
            return (w, b), k
        w = w + lr * 2 * X.T @ err / len(y)
        b = b + lr * 2 * np.mean(err)
    return (w, b), n_iter


print(f"{'признаки':<18}{'вытянутость':>12}{'предел α':>10}{'итераций до 1%':>16}")
plane_res = {}
for name, X in [("как есть", X_raw), ("стандартизованные", X_std)]:
    A = np.column_stack([X, np.ones(n_pl)])
    lam = np.linalg.eigvalsh(2 * A.T @ A / n_pl)
    coef = np.linalg.lstsq(A, y_pl, rcond=None)[0]
    L_opt = np.mean((y_pl - A @ coef) ** 2)
    lr = 0.5 * 2 / lam.max()
    _, hit = gd_plane(X, y_pl, lr, 200_000, target=1.01 * L_opt)
    plane_res[name] = lr
    print(f"{name:<18}{lam.max() / lam.min():12.0f}{2 / lam.max():10.4f}{hit:16d}")
(w_s, b_s), _ = gd_plane(X_std, y_pl, plane_res["стандартизованные"], 300)
w_back = w_s / X_raw.std(axis=0)
print("Веса в исходных единицах: за день", np.round(w_back[0] * 1000), "₽; пересадка", np.round(w_back[1] * 1000), "₽")

# %% [markdown]
# У признаков в разных единицах — дни до 56 и флаг 0/1 — один общий шаг обучения не
# подходит: для дней он слишком велик, для пересадки слишком мал. Стандартизация приводит
# все признаки к одному масштабу, и один шаг годится всем.
#
# ## 4. Мини-пакеты и стохастический градиентный спуск
#
# Теперь данных много: 100 000 броней. Полный градиент на каждом шаге проходит по всем
# строкам. Идея мини-пакетов: на каждом шаге брать случайные B строк и считать градиент
# только по ним. Такой градиент — шумная, но несмещённая оценка полного.
#
# **Эпоха** — один проход по всем данным: данные перемешиваются и режутся на пакеты по B
# строк. За эпоху делается n / B шагов.

# %%
N_BIG = 100_000
r = world.rng(4)
days_big = r.integers(1, 57, N_BIG)
x_big = days_big / 7
y_big = B_TRUE + W_TRUE * x_big + r.normal(0, SIGMA, N_BIG)
mu_b, sd_b = x_big.mean(), x_big.std()
z_big = (x_big - mu_b) / sd_b                                   # стандартизованный признак

w_opt_big, b_opt_big = np.polyfit(z_big, y_big, 1)
L_big = mse(z_big, y_big, w_opt_big, b_opt_big)
# MSE по всем данным через средние — чтобы не проходить 100 000 строк на каждой проверке
Ez, Ezz, Ey, Eyy, Ezy = z_big.mean(), np.mean(z_big ** 2), y_big.mean(), np.mean(y_big ** 2), np.mean(z_big * y_big)


def full_mse(w, b):
    return Eyy - 2 * w * Ezy - 2 * b * Ey + w * w * Ezz + 2 * w * b * Ez + b * b


print(f"Минимум на 100 000 бронях: w_z = {w_opt_big:.4f}, b = {b_opt_big:.4f}, MSE = {L_big:.4f}")


def sgd(B, lr, epochs, seed=0, theta0=(2.0, 8.0), checkpoints=None, record_batch_loss=False, max_steps=None):
    """Мини-пакетный спуск. Возвращает траекторию θ по шагам и (по желанию) потери пакета."""
    rr = np.random.default_rng(seed)
    w, b = theta0
    path, batch_losses, ckpt = [(w, b)], [], {}
    seen = 0
    for _ in range(epochs):
        idx = rr.permutation(N_BIG)
        for s in range(0, N_BIG, B):
            j = idx[s:s + B]
            zz, yy = z_big[j], y_big[j]
            err = yy - w * zz - b
            if record_batch_loss:
                batch_losses.append(np.mean(err ** 2))
            w, b = w + lr * 2 * np.mean(err * zz), b + lr * 2 * np.mean(err)
            seen += len(j)
            path.append((w, b))
            if checkpoints is not None:
                ckpt[seen] = full_mse(w, b) - L_big
            if max_steps and len(path) > max_steps:
                return np.array(path), np.array(batch_losses), ckpt
    return np.array(path), np.array(batch_losses), ckpt


# %% [markdown]
# ### Почему кривая потерь «дрожит»
#
# В логах обучения обычно печатают потери **на текущем пакете**. Они скачут от шага к шагу
# даже тогда, когда модель уже обучена: каждый пакет — свои 32 брони со своим шумом.

# %%
LR = 0.05
path32, bl32, _ = sgd(32, LR, 1, seed=1, record_batch_loss=True, max_steps=400)
full32 = np.array([full_mse(w, b) for w, b in path32[1:]])
tail = slice(200, 400)
print(f"B = 32, шаги 200–400: потери пакета от {bl32[tail].min():.2f} до {bl32[tail].max():.2f}, "
      f"потери по всем данным от {full32[tail].min():.3f} до {full32[tail].max():.3f} (минимум {L_big:.3f})")

fig, ax = style.figure(size=(8, 3.9))
steps = np.arange(1, len(bl32) + 1)
ax.plot(steps, bl32, color=style.GREY, lw=1)
ax.plot(steps, full32, color=style.C1, lw=2.2)
ax.axhline(L_big, color=style.TRUTH, lw=1, ls=":")
style.label(ax, 405, bl32[-30:].mean() + 0.9, "потери на пакете\nиз 32 броней", va="bottom")
style.label(ax, 405, full32[-1] - 0.1, "потери по всем\n100 000 броням", va="top")
ax.set_yscale("log")
ax.set_xlim(0, 520)
ax.set_xlabel("шаг")
ax.set_ylabel("MSE (лог. шкала)")
style.title(ax, "Что печатается в логе обучения: потери пакета и потери по всем данным",
            f"мини-пакеты по 32, α = {style.fmt(LR, 2)}, стандартизованный признак; точечная — минимум")
style.save(fig, IMG / "n4_jitter.png")

# %% [markdown]
# ### Шум траектории и размер пакета
#
# Сделаем по 300 шагов с одним и тем же шагом обучения и тремя размерами пакета.

# %%
fig, axes = style.figure(1, 3, size=(11, 4.4), sharey=True)
Wg, Bg = np.meshgrid(np.linspace(-6, 4, 200), np.linspace(6.5, 18.5, 200))
Lg = full_mse(Wg, Bg)
lv = L_big * np.array([1.05, 1.3, 2, 4, 8, 16, 32])
lv = lv[lv < Lg.max()]
for ax, (B, c) in zip(axes, [(1, style.C2), (32, style.C1), (1024, style.C3)]):
    path, _, _ = sgd(B, LR, 10, seed=2, max_steps=300)
    ax.contourf(Wg, Bg, Lg, levels=np.r_[Lg.min(), lv, Lg.max()], cmap=style.SEQ.reversed(), alpha=0.7)
    ax.contour(Wg, Bg, Lg, levels=lv, colors=style.SURFACE, linewidths=0.6)
    ax.plot(path[:, 0], path[:, 1], "-", color=c, lw=1.1)
    ax.plot(*path[0], "s", color=style.INK, ms=6)
    ax.plot(w_opt_big, b_opt_big, "*", color=style.SURFACE, mec=style.INK, ms=12, zorder=5)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_title(f"пакет {B}: просмотрено {style.fmt(300 * B, 0)} броней", fontsize=11)
    ax.set_xlabel("наклон w (стандарт. признак)")
axes[0].set_ylabel("сдвиг b")
fig.suptitle(f"300 шагов мини-пакетного спуска при одном шаге обучения α = {style.fmt(LR, 2)}", x=0.01,
             ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Рельеф — потери по всем 100 000 броням. Квадрат — старт, звезда — минимум. Данные синтетические.")
style.save(fig, IMG / "n4_sgd_paths.png")

# %% [markdown]
# ### Скорость против шума: сравнение размеров пакета
#
# Слева — насколько потери выше минимума в зависимости от числа просмотренных примеров
# (бюджет — 3 эпохи, 300 000 примеров). Справа — разброс параметра w вокруг минимума,
# когда спуск уже пришёл: стартуем в минимуме и делаем 2 000 шагов.

# %%
BATCHES = [1, 32, 1024, N_BIG]
curves, table = {}, []
for B in BATCHES:
    t0 = time.perf_counter()
    sgd(B, LR, 1, seed=3)                                     # замер времени одной эпохи
    dt = time.perf_counter() - t0
    path, _, ck = sgd(B, LR, 3, seed=3, checkpoints=True)
    seen = np.array(list(ck.keys()))
    exc = np.array(list(ck.values()))
    curves[B] = (seen, exc)
    spe = int(np.ceil(N_BIG / B))
    tail = max(1, spe // 10)              # одна точка шумная: усредняем последние 10% шагов эпохи
    after1 = exc[spe - tail:spe].mean()
    after3 = exc[-tail:].mean()
    table.append((B, spe, dt, after1, after3))
print("MSE − минимум: среднее по последним 10% шагов эпохи")
print(f"{'пакет':>7}{'шагов/эпоха':>13}{'с на эпоху':>12}{'после 1 эп.':>14}{'после 3 эп.':>14}")
for B, spe, dt, a1, a3 in table:
    print(f"{B:7d}{spe:13d}{dt:12.3f}{a1:14.5f}{a3:14.5f}")

noise_B = [1, 4, 16, 64, 256, 1024]
noise_sd = []
for B in noise_B:
    path, _, _ = sgd(B, LR, 1000, seed=4, theta0=(w_opt_big, b_opt_big), max_steps=2000)
    noise_sd.append(path[500:, 0].std())
noise_sd = np.array(noise_sd)
print("\nРазброс w вокруг минимума (стандартное отклонение по шагам 500–2000):")
for B, s in zip(noise_B, noise_sd):
    print(f"  пакет {B:5d}: {s:.4f}")
print(f"Пакет в 4 раза больше → разброс меньше в {np.mean(noise_sd[:-1] / noise_sd[1:]):.2f} раза (ожидание: в 2)")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.1), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
names = {1: ("пакет 1", style.C2), 32: ("пакет 32", style.C1), 1024: ("пакет 1024", style.C3),
         N_BIG: ("весь набор", style.GREY)}
for B in BATCHES:
    seen, exc = curves[B]
    lab, c = names[B]
    # среднее внутри логарифмических корзин по числу примеров — так видно уровень, а не дрожь
    bins = np.digitize(seen, np.geomspace(1, 3.01e5, 45))
    xs_b = np.array([np.exp(np.log(seen[bins == k]).mean()) for k in np.unique(bins)])
    ys_b = np.array([exc[bins == k].mean() for k in np.unique(bins)])
    ax.plot(xs_b, ys_b, color=c, lw=2, marker="o" if B == N_BIG else None, ms=5)
    style.label(ax, 3.5e5, ys_b[-1], lab, va="center")
ax.axvline(N_BIG, color=style.INK2, lw=1, ls="--")
style.label(ax, N_BIG * 0.9, 2e2, "1 эпоха", ha="right", color=style.INK2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, 2.2e6)
ax.set_ylim(1e-5, 1e3)
ax.set_xlabel("просмотрено примеров (лог. шкала)")
ax.set_ylabel("MSE − минимум (лог. шкала)")
ax.set_title(f"скорость: 3 эпохи, α = {style.fmt(LR, 2)}", fontsize=11)
ax = axes[1]
ax.plot(noise_B, noise_sd, "o-", color=style.C1)
ref = noise_sd[0] / np.sqrt(np.array(noise_B, dtype=float))
ax.plot(noise_B, ref, color=style.GREY, ls="--", lw=1.2)
style.label(ax, 40, ref[3] * 2.2, "∝ 1 / √пакет", color=style.INK2)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(noise_B, [str(b) for b in noise_B])
ax.set_xlabel("размер пакета")
ax.set_ylabel("разброс w вокруг минимума")
ax.set_title("шум: стандартное отклонение w после схождения", fontsize=11)
fig.suptitle("Размер пакета: скорость против шума", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "100 000 синтетических броней, стандартизованный признак. Справа — 2 000 шагов из минимума, разброс по шагам 500–2 000.")
style.save(fig, IMG / "n4_batch_compare.png")

# %% [markdown]
# За одну эпоху полный градиент делает один шаг, а пакеты по 32 — 3 125 шагов. Маленький
# пакет быстрее приходит к минимуму, но потом «дрожит» вокруг него: шум убывает как
# 1 / √B. Большой пакет точнее, но на эпоху даёт мало шагов. На практике берут средние
# пакеты (32–512) и уменьшают шаг обучения к концу обучения — об этом в Н5.
#
# ## 5. Ответ: обученная модель в исходных единицах

# %%
path, _, _ = sgd(256, LR, 5, seed=5)
w_fin, b_fin = path[-1]
w_weeks = w_fin / sd_b
b_weeks = b_fin - w_fin * mu_b / sd_b
print(f"Пакеты по 256, 5 эпох: w_z = {w_fin:.4f}, b = {b_fin:.4f}")
print(f"В исходных единицах: {w_weeks * 1000:.0f} ₽ за неделю, {b_weeks * 1000:.0f} ₽ в день вылета "
      f"(истина симуляции: {W_TRUE * 1000:.0f} и {B_TRUE * 1000:.0f})")
print(f"RMSE: {np.sqrt(full_mse(w_fin, b_fin)) * 1000:.0f} ₽")

# %% [markdown]
# ## 6. Как это делают во фреймворке (необязательно)
#
# В PyTorch перемешивание и нарезку на пакеты делает `DataLoader`, шаг — `torch.optim.SGD`.
# Гиперпараметры те же: `batch_size`, `lr`, число эпох.

# %%
try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ds = TensorDataset(torch.tensor(z_big), torch.tensor(y_big))
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    theta_t = torch.tensor([2.0, 8.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([theta_t], lr=LR)
    for epoch in range(5):
        for zb, yb in loader:
            opt.zero_grad()
            loss_t = torch.mean((yb - theta_t[0] * zb - theta_t[1]) ** 2)
            loss_t.backward()
            opt.step()
    print("PyTorch:", theta_t.detach().numpy().round(4))
except ImportError:
    print("PyTorch не установлен — пропускаем.")

# %% [markdown]
# ## Задания
#
# 1. Повторите сравнение масштабов из раздела 2 с шагом в 0,9 предельного вместо 0,5.
#    Что стало с числом итераций для каждого масштаба и почему стандартизованный признак
#    теперь не сходится за один шаг?
# 2. Стандартизуйте признак по среднему и отклонению только первых 1 000 броней, а
#    обучайте на всех. Изменился ли ответ в рублях? Что это значит для модели в проде?
# 3. Для пакета 1 уменьшайте шаг обучения после каждой эпохи вдвое. Как изменились потери
#    после 3 эпох и разброс параметров?
# 4. Найдите размер пакета, при котором 3 эпохи обучаются быстрее всего по времени на
#    вашем компьютере. Почему это не пакет 1 и не весь набор?
