"""Практика Н3. Градиентный спуск.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n3.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н3. Градиентный спуск
#
# В Н2 мы нашли дно рельефа потерь перебором — полмиллиона оценок для двух параметров.
# Теперь научимся **спускаться**: в каждой точке смотреть, куда рельеф идёт вниз, и
# делать шаг туда.
#
# В этой практике мы:
# 1. попробуем «пробные шаги» и увидим, где они застревают;
# 2. от пробной разницы перейдём к производной и градиенту;
# 3. выведем градиент прямой руками и проверим его численно;
# 4. запустим градиентный спуск с разным шагом обучения: сходится, ползёт, улетает;
# 5. разберёмся, сколько итераций нужно и когда останавливаться.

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
IMG = ROOT / "course" / "tracks" / "nn" / "images"

import numpy as np

from lib import style, world

style.setup()

# %% [markdown]
# ## 1. Те же данные и модель, что в Н2
#
# 40 синтетических броней Москва — Сочи; истина симуляции: 18,5 тыс. ₽ в день вылета и
# −0,65 тыс. ₽ за каждую неделю до вылета. Единственное изменение — потери теперь
# **средние**: делим сумму квадратов на n (MSE). Минимум от этого не сдвигается, а шаг
# обучения перестаёт зависеть от числа броней.

# %%
W_TRUE, B_TRUE, SIGMA = -0.65, 18.5, 1.3
N = 40
r = world.rng(3)
days = r.integers(1, 57, N)
xs = days / 7                                                   # недель до вылета
ys = np.round(B_TRUE + W_TRUE * xs + r.normal(0, SIGMA, N), 2)  # цена, тыс. ₽


def line(theta):
    """Модель: θ = (w, b) → функция x ↦ w·x + b."""
    w, b = theta
    return lambda x: w * x + b


def mse_loss(model):
    """Потери: модель → (данные → (θ → средний квадрат отклонения))."""
    def on_data(xs, ys):
        def at(theta):
            pred = model(theta)(xs)
            assert pred.shape == ys.shape
            return np.mean((ys - pred) ** 2)
        return at
    return on_data


loss = mse_loss(line)(xs, ys)
theta_ols = np.array(np.polyfit(xs, ys, 1))                    # контрольный ответ
L_min = loss(theta_ols)
print(f"Минимум (наименьшие квадраты): w = {theta_ols[0]:.3f}, b = {theta_ols[1]:.3f}, MSE = {L_min:.4f}")

# %% [markdown]
# ## 2. Пробные шаги: «туда, где потери меньше»
#
# Самая простая идея спуска: стоя в точке θ, попробовать сдвинуть каждый параметр на
# ±δ и перейти туда, где потери меньше. Повторять, пока хоть один пробный шаг помогает.

# %%
def trial_steps(loss, theta, delta=0.05, max_iter=10_000):
    theta = np.array(theta, dtype=float)
    L, n_eval, path = loss(theta), 1, [theta.copy()]
    for _ in range(max_iter):
        best = None
        for k in range(len(theta)):
            for sign in (+1, -1):
                cand = theta.copy()
                cand[k] += sign * delta
                Lc = loss(cand)
                n_eval += 1
                if Lc < L and (best is None or Lc < best[0]):
                    best = (Lc, cand)
        if best is None:
            break
        L, theta = best
        path.append(theta.copy())
    return theta, L, n_eval, np.array(path)


theta_start = np.array([-0.3, 17.0])                            # прямая «на глаз» из Н2
th_trial, L_trial, n_trial, path_trial = trial_steps(loss, theta_start)
print(f"Пробные шаги: {len(path_trial) - 1} шагов, {n_trial} оценок потерь")
print(f"Остановились в w = {th_trial[0]:.2f}, b = {th_trial[1]:.2f}; MSE = {L_trial:.4f} "
      f"(лишнее к минимуму {L_trial - L_min:.4f})")

# %% [markdown]
# Пробные шаги застряли, не дойдя до минимума: дно рельефа — узкий диагональный овраг,
# и любой шаг **по одному** параметру выводит на его стенку. Нужно знать не только
# «лучше или хуже» по каждой оси, но и **насколько** круто, — чтобы шагать по диагонали.
#
# ## 3. От пробной разницы к производной
#
# Насколько круто рельеф идёт по w? Сдвинем w на δ и поделим прирост потерь на δ.
# Чем меньше δ, тем точнее это отношение описывает наклон **в самой точке**. Предел при
# δ → 0 — производная.

# %%
def slope_w(theta, delta):
    return (loss(theta + np.array([delta, 0.0])) - loss(theta)) / delta


print(f"{'δ':>8}  (L(w + δ) − L(w)) / δ")
for delta in [1, 0.1, 0.01, 0.001, 1e-6]:
    print(f"{delta:8g}  {slope_w(theta_start, delta):10.4f}")


# Аналитическая производная (выведена в тексте урока)
def gradient(theta):
    """∇L для прямой и средней квадратичной ошибки: (∂L/∂w, ∂L/∂b)."""
    w, b = theta
    err = ys - (w * xs + b)
    return np.array([-2 * np.mean(err * xs), -2 * np.mean(err)])


g0 = gradient(theta_start)
print(f"Производная по w по формуле: {g0[0]:.4f}; по b: {g0[1]:.4f}")

# %%
fig, ax = style.figure(size=(8, 4.2))
wv = np.linspace(-1.4, 1.2, 300)
Lw = np.array([loss(np.array([w, theta_start[1]])) for w in wv])
ax.plot(wv, Lw, color=style.INK2, lw=1.8)
w0, L0 = theta_start[0], loss(theta_start)
for delta, c in [(0.6, style.GREY), (0.3, style.C2)]:
    s = slope_w(theta_start, delta)
    w1, L1 = w0 + delta, loss(theta_start + np.array([delta, 0.0]))
    ax.plot([w0 - 0.08, w1 + 0.12], [L0 - 0.08 * s, L1 + 0.12 * s], color=c, lw=1.5)
    ax.plot([w1], [L1], "o", color=c, ms=6)
    style.label(ax, w1 + 0.08, L1 - 0.2, f"δ = {style.fmt(delta, 1)}: наклон секущей {style.fmt(s, 2)}", va="top")
ax.plot([w0 - 0.5, w0 + 0.5], [L0 - 0.5 * g0[0], L0 + 0.5 * g0[0]], color=style.C1, lw=2.2)
ax.plot([w0], [L0], "o", color=style.C1, ms=8, zorder=5)
style.label(ax, -1.38, 0.55, f"касательная (δ → 0): производная {style.fmt(g0[0], 2)}", ha="left")
ax.set_xlim(-1.4, 1.2)
ax.set_ylim(0, 14)
ax.set_xlabel("наклон прямой w (b = 17 зафиксирован)")
ax.set_ylabel("MSE")
style.title(ax, "От пробной разницы к производной: секущие и касательная",
            "срез рельефа по w в точке «на глаз» (w = −0,3, b = 17)")
style.save(fig, IMG / "n3_secant.png")

# %% [markdown]
# ## 4. Градиент и его проверка
#
# С двумя параметрами производных две: по w и по b. Вектор из них — **градиент** ∇L.
# Он показывает направление, в котором потери растут быстрее всего; значит, −∇L —
# направление наискорейшего спуска.
#
# Аналитическую формулу легко ошибиться вывести, поэтому её всегда проверяют
# **численным градиентом** — центральной разностью по каждому параметру.

# %%
def numerical_gradient(f, theta, eps=1e-6):
    """Численный градиент: центральная разность по каждому параметру."""
    g = np.zeros_like(theta, dtype=float)
    for k in range(len(theta)):
        e = np.zeros_like(theta, dtype=float)
        e[k] = eps
        g[k] = (f(theta + e) - f(theta - e)) / (2 * eps)
    return g


check_points = {"нули": np.zeros(2), "на глаз": theta_start, "минимум": theta_ols, "далеко": np.array([2.0, 5.0])}
worst = 0.0
print(f"{'точка':<9}{'формула':>22}{'численно':>22}")
for name, th in check_points.items():
    ga, gn = gradient(th), numerical_gradient(loss, th)
    worst = max(worst, np.max(np.abs(ga - gn)))
    print(f"{name:<9}{np.array2string(ga, precision=4):>22}{np.array2string(gn, precision=4):>22}")
print(f"Наибольшее расхождение формулы и численной проверки: {worst:.1e}")

# %%
W_RANGE, B_RANGE = (-2.0, 5.5), (-1.0, 22.0)
WW, BB = np.meshgrid(np.linspace(*W_RANGE, 220), np.linspace(*B_RANGE, 220))
LL = np.mean((ys - (WW[..., None] * xs + BB[..., None])) ** 2, axis=-1)
LEVELS = L_min * np.array([1.05, 1.3, 2, 4, 8, 16, 32, 64, 128, 256])


def relief(ax, w_range=W_RANGE, b_range=B_RANGE):
    ax.contourf(WW, BB, LL, levels=np.r_[L_min, LEVELS, LL.max()], cmap=style.SEQ.reversed(), alpha=0.8)
    ax.contour(WW, BB, LL, levels=LEVELS, colors=style.SURFACE, linewidths=0.6)
    ax.plot(*theta_ols, marker="*", ms=13, color=style.C2, mec="white", zorder=6)
    ax.set_xlim(*w_range)
    ax.set_ylim(*b_range)
    ax.grid(False)


fig, ax = style.figure(size=(8, 5))
relief(ax)
qw, qb = np.meshgrid(np.linspace(-1.6, 5.0, 12), np.linspace(0.5, 20.5, 11))
G = np.array([[gradient(np.array([w, b])) for w, b in zip(rw, rb)] for rw, rb in zip(qw, qb)])
# Стрелки — направление −∇L; длина одинаковая (4,5% поля): величина градиента различается в сотни раз
U, V = -G[..., 0] / np.ptp(W_RANGE), -G[..., 1] / np.ptp(B_RANGE)   # направление в долях поля рисунка
norm = np.hypot(U, V)
ax.quiver(qw, qb, U / norm * np.ptp(W_RANGE) * 0.045, V / norm * np.ptp(B_RANGE) * 0.045,
          color=style.INK, angles="xy", scale_units="xy", scale=1, width=0.0035)
ax.set_xlabel("наклон w, тыс. ₽ за неделю")
ax.set_ylabel("сдвиг b, тыс. ₽")
style.title(ax, "Направление наискорейшего спуска −∇L на рельефе потерь",
            "длина стрелок одинаковая; звезда — минимум; MSE на 40 бронях")
style.save(fig, IMG / "n3_gradient.png")

# %% [markdown]
# Стрелки бьют поперёк линий уровня — в стенку оврага, а не вдоль его дна к минимуму.
# Градиент показывает самый крутой спуск **здесь**, а не кратчайший путь к цели. Это
# станет видно на траекториях.
#
# ## 5. Правило обновления и шаг обучения
#
# Градиентный спуск повторяет одно действие: θ ← θ − α · ∇L(θ). Число α — **шаг
# обучения**: какую долю градиента вычитаем на каждой итерации.

# %%
def gradient_descent(grad, theta0, lr, n_iter):
    """Возвращает траекторию θ: массив формы (n_iter + 1, число параметров)."""
    theta = np.array(theta0, dtype=float)
    path = [theta.copy()]
    for _ in range(n_iter):
        theta = theta - lr * grad(theta)
        path.append(theta.copy())
        if not np.all(np.isfinite(theta)) or np.abs(theta).max() > 1e8:
            break
    return np.array(path)


THETA0 = np.zeros(2)                       # начинаем с нулей: «цена 0 при любой глубине»
N_ITER = 300
REGIMES = [("ползёт", 0.002, style.GREY), ("сходится", 0.04, style.C1), ("улетает", 0.05, style.C2)]
paths, curves = {}, {}
for name, lr, _ in REGIMES:
    p = gradient_descent(gradient, THETA0, lr, N_ITER)
    paths[name] = p
    curves[name] = np.array([loss(t) for t in p])
    t = p[-1]
    print(f"α = {lr:<6} {name:<9} итераций {len(p) - 1:4d}  w = {t[0]:12.4g}  b = {t[1]:12.4g}  MSE = {curves[name][-1]:.4g}")

# %%
fig, axes = style.figure(1, 3, size=(11.5, 4.1))
for ax, (name, lr, c) in zip(axes, REGIMES):
    p = paths[name]
    if name == "улетает":
        p = p[:16]
        lim = np.abs(p[:14]).max(axis=0) * 1.15
        W2, B2 = np.meshgrid(np.linspace(-lim[0], lim[0], 200), np.linspace(-lim[1] * 0.4, lim[1], 200))
        L2g = np.mean((ys - (W2[..., None] * xs + B2[..., None])) ** 2, axis=-1)
        ax.contour(W2, B2, L2g, levels=LEVELS, colors=style.GREY, linewidths=0.6)
        ax.plot(*theta_ols, marker="*", ms=13, color=style.C2, mec="white", zorder=6)
        ax.plot(p[:, 0], p[:, 1], "-o", color=c, ms=3, lw=1.2)
        ax.set_xlim(-lim[0], lim[0])
        ax.set_ylim(-lim[1] * 0.4, lim[1])
        ax.grid(False)
    else:
        relief(ax)
        ax.plot(p[:, 0], p[:, 1], "-", color=style.SURFACE if name == "ползёт" else c, lw=1.6)
        ax.plot(p[::10, 0], p[::10, 1], "o", color=style.SURFACE if name == "ползёт" else c, ms=3)
    ax.plot(*THETA0, "s", color=style.INK, ms=6, zorder=7)
    ax.set_title(f"α = {style.fmt(lr, 3)}: {name}", fontsize=11)
    ax.set_xlabel("наклон w")
axes[0].set_ylabel("сдвиг b")
fig.suptitle(f"Траектории градиентного спуска из θ = (0, 0), {N_ITER} итераций", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Квадрат — старт, звезда — минимум, точки — каждая 10-я итерация (справа — каждая из первых 15). "
                "На правой панели масштаб другой: траектория уходит за пределы рельефа.")
style.save(fig, IMG / "n3_paths.png")

# %%
fig, ax = style.figure(size=(8, 4))
for name, lr, c in REGIMES:
    cv = curves[name]
    ax.plot(np.arange(len(cv)), cv - L_min + 1e-12, color=c)
    if name == "улетает":
        style.label(ax, 68, 2e5, f"α = {style.fmt(lr, 3)}: {name}")
    else:
        style.label(ax, len(cv) + 3, (cv[-1] - L_min) * (1.5 if name == "ползёт" else 3), f"α = {style.fmt(lr, 3)}: {name}")
ax.set_yscale("log")
ax.set_ylim(1e-3, 1e6)
ax.set_xlim(0, N_ITER + 60)
ax.set_xlabel("итерация")
ax.set_ylabel("MSE − минимум (лог. шкала)")
style.title(ax, "Кривая потерь при трёх шагах обучения",
            "насколько потери выше минимума после каждой итерации")
style.save(fig, IMG / "n3_loss_curves.png")

# %% [markdown]
# ## 6. Какой шаг выбрать: перебор α
#
# Прогоним спуск с 60 значениями α от 0,0005 до 0,06 и для каждого посмотрим, насколько
# потери выше минимума после 300 итераций и сколько итераций понадобилось, чтобы
# подойти к минимуму на 1%.

# %%
H = 2 * np.array([[np.mean(xs * xs), np.mean(xs)], [np.mean(xs), 1.0]])   # кривизна рельефа (матрица Гессе)
lam = np.linalg.eigvalsh(H)
lr_crit = 2 / lam.max()
print(f"Кривизна вдоль самой крутой стенки {lam.max():.2f}, вдоль дна {lam.min():.3f} "
      f"(в {lam.max() / lam.min():.0f} раз меньше)")
print(f"Предельный шаг обучения 2 / {lam.max():.2f} = {lr_crit:.4f}")

lrs = np.geomspace(0.0005, 0.06, 60)
final_excess, hit = [], []
for lr in lrs:
    p = gradient_descent(gradient, THETA0, lr, N_ITER)
    cv = np.array([loss(t) for t in p])
    final_excess.append(cv[-1] - L_min if len(p) == N_ITER + 1 and np.isfinite(cv[-1]) else np.inf)
    ok = np.nonzero(cv < L_min * 1.01)[0]
    hit.append(ok[0] if len(ok) else np.nan)
final_excess, hit = np.array(final_excess), np.array(hit)
best = np.nanargmin(np.where(np.isfinite(hit), hit, np.nan))
print(f"Быстрее всего до 1% от минимума: α = {lrs[best]:.4f}, {int(hit[best])} итераций")
for lr in [0.002, 0.01, 0.02, 0.03, 0.04, 0.045]:
    p = gradient_descent(gradient, THETA0, lr, 5000)
    cv = np.array([loss(t) for t in p])
    k = np.nonzero(cv < L_min * 1.01)[0]
    print(f"α = {lr:<6}: до 1% от минимума за {k[0] if len(k) else '>5000'} итераций")

# %%
fig, ax = style.figure(size=(8, 4))
fin = np.isfinite(final_excess)
ax.plot(lrs[fin], final_excess[fin], color=style.C1, marker="o", ms=3.5)
ax.axvline(lr_crit, color=style.INK2, lw=1.2, ls="--")
style.label(ax, lr_crit * 0.97, 3e2, f"предельный шаг\n2 / кривизна ≈ {style.fmt(lr_crit, 3)}", ha="right", color=style.INK2)
style.label(ax, lrs[fin][0] * 1.1, final_excess[fin][0] * 0.35, "ползёт", va="top")
style.label(ax, 0.02, 1e-3, "сходится", ha="center")
style.label(ax, 0.052, 1e-1, "улетает\n(потери → ∞)", color=style.C2, weight="bold")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.0004, 0.075)
ax.set_ylim(1e-4, 1e4)
ax.set_xlabel("шаг обучения α (лог. шкала)")
ax.set_ylabel("MSE − минимум после 300 итераций")
style.title(ax, "Насколько спуск не дошёл до минимума при разном шаге",
            f"старт θ = (0, 0), {N_ITER} итераций; правее пунктира спуск расходится")
style.save(fig, IMG / "n3_lr_sweep.png")

# %% [markdown]
# ## 7. Сколько итераций и когда остановиться
#
# Минимум заранее неизвестен, поэтому «до 1% от минимума» — не правило остановки, а
# проверка задним числом. На практике останавливаются, когда градиент стал почти
# нулевым или потери перестали заметно уменьшаться.

# %%
def descend_until(grad, loss, theta0, lr, tol_grad=1e-4, max_iter=100_000):
    theta = np.array(theta0, dtype=float)
    for i in range(1, max_iter + 1):
        g = grad(theta)
        theta = theta - lr * g
        if np.linalg.norm(g) < tol_grad:
            return theta, i
    return theta, max_iter


for lr in [0.002, 0.04]:
    th, n_it = descend_until(gradient, loss, THETA0, lr)
    print(f"α = {lr}: |∇L| < 0,0001 за {n_it} итераций; w = {th[0]:.4f}, b = {th[1]:.4f}")
print(f"Наименьшие квадраты:                   w = {theta_ols[0]:.4f}, b = {theta_ols[1]:.4f}")

# %% [markdown]
# ## 8. Ответ продакту — теперь спуском
#
# Градиентный спуск с α = 0,04 пришёл к тем же параметрам, что и формула наименьших
# квадратов, — но без формулы: ему нужны только потери и их градиент. Именно так будут
# обучаться все модели трека, включая нейросети.

# %%
th, n_it = descend_until(gradient, loss, THETA0, 0.04)
print(f"Билет дешевеет на {-th[0] * 1000:.0f} ₽ за неделю; в день вылета {th[1] * 1000:.0f} ₽; "
      f"RMSE {np.sqrt(loss(th)) * 1000:.0f} ₽")
print(f"Оценок градиента: {n_it} — против 521 701 оценки потерь при переборе в Н2")

# %% [markdown]
# ## 9. Как это делают во фреймворке (необязательно)
#
# В PyTorch градиент не выводят руками: его считает автоматическое дифференцирование
# (как оно устроено — в Н11). Правило обновления то же.

# %%
try:
    import torch

    X, Y = torch.tensor(xs), torch.tensor(ys)
    theta_t = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([theta_t], lr=0.04)
    for _ in range(n_it):
        opt.zero_grad()
        L_t = torch.mean((Y - (theta_t[0] * X + theta_t[1])) ** 2)
        L_t.backward()
        opt.step()
    print("PyTorch:", theta_t.detach().numpy().round(4))
except ImportError:
    print("PyTorch не установлен — пропускаем.")

# %% [markdown]
# ## Задания
#
# 1. Запустите спуск с α = 0,047 и α = 0,049. Нарисуйте траектории: что происходит с w и
#    с b по отдельности?
# 2. Стартуйте из θ = (−3, 25) с α = 0,04. Изменилось ли число итераций до 1% от
#    минимума? Почему спуск вообще приходит в ту же точку?
# 3. Перемерьте глубину бронирования в днях (x = days) и найдите предельный шаг
#    обучения. Во сколько раз он уменьшился и сколько итераций теперь нужно?
# 4. Замените аналитический градиент на численный (`numerical_gradient(loss, θ)`) внутри
#    спуска. Результат тот же? Во сколько раз больше оценок потерь понадобилось?
