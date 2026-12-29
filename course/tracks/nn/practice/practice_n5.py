"""Практика Н5. Оптимизаторы: моментум, экспоненциальное сглаживание, RMSProp, Adam.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n5.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н5. Оптимизаторы
#
# В Н2–Н3 модель цены билета училась градиентным спуском по одному признаку — глубине
# бронирования в неделях; в Н4 признаков стало два (дни до вылета и флаг пересадки), и после
# стандартизации спуск сходился за пару итераций. Теперь в пару к глубине возьмём другой
# признак — **заполненность рейса** в момент брони. Она почти дублирует глубину бронирования:
# чем ближе вылет, тем полнее самолёт. Из-за
# этого рельеф функции потерь превращается в узкую вытянутую долину, и обычный спуск по ней ползёт.
#
# В этой практике мы:
# 1. увидим вытянутую долину и то, как по ней идёт обычный градиентный спуск;
# 2. запишем общую схему оптимизатора: обновление = f(градиент, состояние);
# 3. соберём руками экспоненциальное сглаживание, моментум, RMSProp и Adam;
# 4. устроим им гонку по долине и посмотрим, как результат зависит от вытянутости долины;
# 5. сравним их на полной модели цены с мини-пакетами;
# 6. проверим, что наш Adam совпадает с `lib.nn.Adam`, который будем импортировать дальше.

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

from lib import style
from lib.nn import Adam as LibAdam

style.setup()

# %% [markdown]
# ## 1. Данные: цена, глубина бронирования и заполненность рейса
#
# 4000 бронирований Москва — Сочи. Механизм порождения данных задан явно, поэтому
# лучшие параметры модели мы знаем и можем проверять оптимизаторы. Параметр `load_noise`
# задаёт, насколько заполненность «гуляет» вокруг своей связи с глубиной: чем он меньше,
# тем сильнее признаки дублируют друг друга.

# %%
N = 4000


def make_bookings(load_noise=0.015, seed=5):
    r = np.random.default_rng(seed)
    depth = np.clip(r.gamma(2.0, 15.0, N), 0, 180)                        # дней до вылета (после стандартизации единицы не важны, Н4)
    load = np.clip(0.93 - 0.0047 * depth + r.normal(0, load_noise, N), 0.15, 1.0)  # доля проданных мест
    weekend = (r.random(N) < 0.35).astype(float)                            # вылет в пт–вс
    baggage = (r.random(N) < 0.40).astype(float)                            # тариф с багажом
    comp = 15_000 + 12_000 * (load - 0.79) + r.normal(0, 1200, N)           # цена у конкурента, ₽
    # Цена билета, ₽: позже и полнее — дороже; шум — всё, чего модель не видит
    price = (9000 + 9000 * load - 25 * depth + 1200 * weekend + 1500 * baggage
             + 0.3 * (comp - 15_000) + r.normal(0, 900, N))
    return dict(depth=depth, load=load, weekend=weekend, baggage=baggage, comp=comp, price=price)


def standardize(a):
    return (a - a.mean(axis=0)) / a.std(axis=0)


D = make_bookings()
print(f"Корреляция глубины и заполненности: {np.corrcoef(D['depth'], D['load'])[0, 1]:.3f}")
print(f"Средняя цена {D['price'].mean():,.0f} ₽, стандартное отклонение {D['price'].std():,.0f} ₽")

# Как в Н4: признаки стандартизованы, цена — в тысячах рублей от средней
Z2 = standardize(np.c_[D["depth"], D["load"]])
y = (D["price"] - D["price"].mean()) / 1000


def model(theta):
    """Модель — функция параметров, которая возвращает функцию данных."""
    return lambda Z: Z @ theta


def loss(theta, Z=Z2, yy=y):
    return float(np.mean((model(theta)(Z) - yy) ** 2))


def grad(theta, Z=Z2, yy=y):
    """Градиент средней квадратичной ошибки по параметрам (вывод — в Н3)."""
    return 2 * Z.T @ (Z @ theta - yy) / len(yy)


def full_batch(Z, yy):
    """Всё для спуска по полному пакету. Zᵀ Z и Zᵀ y считаем один раз: градиент и потери
    те же, что у grad() и loss(), но в сотни раз быстрее — пригодится для гонок."""
    G, Zy, y2 = Z.T @ Z / len(yy), Z.T @ yy / len(yy), float(np.mean(yy ** 2))
    th_star = np.linalg.solve(G, Zy)
    l_star = y2 - 2 * th_star @ Zy + th_star @ G @ th_star

    def grad_fn(theta, t):
        return 2 * (G @ theta - Zy)

    def excess(path):
        """Насколько потери выше минимальных в каждой точке пути."""
        with np.errstate(all="ignore"):
            return y2 - 2 * path @ Zy + np.einsum("ij,jk,ik->i", path, G, path) - l_star
    return grad_fn, excess, th_star, l_star, np.linalg.eigvalsh(2 * G)


grad_full, excess, theta_star, L_star, lam = full_batch(Z2, y)
print(f"Проверка: grad() и grad_full() совпадают — {np.allclose(grad(np.ones(2)), grad_full(np.ones(2), 1))}")
print(f"Лучшие параметры: w_глубина = {theta_star[0]:.3f}, w_заполненность = {theta_star[1]:.3f}")
print(f"Минимальные потери {L_star:.3f} (тыс. ₽)²")
print(f"Кривизна вдоль долины {lam[0]:.3f}, поперёк {lam[1]:.3f}; отношение {lam[1] / lam[0]:.0f}")
print(f"Обычный спуск устойчив при шаге < 2 / {lam[1]:.2f} = {2 / lam[1]:.3f}")

# %% [markdown]
# Кривизна поперёк долины в сотню с лишним раз больше, чем вдоль. Шаг обучения ограничен
# крутым направлением (иначе спуск улетит), а по пологому направлению с таким шагом идти долго.
#
# ## 2. Общая схема: обновление = f(градиент, состояние)
#
# Любой оптимизатор из этого урока — пара функций: `init` создаёт состояние (память
# оптимизатора), `update` по градиенту и состоянию делает шаг и обновляет память.
# У обычного спуска памяти нет.

# %%
def gd(lr):
    def init(theta):
        return None

    def update(theta, g, state, t):
        return theta - lr * g, state
    return init, update


def descend(opt, theta0, steps, grad_fn=grad_full):
    """Общий цикл обучения: один и тот же для всех оптимизаторов."""
    init, update = opt
    theta = np.array(theta0, dtype=float)
    state = init(theta)
    path = [theta.copy()]
    for t in range(1, steps + 1):
        theta, state = update(theta, grad_fn(theta, t), state, t)
        path.append(theta.copy())
        if not np.all(np.isfinite(theta)) or np.abs(theta).max() > 1e6:
            break                                       # улетел
    return np.array(path)


TOL = 1e-3          # «финиш»: потери выше минимума меньше чем на 0,001 — и дальше не поднимаются


def steps_to_finish(path, excess_fn=excess):
    ex = excess_fn(path)
    if len(ex) < 2 or not np.isfinite(ex[-1]) or ex[-1] >= TOL:
        return None                                   # улетел или так и не успокоился
    above = np.where(~(ex < TOL))[0]
    return int(above[-1]) + 1 if len(above) else 0


THETA0 = np.array([-3.0, 0.5])      # старт далеко от минимума и чуть в стороне от дна долины
LR_FAST = round(0.95 * 2 / lam[1], 2)  # почти на границе устойчивости
p_slow = descend(gd(0.1), THETA0, 3000)
p_fast = descend(gd(LR_FAST), THETA0, 3000)
print(f"Спуск, шаг 0,1:  до финиша {steps_to_finish(p_slow)} шагов")
print(f"Спуск, шаг {LR_FAST}: до финиша {steps_to_finish(p_fast)} шагов")
p_over = descend(gd(0.6), THETA0, 40)
print(f"Спуск, шаг 0,6: потери через 40 шагов {loss(p_over[-1]):.3g} — улетает")

# %%
w1 = np.linspace(-3.6, 2.4, 241)
w2 = np.linspace(-2.2, 3.8, 241)
W1, W2 = np.meshgrid(w1, w2)
LOSS = L_star + excess(np.c_[W1.ravel(), W2.ravel()]).reshape(W1.shape)
LEVELS = L_star + np.geomspace(0.01, 40, 12)


def relief(ax):
    ax.contour(W1, W2, LOSS, levels=LEVELS, colors=style.GREY, linewidths=0.8)
    ax.plot(*theta_star, marker="*", color=style.TRUTH, markersize=13, zorder=5)
    ax.plot(*THETA0, marker="o", color=style.INK2, markersize=5, zorder=5)
    ax.set_xlabel("вес глубины бронирования")
    ax.set_aspect("equal")


fig, axes = style.figure(1, 2, size=(10, 4.6))
for ax, path, lr in zip(axes, [p_slow, p_fast], [0.1, LR_FAST]):
    relief(ax)
    k = steps_to_finish(path)
    ax.plot(path[:k + 1, 0], path[:k + 1, 1], color=style.C1, lw=1.2, marker="o", markersize=2)
    ax.set_title(f"шаг {style.fmt(lr, 2)}: до финиша {k} шагов", fontsize=11)
axes[0].set_ylabel("вес заполненности рейса")
style.label(axes[0], THETA0[0] - 0.1, THETA0[1] + 0.35, "старт", color=style.INK2)
style.label(axes[0], theta_star[0] + 0.25, theta_star[1] + 0.1, "минимум")
fig.suptitle("Градиентный спуск в вытянутой долине потерь", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"Линии уровня — потери модели цены на двух стандартизованных признаках; корреляция признаков "
                f"{style.fmt(np.corrcoef(D['depth'], D['load'])[0, 1], 2)}; n = 4000, seed 5. Данные синтетические.")
style.save(fig, IMG / "n5_ravine.png")

# %% [markdown]
# С маленьким шагом спуск идёт ровно, но медленно. С большим — прыгает поперёк долины, а
# вдоль неё всё равно продвигается небыстро. Чуть больше — и он улетает.
#
# ## 3. Экспоненциальное сглаживание
#
# Следующие оптимизаторы помнят историю градиентов, причём в виде **экспоненциального
# сглаживания**: новое среднее = β · старое + (1 − β) · новое значение. Старые значения весят
# всё меньше: вес значения k шагов назад равен (1 − β) · β^k. Средняя «память» — около
# 1 / (1 − β) последних шагов.
#
# Сгладим градиент по весу глубины, посчитанный на мини-пакетах по 32 брони (как в Н4).

# %%
def ema_step(avg, x, beta):
    return beta * avg + (1 - beta) * x


rb = np.random.default_rng(11)
theta_fix = np.array([0.0, 0.0])
g_true = grad(theta_fix)[0]
g_batches = np.array([grad(theta_fix, Z2[b], y[b])[0]
                      for b in (rb.choice(N, 32, replace=False) for _ in range(150))])

ema_runs = {}
for beta in (0.9, 0.99):
    avg, raw, corr = 0.0, [], []
    for t, g in enumerate(g_batches, start=1):
        avg = ema_step(avg, g, beta)
        raw.append(avg)
        corr.append(avg / (1 - beta ** t))        # поправка смещения: среднее стартовало из нуля
    ema_runs[beta] = (np.array(raw), np.array(corr))

print(f"Градиент по всем данным: {g_true:.3f}; по пакетам: от {g_batches.min():.2f} до {g_batches.max():.2f}")
print(f"Стандартное отклонение градиента по пакетам: {g_batches.std():.3f}")
for beta, (raw, corr) in ema_runs.items():
    print(f"β = {beta}: память ≈ {1 / (1 - beta):.0f} шагов; на 5-м шаге без поправки {raw[4]:.3f}, "
          f"с поправкой {corr[4]:.3f}; разброс после 50-го шага {corr[50:].std():.3f}")

# %%
fig, ax = style.figure(size=(9, 4.2))
steps_axis = np.arange(1, len(g_batches) + 1)
ax.plot(steps_axis, g_batches, color=style.GREY, lw=1, marker="o", markersize=2.5)
ax.plot(steps_axis, ema_runs[0.9][1], color=style.C1, lw=2)
ax.plot(steps_axis, ema_runs[0.9][0], color=style.C2, lw=1.6, ls="--")
ax.plot(steps_axis, ema_runs[0.99][1], color=style.C3, lw=2)
ax.axhline(g_true, color=style.TRUTH, lw=1, ls=":")
style.label(ax, 153, ema_runs[0.9][1][-1] + 0.45, "β = 0,9 с поправкой")
style.label(ax, 153, ema_runs[0.99][1][-1] - 0.45, "β = 0,99 с поправкой")
style.label(ax, 17, 0.75, "β = 0,9 без поправки:\nстарт из нуля")
style.label(ax, 33, g_batches.max() - 0.3, "градиент отдельных пакетов", color=style.INK2)
ax.set_xlim(0, 200)
ax.set_xlabel("номер мини-пакета")
ax.set_ylabel("градиент по весу глубины")
style.title(ax, "Экспоненциальное сглаживание шумного градиента",
            "мини-пакеты по 32 брони в одной точке параметров; точечная линия — градиент по всем данным")
style.save(fig, IMG / "n5_ema.png")

# %% [markdown]
# Сглаженная линия держится около настоящего градиента, а шум пакетов гасится. Чем больше β,
# тем длиннее память и глаже линия, но тем медленнее она реагирует. Без поправки среднее
# стартует из нуля и первые шаги занижено; деление на 1 − β^t это исправляет.
#
# ## 4. Моментум, RMSProp, Adam — руками

# %%
def momentum(lr, beta=0.9):
    """Скорость v копит градиенты; шаг делается по скорости, а не по градиенту."""
    def init(theta):
        return np.zeros_like(theta)

    def update(theta, g, v, t):
        v = beta * v - lr * g
        return theta + v, v
    return init, update


def rmsprop(lr, beta2=0.9, eps=1e-8):
    """Шаг по каждому параметру делится на сглаженный корень из квадрата его градиента."""
    def init(theta):
        return np.zeros_like(theta)

    def update(theta, g, s, t):
        s = ema_step(s, g ** 2, beta2)
        return theta - lr * g / (np.sqrt(s) + eps), s
    return init, update


def adam(lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """Моментум (сглаженный градиент) + RMSProp (сглаженный квадрат) + поправка смещения."""
    def init(theta):
        return np.zeros_like(theta), np.zeros_like(theta)

    def update(theta, g, state, t):
        m, s = state
        m = ema_step(m, g, beta1)
        s = ema_step(s, g ** 2, beta2)
        m_hat = m / (1 - beta1 ** t)
        s_hat = s / (1 - beta2 ** t)
        return theta - lr * m_hat / (np.sqrt(s_hat) + eps), (m, s)
    return init, update


# %% [markdown]
# ## 5. Гонка по долине
#
# Честное сравнение: каждому оптимизатору — свой лучший шаг из сетки (β по умолчанию).
# Финиш — потери выше минимума меньше 0,001 **и дальше не поднимаются**: дойти и
# проскочить обратно не считается.

# %%
OPTS = {
    "спуск": (gd, [0.05, 0.1, 0.2, 0.3, 0.4, 0.45]),
    "моментум": (momentum, [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]),
    "RMSProp": (rmsprop, [0.003, 0.01, 0.02, 0.05, 0.1]),
    "Adam": (adam, [0.03, 0.1, 0.3, 0.5, 1.0, 1.5]),
}
COL = {"спуск": style.GREY, "моментум": style.C1, "RMSProp": style.C2, "Adam": style.C3}


def best_run(make, lrs, theta0, grad_fn=grad_full, excess_fn=excess, steps=1500):
    """Лучший шаг из сетки: (шагов до финиша, шаг) или None, если не финишировал ни разу."""
    res = [(steps_to_finish(descend(make(lr), theta0, steps, grad_fn), excess_fn), lr) for lr in lrs]
    res = [rr for rr in res if rr[0] is not None]
    return min(res) if res else None


race = {}
print(f"{'оптимизатор':<10} {'лучший шаг':>10} {'шагов до финиша':>16}")
for name, (make, lrs) in OPTS.items():
    k, lr = best_run(make, lrs, THETA0)
    race[name] = (lr, k, descend(make(lr), THETA0, 400))
    print(f"{name:<10} {lr:>10g} {k:>16d}")

# %%
fig, axes = style.figure(1, 3, size=(12, 4.6), sharey=True)
_, k_gd, gd_path = race["спуск"]
for ax, name in zip(axes, ["моментум", "RMSProp", "Adam"]):
    relief(ax)
    ax.plot(gd_path[:k_gd + 1, 0], gd_path[:k_gd + 1, 1], color=style.GREY, lw=1.1)
    lr, k, path = race[name]
    kk = min(k, len(path) - 1)
    ax.plot(path[:kk + 1, 0], path[:kk + 1, 1], color=COL[name], lw=1.5, marker="o", markersize=2)
    ax.set_title(f"{name}, шаг {style.fmt(lr, 2)}: {k} шагов", fontsize=11)
axes[0].set_ylabel("вес заполненности рейса")
style.label(axes[0], -3.4, 3.5, f"серый — обычный спуск,\nшаг {style.fmt(race['спуск'][0], 2)}: "
            f"{k_gd} шагов", color=style.INK2, va="top")
fig.suptitle("Траектории оптимизаторов до финиша", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Финиш — потери выше минимума меньше 0,001 и дальше не поднимаются. У каждого оптимизатора свой лучший "
                "шаг из сетки; β₁ = 0,9, β₂ = 0,9 (RMSProp) и 0,999 (Adam). Данные синтетические.")
style.save(fig, IMG / "n5_race.png")

# %%
fig, ax = style.figure(size=(9, 4.2))
for name, (lr, k, path) in race.items():
    ex = np.maximum(excess(path[:251]), 1e-12)
    ax.plot(np.arange(len(ex)), ex, color=COL[name], lw=1.8)
ends = {name: max(excess(race[name][2][250:251])[0], 1e-12) for name in race}
style.label(ax, 254, ends["RMSProp"] * 2.5, "RMSProp")
style.label(ax, 254, ends["спуск"] * 0.4, "спуск")
style.label(ax, 45, 3e-7, "моментум и Adam\nпочти совпадают")
ax.axhline(TOL, color=style.INK2, lw=1, ls="--")
style.label(ax, 8, TOL * 0.4, "финиш", color=style.INK2)
ax.set_yscale("log")
ax.set_xlim(0, 290)
ax.set_ylim(1e-10, 30)
ax.set_xlabel("шаг")
ax.set_ylabel("потери выше минимума, (тыс. ₽)²")
style.title(ax, "Как падают потери в вытянутой долине",
            "полный пакет; у каждого оптимизатора свой лучший шаг; шкала по y логарифмическая")
style.save(fig, IMG / "n5_race_loss.png")
for name in race:
    print(f"{name:<10} потери выше минимума после 250 шагов: {ends[name]:.1e}")

# %% [markdown]
# Моментум разгоняется вдоль долины: поперёк неё градиенты меняют знак и скорость гасится,
# вдоль — складываются. RMSProp выравнивает шаг по параметрам, но наша долина повёрнута
# по диагонали, и выравнивание по осям ей почти не помогает; к тому же шаг RMSProp не
# уменьшается у минимума, поэтому с большим шагом он там дрожит, и приходится брать маленький.
# Adam сочетает оба приёма.
#
# ## 6. Чем длиннее долина, тем важнее моментум
#
# Повторим гонку на данных, где заполненность дублирует глубину слабее или сильнее, — для
# каждой долины четыре старта, у каждого оптимизатора свой лучший шаг, берём медиану.

# %%
STARTS = [(-3.0, 0.5), (-2.0, -1.8), (1.5, -1.5), (-3.2, 2.5)]
NOISES = [0.08, 0.05, 0.03, 0.02, 0.015, 0.01]
sweep = {name: [] for name in OPTS}
kappas, corrs = [], []
for noise in NOISES:
    Dn = make_bookings(load_noise=noise)
    Zn = standardize(np.c_[Dn["depth"], Dn["load"]])
    yn = (Dn["price"] - Dn["price"].mean()) / 1000
    g_n, ex_n, _, _, lam_n = full_batch(Zn, yn)
    kappas.append(lam_n[1] / lam_n[0])
    corrs.append(np.corrcoef(Dn["depth"], Dn["load"])[0, 1])
    for name, (make, lrs) in OPTS.items():
        ks = [best_run(make, lrs, np.array(st), g_n, ex_n)[0] for st in STARTS]
        sweep[name].append(float(np.median(ks)))
print("корреляция  отношение кривизн   " + "".join(f"{name:>10}" for name in OPTS))
for i in range(len(NOISES)):
    print(f"{corrs[i]:>10.3f} {kappas[i]:>18.0f}   " + "".join(f"{sweep[name][i]:>10.0f}" for name in OPTS))

# %%
fig, ax = style.figure(size=(8.5, 4.3))
for name in OPTS:
    ax.plot(kappas, sweep[name], color=COL[name], marker="o", markersize=5)
    style.label(ax, kappas[-1] * 1.07, sweep[name][-1], name)
ax.set_xscale("log")
ax.set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
ax.set_xticks([], minor=True)
ax.set_xlim(right=kappas[-1] * 1.9)
ax.set_ylim(bottom=0)
ax.set_xlabel("вытянутость долины: во сколько раз кривизна поперёк больше, чем вдоль")
ax.set_ylabel("шагов до финиша (медиана)")
style.title(ax, "Сколько шагов нужно до минимума в зависимости от вытянутости долины",
            f"корреляция признаков от {style.fmt(corrs[0], 2)} до {style.fmt(corrs[-1], 3)}; "
            "4 старта; у каждого оптимизатора свой лучший шаг")
style.save(fig, IMG / "n5_elongation.png")

# %% [markdown]
# Обычному спуску нужно тем больше шагов, чем длиннее долина, — примерно пропорционально.
# Моментуму и Adam — почти одинаково при любой вытянутости. Это главный довод в пользу
# моментума: в нейросетях вытянутые долины встречаются постоянно.
#
# ## 7. Полная модель цены на мини-пакетах
#
# Теперь пять признаков (глубина, заполненность, выходные, багаж, цена конкурента) плюс
# смещение — шесть параметров — и мини-пакеты по 32 брони, как в настоящем обучении.
# Шум пакетов меняет картину: важно уже не только «как быстро», но и «насколько ровно».

# %%
Z6 = np.c_[np.ones(N), standardize(np.c_[D["depth"], D["load"], D["weekend"], D["baggage"], D["comp"]])]
_, excess6, th6_star, L6_star, lam6 = full_batch(Z6, y)
print(f"Полная модель: минимальные потери {L6_star:.3f} (тыс. ₽)², RMSE {np.sqrt(L6_star) * 1000:.0f} ₽; "
      f"отношение кривизн {lam6[-1] / lam6[0]:.0f}")

BATCH, STEPS = 32, 375                       # 375 шагов = 3 эпохи по 4000 броней


def train_minibatch(opt, seed=0):
    rr = np.random.default_rng(seed)
    order = np.concatenate([rr.permutation(N) for _ in range(STEPS * BATCH // N + 1)])

    def g_fn(theta, t):
        b = order[(t - 1) * BATCH: t * BATCH]
        return grad(theta, Z6[b], y[b])             # градиент по одному мини-пакету

    path = descend(opt, np.zeros(6), STEPS, grad_fn=g_fn)
    ex = excess6(path)
    if len(ex) < STEPS + 1 or not np.isfinite(ex[-1]):
        return None                                 # улетел
    return ex


LRS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
real = {}
for name, (make, _) in OPTS.items():
    finals = []
    for lr in LRS:
        ex = train_minibatch(make(lr))
        finals.append(np.nan if ex is None else float(ex[-50:].mean()))   # среднее за последние 50 шагов
    real[name] = np.array(finals)

print("\nПотери выше минимума после 3 эпох (среднее за последние 50 шагов)")
print("шаг       " + "".join(f"{lr:>9g}" for lr in LRS))
for name, f in real.items():
    print(f"{name:<10}" + "".join(f"{v:>9.4f}" if np.isfinite(v) else f"{'улетел':>9}" for v in f))

summary = {}
for name, f in real.items():
    best_i = int(np.nanargmin(f))
    good = [LRS[i] for i in range(len(LRS)) if np.isfinite(f[i]) and f[i] < 0.01]
    summary[name] = LRS[best_i]
    diverged = [LRS[i] for i in range(len(LRS)) if not np.isfinite(f[i])]
    rmse_plus = (np.sqrt(L6_star + f[best_i]) - np.sqrt(L6_star)) * 1000
    print(f"{name:<10} лучший шаг {LRS[best_i]:g}: +{f[best_i]:.4f} (RMSE +{rmse_plus:.1f} ₽); "
          f"потери < минимум + 0,01 при шаге от {min(good):g} до {max(good):g}; "
          f"улетает при шаге {diverged or 'никогда'}")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.3))
ax = axes[0]
for name, (make, _) in OPTS.items():
    lr = summary[name]
    ex = np.maximum(train_minibatch(make(lr)), 1e-6)
    ax.plot(np.arange(len(ex)), ex, color=COL[name], lw=1.3,
            label=f"{name}, шаг {style.fmt(lr, 4).rstrip('0').rstrip(',')}")
ax.legend(loc="upper right")
ax.set_yscale("log")
ax.set_xlabel("шаг (мини-пакет из 32 броней)")
ax.set_ylabel("потери выше минимума, (тыс. ₽)²")
ax.set_title("у каждого свой лучший шаг", fontsize=11)
ax = axes[1]
for name, f in real.items():
    ok = np.isfinite(f)
    ax.plot(np.array(LRS)[ok], f[ok], color=COL[name], marker="o", markersize=4)
    if (~ok).any():
        x_div = LRS[int(np.argmax(~ok))]
        ax.plot([x_div], [{"спуск": 2.2, "моментум": 4.4}[name]], marker="x", color=COL[name],
                markersize=9, mew=2.2)
    last = int(np.where(ok)[0][-1])
    style.label(ax, LRS[last] * 1.15, f[last], name)
style.label(ax, 0.4, 3.1, "× — улетел", color=style.INK2, ha="right")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.0003, 3)
ax.set_ylim(top=8)
ax.set_xlabel("шаг обучения")
ax.set_title("итог после 3 эпох в зависимости от шага", fontsize=11)
fig.suptitle("Полная модель цены: 6 параметров, мини-пакеты", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Итог — среднее превышение минимума за последние 50 шагов (3 эпохи по 125 пакетов). "
                "n = 4000, seed 0. Данные синтетические.")
style.save(fig, IMG / "n5_minibatch.png")

# %% [markdown]
# На настоящей задаче с подобранным шагом все четыре оптимизатора приходят к почти одинаковому
# результату: потолок задаёт шум мини-пакетов, а не оптимизатор. Разница — в том, что происходит
# при неудачном шаге: обычный спуск и моментум при слишком большом шаге улетают в бесконечность,
# а RMSProp и Adam только начинают шуметь — их шаг ограничен примерно величиной lr.
#
# ## 8. Наш Adam = `lib.nn.Adam`
#
# Дальше в треке мы импортируем оптимизаторы из `course/lib/nn.py`. Проверим, что там то же,
# что мы написали руками. Библиотека хранит параметры в словарях — подстроимся под её формат.

# %%
hand = descend(adam(0.3), THETA0, 100)
theta_lib = {"w": THETA0.copy()}
lib_opt = LibAdam(lr=0.3)
lib_path = [theta_lib["w"].copy()]
for _ in range(100):
    g = {"w": grad(theta_lib["w"])}
    lib_opt.step([(theta_lib, g)])
    lib_path.append(theta_lib["w"].copy())
print(f"Наш Adam и lib.nn.Adam, 100 шагов: максимальное расхождение {np.abs(hand - np.array(lib_path)).max():.1e}")

# %% [markdown]
# ## 9. Как это во фреймворке (необязательно)
#
# В PyTorch оптимизаторы устроены по той же схеме: объект хранит состояние, `step()` делает
# обновление. Ячейка выполнится, только если PyTorch установлен (например, в Colab).

# %%
try:
    import torch

    w = torch.tensor(THETA0.copy(), requires_grad=True)
    Zt, yt = torch.tensor(Z2), torch.tensor(y)
    opt_t = torch.optim.Adam([w], lr=0.3)
    for _ in range(100):
        opt_t.zero_grad()
        loss_t = ((Zt @ w - yt) ** 2).mean()
        loss_t.backward()
        opt_t.step()
    print(f"PyTorch Adam после 100 шагов: {w.detach().numpy().round(4)}, наш: {hand[-1].round(4)}")
except ImportError:
    print("PyTorch не установлен — ячейка пропущена.")

# %% [markdown]
# ## Задания
#
# 1. Поменяйте `load_noise` с 0,015 на 0,05. Как изменятся корреляция признаков, вытянутость
#    долины и число шагов до финиша у обычного спуска и у моментума?
# 2. Запустите моментум с β = 0,5 и β = 0,99 при шаге 0,1. Что происходит с траекторией и почему?
# 3. Задайте RMSProp β₂ = 0,99 и сравните поведение у минимума с β₂ = 0,9.
# 4. Уберите поправку смещения из Adam (m_hat = m, s_hat = s) и сравните первые 20 шагов.
#    Почему первые шаги стали другими?
