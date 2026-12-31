"""Практика Б6. MCMC изнутри: Метрополис, гамильтонов Монте-Карло и диагностика цепей.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b6.py
Рисунки сохраняются в course/tracks/bayes/images/. PyMC нужен только в разделе 6.
"""

# %% [markdown]
# # Б6. MCMC изнутри
#
# «Чемодан» десять недель покупал рекламу в телеграм-каналах о путешествиях с разным
# недельным бюджетом и считал брони по промокодам. Маркетинг спрашивает: стоит ли поднять
# бюджет с 200 до 400 тыс. ₽ в неделю? Маржа с брони — 4 000 ₽, значит, лишние 200 тыс. ₽
# окупятся, только если канал принесёт **не меньше 50 дополнительных броней в неделю**.
#
# Модель насыщения: брони в неделю ~ Пуассон(λ), λ = a · (1 − exp(−x / b)), где x — бюджет,
# a — «потолок» канала, b — бюджет, на котором канал отдаёт 63% потолка.
#
# В этой практике мы:
# 1. посчитаем апостериор на сетке (у нас всего два параметра — это эталон) и увидим,
#    где ошибается квадратичная аппроксимация;
# 2. напишем алгоритм Метрополиса и подберём шаг;
# 3. напишем простой гамильтонов Монте-Карло (HMC) с аналитическим градиентом;
# 4. посчитаем диагностики сами: трейсы, R-hat, ESS;
# 5. повторим модель в PyMC и сверим ответы.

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
IMG = ROOT / "course" / "tracks" / "bayes" / "images"

import numpy as np
from scipy import stats

from lib import style
from lib.bayes import ess, metropolis, quap

style.setup()

# %% [markdown]
# ## 1. Данные и модель
#
# Механизм порождения данных задан явно: истинный потолок 150 броней в неделю, истинное
# b = 200 тыс. ₽. Бюджеты — от 20 до 200 тыс. ₽: до насыщения «Чемодан» ещё не доходил,
# поэтому потолок по данным виден плохо. Это типичная ситуация с новым каналом.

# %%
TRUE_A, TRUE_B = 150.0, 200.0                       # истина симуляции
MARGIN, PAYBACK = 4_000, 50                         # маржа с брони, ₽; нужно +50 броней в неделю
budget = np.arange(20, 201, 20).astype(float)       # 10 недель, тыс. ₽ в неделю
r = np.random.default_rng(6)
bookings = r.poisson(TRUE_A * (1 - np.exp(-budget / TRUE_B)))
print("Бюджет, тыс. ₽:", budget.astype(int).tolist())
print("Брони за неделю:", bookings.tolist())

# Априоры: потолок и масштаб — логнормальные вокруг типичных для прошлых каналов значений
PRIOR_A = (np.log(150), 0.6)
PRIOR_B = (np.log(250), 0.6)


def log_post(theta):
    """Логарифм ненормированного апостериора; theta = (a, b)."""
    a, b = theta
    if a <= 0 or b <= 0:
        return -np.inf
    lam = a * (1 - np.exp(-budget / b))
    ll = np.sum(bookings * np.log(lam) - lam)
    lp = (-np.log(a) - (np.log(a) - PRIOR_A[0]) ** 2 / (2 * PRIOR_A[1] ** 2)
          - np.log(b) - (np.log(b) - PRIOR_B[0]) ** 2 / (2 * PRIOR_B[1] ** 2))
    return ll + lp


def grad_log_post(theta):
    """Аналитический градиент log_post по (a, b) — нужен для HMC."""
    a, b = theta
    e = np.exp(-budget / b)
    lam = a * (1 - e)
    w = bookings / lam - 1                          # d(лог-правдоподобие)/dλ
    dlam_da = 1 - e
    dlam_db = -a * e * budget / b ** 2
    ga = np.sum(w * dlam_da) - 1 / a - (np.log(a) - PRIOR_A[0]) / (PRIOR_A[1] ** 2 * a)
    gb = np.sum(w * dlam_db) - 1 / b - (np.log(b) - PRIOR_B[0]) / (PRIOR_B[1] ** 2 * b)
    return np.array([ga, gb])


def extra(a, b):
    """Дополнительные брони в неделю при росте бюджета с 200 до 400 тыс. ₽ (NaN вне области b > 0)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    bb = np.where(b > 0, b, np.nan)
    return a * (np.exp(-200 / bb) - np.exp(-400 / bb))


# Проверка градиента конечными разностями
th0, h = np.array([160.0, 230.0]), 1e-5
num = np.array([(log_post(th0 + h * e) - log_post(th0 - h * e)) / (2 * h) for e in np.eye(2)])
print("Градиент аналитический:", grad_log_post(th0).round(5), " численный:", num.round(5))

# %% [markdown]
# ## 2. Эталон на сетке и квадратичная аппроксимация
#
# Два параметра — сетка 500 × 500 ещё работает. Её ответ — эталон, с которым дальше сверяем
# все алгоритмы. Но сначала посчитаем, когда сетка перестаёт работать.

# %%
ag = np.linspace(40, 700, 500)
bg = np.linspace(20, 1500, 500)
AA, BB = np.meshgrid(ag, bg, indexing="ij")
lam_g = AA[..., None] * (1 - np.exp(-budget / BB[..., None]))
lp_g = (np.sum(bookings * np.log(lam_g) - lam_g, axis=-1)
        + stats.lognorm.logpdf(AA, PRIOR_A[1], scale=np.exp(PRIOR_A[0]))
        + stats.lognorm.logpdf(BB, PRIOR_B[1], scale=np.exp(PRIOR_B[0])))
W = np.exp(lp_g - lp_g.max())
W /= W.sum()
grid_mean = np.array([(W * AA).sum(), (W * BB).sum()])
imax = np.unravel_index(W.argmax(), W.shape)
grid_mode = np.array([ag[imax[0]], bg[imax[1]]])
EX_G = extra(AA, BB)
grid_extra = (W * EX_G).sum()
grid_pay = W[EX_G >= PAYBACK].sum()
print(f"Сетка: мода a = {grid_mode[0]:.0f}, b = {grid_mode[1]:.0f}; "
      f"среднее a = {grid_mean[0]:.1f}, b = {grid_mean[1]:.1f}")
sd_a = np.sqrt((W * (AA - grid_mean[0]) ** 2).sum())
sd_b = np.sqrt((W * (BB - grid_mean[1]) ** 2).sum())
corr = (W * (AA - grid_mean[0]) * (BB - grid_mean[1])).sum() / sd_a / sd_b
print(f"Сетка: sd a = {sd_a:.1f}, sd b = {sd_b:.1f}, корреляция a и b = {corr:.2f}")
print(f"Сетка: +броней при 200→400 тыс. ₽ в среднем {grid_extra:.1f}, P(≥ {PAYBACK}) = {grid_pay:.3f}")

# Сколько стоит сетка: даже если одна оценка апостериора занимает 1 мкс
# (у нас — десятки микросекунд), число узлов растёт как 100 в степени числа параметров
for d in [2, 3, 5, 10, 30]:
    nodes = 100.0 ** d
    years = nodes * 1e-6 / 3600 / 24 / 365
    print(f"  {d:2d} параметров, 100 узлов на ось: {nodes:.0e} узлов, ≈ {years:.1e} лет при 1 мкс на узел")

# %%
q = quap(lambda t: -log_post(t), [150, 250], ["a", "b"])
q_s = q.sample(40_000, seed=1)
q_extra = extra(q_s["a"], q_s["b"])
q_ok = q_extra[np.isfinite(q_extra)]               # выборки с b ≤ 0 бессмысленны
print(f"Квадратичная аппроксимация: центр a = {q.mean[0]:.0f}, b = {q.mean[1]:.0f}; "
      f"sd a = {np.sqrt(q.cov[0, 0]):.1f}, sd b = {np.sqrt(q.cov[1, 1]):.1f}")
print(f"Квадратичная аппроксимация: +броней в среднем {q_ok.mean():.1f}, "
      f"P(≥ {PAYBACK}) = {np.mean(q_ok >= PAYBACK):.3f}; "
      f"выборок с невозможным b ≤ 0: {np.sum(q_s['b'] <= 0)} из {len(q_s['b'])}")
print(f"Стандартные отклонения квадратичной аппроксимации вдоль осей эллипса: "
      f"{np.sqrt(np.linalg.eigvalsh(q.cov)).round(1).tolist()}")


def hpd_levels(w, probs):
    """Уровни плотности, внутри которых лежит доля probs массы сетки."""
    s = np.sort(w.ravel())[::-1]
    c = np.cumsum(s)
    return sorted(s[np.searchsorted(c, p)] for p in probs)


LEVELS = hpd_levels(W, [0.5, 0.89, 0.99])


def contours(ax, alpha=1.0):
    ax.contour(AA, BB, W, levels=LEVELS, colors=style.GREY, linewidths=1.1, alpha=alpha)
    ax.set_xlim(60, 420)
    ax.set_ylim(40, 700)
    ax.set_xlabel("a — потолок, броней в неделю")
    ax.set_ylabel("b — масштаб насыщения, тыс. ₽")


# %%
fig, axes = style.figure(1, 2, size=(11, 4.4))
ax = axes[0]
xs = np.linspace(0, 420, 200)
idx = np.random.default_rng(3).choice(W.size, size=40, p=W.ravel())
for i in idx:
    a_, b_ = AA.ravel()[i], BB.ravel()[i]
    ax.plot(xs, a_ * (1 - np.exp(-xs / b_)), color=style.C1, alpha=0.18, lw=1)
ax.plot(xs, TRUE_A * (1 - np.exp(-xs / TRUE_B)), color=style.TRUTH, ls=":", lw=1.4)
ax.scatter(budget, bookings, color=style.INK, s=22, zorder=3)
ax.axvspan(200, 420, color=style.GREY_LIGHT, alpha=0.6, lw=0)
style.label(ax, 210, 15, "бюджетов выше 200\nещё не было", color=style.INK2, va="bottom")
ax.set_xlim(0, 420)
ax.set_ylim(0, 260)
ax.set_xlabel("недельный бюджет, тыс. ₽")
ax.set_ylabel("брони за неделю")
style.title(ax, "Данные и 40 кривых из апостериора", "точки — 10 недель; пунктир — истина симуляции")

ax = axes[1]
contours(ax)
t = np.linspace(0, 2 * np.pi, 200)
L = np.linalg.cholesky(q.cov)
r89 = np.sqrt(stats.chi2.ppf(0.89, 2))
ell = q.mean[:, None] + r89 * L @ np.vstack([np.cos(t), np.sin(t)])
ax.plot(ell[0], ell[1], color=style.C2, lw=2)
ax.scatter(*grid_mean, color=style.C1, s=40, zorder=4)
ax.scatter(TRUE_A, TRUE_B, marker="+", color=style.TRUTH, s=80, zorder=4)
style.label(ax, grid_mean[0] + 12, grid_mean[1] - 10, "среднее апостериора", va="top")
style.label(ax, 255, 285, "эллипс квадратичной\nаппроксимации, 89%", va="top")
style.label(ax, 255, 600, "серые линии — сетка:\n50%, 89%, 99% массы", color=style.INK2, va="top")
style.title(ax, "Апостериор на сетке и квадратичная аппроксимация", "крестик — истина (150; 200)")
style.note(fig, "Данные синтетические. Брони ~ Пуассон(a · (1 − exp(−бюджет / b))).")
style.save(fig, IMG / "b6_problem.png")

# %% [markdown]
# Апостериор — узкий скошенный гребень: данные хорошо знают отношение a / b (наклон в
# начале кривой), но плохо — сам потолок. Квадратичная аппроксимация ставит симметричный
# эллипс в моду и отрезает длинный хвост в сторону большого потолка, а часть её выборок
# вообще уходит в запрещённую область b ≤ 0.
#
# ## 3. Алгоритм Метрополиса своими руками
#
# Стоим в точке θ. Предлагаем соседнюю точку θ' = θ + шум. Если апостериор там выше —
# переходим. Если ниже — переходим с вероятностью p(θ') / p(θ), иначе остаёмся на месте
# (и записываем текущую точку ещё раз). Всё, что нужно, — уметь считать апостериор с
# точностью до константы. Ниже — тот же алгоритм, что в `lib.bayes.metropolis`, в шесть строк.

# %%
def metropolis_by_hand(log_p, start, n_iter, step, seed):
    rr = np.random.default_rng(seed)
    x, lp = np.asarray(start, float), log_p(start)
    chain, acc = np.empty((n_iter, len(x))), 0
    for i in range(n_iter):
        prop = x + rr.normal(0, step, size=len(x))       # 1. предложение: случайный шаг
        lp_prop = log_p(prop)
        if np.log(rr.uniform()) < lp_prop - lp:          # 2. принять с вероятностью min(1, p'/p)
            x, lp, acc = prop, lp_prop, acc + 1
        chain[i] = x                                     # 3. записать текущую точку
    return chain, acc / n_iter


chain_h, acc_h = metropolis_by_hand(log_post, [150, 250], 3000, 20, seed=11)
chain_l, acc_l = metropolis(log_post, [150, 250], 3000, 20, seed=11)
print(f"Своя реализация и lib.bayes.metropolis: доля принятых {acc_h:.3f} и {acc_l:.3f}, "
      f"цепочки совпадают: {np.allclose(chain_h, chain_l)}")

# %%
STEPS = [3, 25, 200]
START = np.array([300.0, 250.0])
runs = {}
for s in STEPS:
    ch, acc = metropolis(log_post, START, 20_000, s, seed=5)
    runs[s] = (ch, acc)
    tail = ch[2000:]
    print(f"шаг {s:3d}: доля принятых {acc:.2f}, ESS(a) по 18 000 шагов = {ess(tail[:, 0]):6.0f}, "
          f"среднее a = {tail[:, 0].mean():.1f} (эталон {grid_mean[0]:.1f})")

fig, axes = style.figure(1, 3, size=(12, 4.2), sharey=True)
for ax, s in zip(axes, STEPS):
    ch, acc = runs[s]
    contours(ax, alpha=0.9)
    seg = ch[:600]
    ax.plot(seg[:, 0], seg[:, 1], color=style.C1, lw=0.9, alpha=0.85)
    ax.scatter(seg[:, 0], seg[:, 1], color=style.C1, s=5, zorder=3)
    ax.scatter(*START, color=style.C2, s=45, zorder=4)
    ax.set_title(f"шаг {s}: принято {style.pct(acc)}", fontsize=11)
    if ax is not axes[0]:
        ax.set_ylabel("")
style.label(axes[0], START[0] + 10, START[1] + 30, "старт", va="bottom")
fig.suptitle("Первые 600 шагов Метрополиса при разном размере шага", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Серые линии — эталонный апостериор на сетке (50%, 89%, 99% массы). Отклонённое предложение — "
                "цепь стоит на месте, точка повторяется.")
style.save(fig, IMG / "b6_metropolis.png")

# %% [markdown]
# Маленький шаг принимается почти всегда, но цепь ползёт по гребню. Огромный шаг почти
# всегда улетает за гребень и отклоняется — цепь стоит. Средний шаг лучше обоих, но
# гребень узкий и длинный, и случайное блуждание всё равно тратит много шагов впустую.
#
# ## 4. Гамильтонов Монте-Карло своими руками
#
# Идея HMC: представить −log p(θ) рельефом, а текущую точку — шайбой. Даём шайбе случайный
# толчок (импульс) и даём ей прокатиться L шагов по законам механики: в «долинах» высокой
# плотности она разгоняется, на «склонах» тормозит. Траектория сама идёт вдоль гребня.
# Интегрируем движение «чехардой» (leapfrog) с шагом ε. Если бы интегрирование было точным,
# полная энергия сохранялась бы и каждое предложение принималось. Ошибку численного
# интегрирования исправляет то же правило Метрополиса — по изменению энергии.

# %%
def leapfrog(theta, p, eps, n_steps):
    """Траектория шайбы: возвращает все точки пути и итоговый импульс."""
    path = [theta.copy()]
    g = grad_log_post(theta)
    for _ in range(n_steps):
        p = p + 0.5 * eps * g
        theta = theta + eps * p
        if theta.min() <= 0:                         # вылетели в запрещённую область
            return np.array(path), p, False
        g = grad_log_post(theta)
        p = p + 0.5 * eps * g
        path.append(theta.copy())
    return np.array(path), p, True


def hmc(start, n_iter, eps, n_steps, seed, max_dH=1000.0):
    """Простейший HMC с единичной матрицей масс. Возвращает цепь, долю принятых, число дивергенций."""
    rr = np.random.default_rng(seed)
    theta = np.asarray(start, float)
    chain = np.empty((n_iter, 2))
    acc = div = 0
    for i in range(n_iter):
        p0 = rr.normal(size=2)
        h0 = -log_post(theta) + 0.5 * p0 @ p0                     # энергия = «высота» + кинетическая
        eps_i = eps * rr.uniform(0.8, 1.2)                         # дрожание шага: против «зацикливания»
        path, p1, ok = leapfrog(theta, p0, eps_i, n_steps)
        h1 = -log_post(path[-1]) + 0.5 * p1 @ p1 if ok else np.inf
        if not np.isfinite(h1) or h1 - h0 > max_dH:               # энергия «взорвалась» — дивергенция
            div += 1
        elif np.log(rr.uniform()) < h0 - h1:
            theta, acc = path[-1], acc + 1
        chain[i] = theta
    return chain, acc / n_iter, div


EPS_OK, EPS_BAD, NSTEP = 1.5, 14.0, 60
rr = np.random.default_rng(21)
fig, axes = style.figure(1, 2, size=(11, 4.4), sharey=True)
theta = np.array([160.0, 230.0])
for k in range(6):                                                # шесть переходов с нормальным ε
    p0 = rr.normal(size=2)
    path, _, _ = leapfrog(theta, p0, EPS_OK, NSTEP)
    axes[0].plot(path[:, 0], path[:, 1], color=style.C1, lw=1.3, alpha=0.9)
    axes[0].scatter(*path[-1], color=style.C1, s=18, zorder=3)
    theta = path[-1]
contours(axes[0], alpha=0.9)
axes[0].scatter(160, 230, color=style.C2, s=45, zorder=4)
style.label(axes[0], 172, 222, "старт", va="top")
style.title(axes[0], f"Шесть переходов HMC, ε = {style.fmt(EPS_OK, 1)}",
            f"по {NSTEP} шагов «чехарды» на переход")

theta = np.array([160.0, 230.0])
p0 = np.array([1.0, -0.5])
path_bad, p_bad, ok_bad = leapfrog(theta, p0, EPS_BAD, NSTEP)
dH_bad = (-log_post(path_bad[-1]) + 0.5 * p_bad @ p_bad) - (-log_post(theta) + 0.5 * p0 @ p0)
contours(axes[1], alpha=0.9)
inside = (path_bad[:, 0] < 420) & (path_bad[:, 1] < 700)
k_out = int(np.argmin(inside)) if not inside.all() else len(path_bad)
shown = path_bad[:k_out]
axes[1].plot(shown[:, 0], shown[:, 1], color=style.C2, lw=1.3, marker="o", ms=3)
if k_out < len(path_bad):
    nxt = path_bad[k_out]
    d = (nxt - shown[-1]) / np.linalg.norm(nxt - shown[-1])
    end = shown[-1] + d * 120
    axes[1].annotate("", xy=end, xytext=shown[-1],
                     arrowprops=dict(arrowstyle="->", color=style.C2, lw=1.5))
    style.label(axes[1], 200, 660, f"после {NSTEP} шагов: a ≈ {style.fmt(path_bad[-1, 0], 0)},\n"
                f"b ≈ {style.fmt(path_bad[-1, 1], 0)}; энергия выросла на {style.fmt(dH_bad, 0)}", va="top")
axes[1].scatter(160, 230, color=style.C2, s=45, zorder=4)
style.title(axes[1], f"Тот же старт, слишком большой шаг ε = {style.fmt(EPS_BAD, 0)}",
            "траектория раскачивается поперёк гребня и улетает")
axes[1].set_ylabel("")
fig.suptitle("Траектории гамильтонова Монте-Карло", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Серые линии — эталонный апостериор на сетке. Справа ошибка интегрирования растёт без предела — "
                "это и есть дивергенция.")
style.save(fig, IMG / "b6_hmc.png")
print(f"Большой шаг ε = {EPS_BAD}: шагов внутри рисунка {k_out} из {len(path_bad)}; "
      f"конец траектории a = {path_bad[-1, 0]:.0f}, b = {path_bad[-1, 1]:.0f}; рост энергии ΔH = {dH_bad:.0f}")

# %%
for eps in [EPS_OK, 5.0, 10.0, EPS_BAD]:
    ch, acc, div = hmc([160, 230], 300, eps, NSTEP, seed=8)
    print(f"HMC ε = {eps:>4}: доля принятых {acc:.2f}, дивергенций {div} из 300")

# %% [markdown]
# Слишком большой шаг ε ломает интегрирование: энергия на траектории растёт без предела,
# предложение отклоняется, и это помечается как **дивергенция**. В реальных моделях
# дивергенции появляются там, где апостериор резко меняет кривизну (узкие «воронки»
# многоуровневых моделей, Б8): шаг, хороший для широкой части, слишком велик для узкой.
# Это сигнал, что часть апостериора цепь не может исследовать.
#
# ## 5. Диагностика: трейсы, R-hat, ESS
#
# Запустим по 4 цепи из разных стартов: Метрополис с маленьким шагом и короткой цепью
# (плохой случай) и HMC (хороший). R-hat сравнивает разброс между цепями и внутри цепей:
# если цепи исследуют одно и то же, отношение ≈ 1. ESS — сколько независимых выборок
# стоит за автокоррелированной цепью.

# %%
def split_rhat(chains):
    """Классический split-R-hat: chains — массив (число цепей, длина)."""
    chains = np.asarray(chains)
    half = chains.shape[1] // 2
    c = np.vstack([chains[:, :half], chains[:, half:2 * half]])
    n = c.shape[1]
    w = c.var(axis=1, ddof=1).mean()                 # средняя дисперсия внутри цепей
    b = n * c.mean(axis=1).var(ddof=1)               # разброс средних между цепями
    var_plus = (n - 1) / n * w + b / n
    return np.sqrt(var_plus / w)


STARTS = np.array([[100, 120], [320, 600], [200, 330], [130, 160]], float)
N_MET, N_HMC = 1000, 1500
met = np.stack([metropolis(log_post, s, N_MET, 3, seed=40 + i)[0] for i, s in enumerate(STARTS)])
hmc_runs = [hmc(s, N_HMC, EPS_OK, NSTEP, seed=50 + i) for i, s in enumerate(STARTS)]
hm = np.stack([h[0] for h in hmc_runs])
hmc_acc = np.mean([h[1] for h in hmc_runs])
hmc_div = sum(h[2] for h in hmc_runs)

met_good = np.stack([metropolis(log_post, s, 10_000, 25, seed=60 + i)[0][2000:] for i, s in enumerate(STARTS)])

diag = {}
for name, arr in [("Метрополис, шаг 3", met), ("Метрополис, шаг 25", met_good), ("HMC", hm[:, 200:])]:
    rh = split_rhat(arr[:, :, 0])
    e = sum(ess(c[:, 0]) for c in arr)
    diag[name] = (rh, e, arr.shape[0] * arr.shape[1])
    print(f"{name:<20} R-hat(a) = {rh:.3f}, ESS(a) = {e:6.0f} из {arr.shape[0] * arr.shape[1]} выборок, "
          f"среднее a = {arr[:, :, 0].mean():.1f}")
print(f"HMC: доля принятых {hmc_acc:.2f}, дивергенций {hmc_div}")

# %%
fig, axes = style.figure(2, 1, size=(10, 5.6), sharey=True)
cols = [style.C1, style.C2, style.C3, style.GREY]
for ax, arr, name in [(axes[0], met, "Метрополис, шаг 3"), (axes[1], hm, "HMC")]:
    for c, col in zip(arr, cols):
        ax.plot(c[:1000, 0], color=col, lw=0.8, alpha=0.9)
    ax.axhline(grid_mean[0], color=style.TRUTH, ls=":", lw=1.2)
    rh, e, _ = diag[name] if name in diag else diag["HMC"]
    ax.set_title(f"{name}: R-hat = {style.fmt(rh, 2)}, ESS = {style.fmt(e, 0)}", fontsize=11)
    ax.set_ylabel("потолок a")
    ax.set_ylim(60, 420)
axes[1].set_xlabel("итерация")
fig.suptitle("Трейсы четырёх цепей из разных стартов", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Точечная линия — среднее эталонного апостериора на сетке. Показаны первые 1000 итераций; "
                "для HMC R-hat и ESS посчитаны по итерациям 200–1500.")
style.save(fig, IMG / "b6_traces.png")

# %% [markdown]
# Сверху — четыре «червяка», каждый в своём месте: цепи не встретились, R-hat далеко от 1.
# Снизу — «мохнатые гусеницы», наложенные друг на друга: цепи смешались.
#
# ## 6. Та же модель в PyMC
#
# В работе HMC руками не пишут. PyMC использует вариант HMC (NUTS), который сам подбирает
# длину траектории, шаг ε и масштаб по каждому параметру во время разогрева (tune), считает
# градиенты автоматически и сразу выдаёт R-hat, ESS и число дивергенций.

# %%
pm_ok = True
try:
    import arviz as az
    import pymc as pm
except ImportError:                       # без PyMC практика всё равно доходит до конца
    pm_ok = False
    print("PyMC не установлен — раздел 6 пропущен.")

if pm_ok:
    t0 = time.time()
    with pm.Model() as model:
        a = pm.LogNormal("a", mu=PRIOR_A[0], sigma=PRIOR_A[1])
        b = pm.LogNormal("b", mu=PRIOR_B[0], sigma=PRIOR_B[1])
        pm.Poisson("y", mu=a * (1 - pm.math.exp(-budget / b)), observed=bookings)
        idata = pm.sample(1000, tune=1000, chains=4, cores=1, progressbar=False, random_seed=6)
    print(f"PyMC: {time.time() - t0:.0f} с вместе с компиляцией")
    print(az.summary(idata, var_names=["a", "b"]))
    pm_a = idata.posterior["a"].values
    pm_b = idata.posterior["b"].values
    pm_div = int(idata.sample_stats["diverging"].values.sum())
    print(f"PyMC: дивергенций {pm_div}; свой split-R-hat(a) = {split_rhat(pm_a):.3f}")
    pm_extra = extra(pm_a, pm_b).ravel()

# %% [markdown]
# ## 7. Вариационный вывод: быстро и слишком уверенно
#
# Вместо выборки ищем ближайшее к апостериору распределение из простого семейства: максимизируем
# среднее по q от log p(θ, данные) плюс энтропию q. Семейств два: нормальное с независимыми
# параметрами и нормальное с любой корреляцией. Работаем в координатах (log a, log b).

# %%
from scipy.optimize import minimize

node, wt = np.polynomial.hermite_e.hermegauss(20)             # узлы для среднего по нормальному шуму
E1, E2 = np.meshgrid(node, node, indexing="ij")
NOISE = np.column_stack([E1.ravel(), E2.ravel()])
WT = np.outer(wt, wt).ravel() / wt.sum() ** 2


def log_post_log(u):
    """log_post в координатах u = (log a, log b): с якобианом перехода."""
    return log_post(np.exp(u)) + u.sum()


def neg_elbo(par, full):
    L_ = np.array([[np.exp(par[2]), 0], [par[4] if full else 0.0, np.exp(par[3])]])
    pts = par[:2] + NOISE @ L_.T
    return -(WT @ np.array([log_post_log(u) for u in pts]) + par[2] + par[3])


vi = {}
for name, full in [("независимые параметры", False), ("с корреляцией", True)]:
    t0 = time.time()
    res = minimize(neg_elbo, np.r_[np.log([150, 250]), -2, -2, [0.1] if full else []], args=(full,), method="L-BFGS-B")
    L_ = np.array([[np.exp(res.x[2]), 0], [res.x[4] if full else 0.0, np.exp(res.x[3])]])
    s = np.exp(res.x[:2] + np.random.default_rng(4).normal(size=(40_000, 2)) @ L_.T)
    e = extra(*s.T)
    vi[name] = (res.x[:2], L_ @ L_.T, e)
    print(f"вариационный вывод, {name}: {time.time() - t0:.1f} с, sd a = {s[:, 0].std():.1f}, sd b = {s[:, 1].std():.1f} "
          f"(эталон {sd_a:.1f} и {sd_b:.1f}); +броней {e.mean():.1f}, 89% от {np.quantile(e, 0.055):.1f} до {np.quantile(e, 0.945):.1f}, "
          f"P(≥ {PAYBACK}) = {np.mean(e >= PAYBACK):.3f}")
order_g = np.argsort(EX_G.ravel()); cum = np.cumsum(W.ravel()[order_g])
print(f"эталон: 89% от {EX_G.ravel()[order_g][np.searchsorted(cum, 0.055)]:.1f} до {EX_G.ravel()[order_g][np.searchsorted(cum, 0.945)]:.1f}")

fig, axes = style.figure(1, 2, size=(11, 4.4))
ax = axes[0]
WL = W * AA * BB                                              # плотность в логарифмических координатах
top = np.argsort(-WL.ravel())                                 # уровни, внутри которых лежит 50 и 89% массы
mass = np.cumsum(W.ravel()[top])
lv = [WL.ravel()[top][np.searchsorted(mass, q_)] for q_ in (0.89, 0.5)]
ax.contour(np.log(AA), np.log(BB), WL, levels=lv, colors=style.GREY, linewidths=1.4)
for (name, (m_, C_, _)), c in zip(vi.items(), (style.C2, style.C1)):
    ell = m_[:, None] + r89 * np.linalg.cholesky(C_) @ np.vstack([np.cos(t), np.sin(t)])
    ax.plot(ell[0], ell[1], color=c, lw=2, label=name)
ax.set_xlim(np.log(80), np.log(420)); ax.set_ylim(np.log(70), np.log(900))
ax.set_xticks(np.log([100, 150, 200, 300, 400]), [100, 150, 200, 300, 400])
ax.set_yticks(np.log([100, 200, 400, 800]), [100, 200, 400, 800])
ax.set_xlabel("a — потолок, броней в неделю (лог-шкала)")
ax.set_ylabel("b — масштаб насыщения, тыс. ₽ (лог-шкала)")
ax.legend(loc="upper left")
style.title(ax, "Апостериор и два приближения", "серое — сетка, 50 и 89% массы; цветное — эллипсы 89%")
ax = axes[1]
xx_ = np.linspace(0, 120, 400)
bins_ = np.linspace(0, 120, 61); mid_ = (bins_[1:] + bins_[:-1]) / 2
d_, _ = np.histogram(EX_G.ravel(), bins=bins_, weights=W.ravel(), density=True)
ax.plot(mid_, d_, color=style.TRUTH, ls="--", lw=1.6, label="сетка")
for (name, (_, _, e)), c in zip(vi.items(), (style.C2, style.C1)):
    ax.plot(xx_, stats.gaussian_kde(e[:8000])(xx_), color=c, label=name)
ax.axvline(PAYBACK, color=style.INK2, ls="--", lw=1.2)
ax.set_yticks([]); ax.set_xlim(0, 120); ax.set_ylim(0)
ax.set_xlabel("дополнительные брони в неделю")
ax.legend(loc="upper right")
style.title(ax, "Прирост броней", "вертикальный пунктир — окупаемость, +50")
style.save(fig, IMG / "b6_vi.png")

# %% [markdown]
# ## 8. Ответ маркетингу и сверка методов

# %%
hmc_s = hm[:, 200:].reshape(-1, 2)
met_s = met_good.reshape(-1, 2)
answers = {
    "сетка (эталон)": (grid_extra, grid_pay),
    "квадратичная аппроксимация": (q_ok.mean(), np.mean(q_ok >= PAYBACK)),
    "Метрополис, шаг 25": (extra(*met_s.T).mean(), np.mean(extra(*met_s.T) >= PAYBACK)),
    "свой HMC": (extra(*hmc_s.T).mean(), np.mean(extra(*hmc_s.T) >= PAYBACK)),
}
for name in vi:
    answers[f"вариационный, {name}"] = (vi[name][2].mean(), np.mean(vi[name][2] >= PAYBACK))
if pm_ok:
    answers["PyMC (NUTS)"] = (pm_extra.mean(), np.mean(pm_extra >= PAYBACK))
print("\nМетод                          +броней в неделю   P(окупится)")
for k, (m, p) in answers.items():
    print(f"{k:<30} {m:10.1f}         {p:6.3f}")
true_extra = extra(TRUE_A, TRUE_B)
print(f"Истина симуляции: +{true_extra:.1f} броней в неделю")
lo, hi = np.quantile(extra(*hmc_s.T), [0.055, 0.945])
print(f"HMC: 89%-й интервал для +броней: {lo:.1f} … {hi:.1f}")

# %%
fig, ax = style.figure(size=(9, 4.2))
bins = np.linspace(0, 120, 61)
centers = (bins[1:] + bins[:-1]) / 2
xx = np.linspace(0, 120, 400)
dens_grid, _ = np.histogram(EX_G.ravel(), bins=bins, weights=W.ravel(), density=True)
ax.plot(centers, dens_grid, color=style.TRUTH, ls="--", lw=1.6)
for vals, col, lw in [(q_ok, style.C2, 2.0), (extra(*hmc_s.T), style.C1, 2.0)]:
    ax.plot(xx, stats.gaussian_kde(vals)(xx), color=col, lw=lw)
if pm_ok:
    ax.plot(xx, stats.gaussian_kde(pm_extra)(xx), color=style.C3, lw=1.4)
ax.axvline(PAYBACK, color=style.INK2, ls="--", lw=1.2)
style.label(ax, PAYBACK + 1.5, ax.get_ylim()[1] * 0.95, "окупаемость: +50 броней", color=style.INK2, va="top")
ymax = ax.get_ylim()[1]
style.label(ax, 8, ymax * 0.93, "квадратичная\nаппроксимация:\nхвост отрезан", va="top")
style.label(ax, 66, ymax * 0.42, "сетка, свой HMC и PyMC\nсовпадают", va="top")
ax.set_xlim(0, 120)
ax.set_yticks([])
ax.set_xlabel("дополнительные брони в неделю при бюджете 400 тыс. ₽ вместо 200")
style.title(ax, "Апостериор прироста броней по четырём методам",
            "пунктир — сетка, синий — свой HMC, бирюзовый — PyMC, оранжевый — квадратичная аппроксимация")
style.note(fig, "Данные синтетические; истинный прирост в симуляции — " + style.fmt(true_extra, 1) + " броней.")
style.save(fig, IMG / "b6_answer.png")

# %% [markdown]
# ## Задания
#
# 1. Найдите шаг Метрополиса, при котором ESS(a) на 18 000 шагах максимален. Какая при этом
#    доля принятых предложений?
# 2. Перепараметризуйте модель: вместо (a, b) сэмплируйте (log a, log(a / b)). Как изменились
#    форма апостериора и доля принятых шагов Метрополиса с тем же шагом?
# 3. В своём HMC увеличивайте ε от 1,5 до 8. При каком ε появляются первые дивергенции и что
#    при этом происходит с долей принятых?
# 4. Добавьте в данные две недели с бюджетом 350 и 400 тыс. ₽ (сгенерируйте брони из истинной
#    модели). Как изменились форма апостериора и вероятность окупаемости?
