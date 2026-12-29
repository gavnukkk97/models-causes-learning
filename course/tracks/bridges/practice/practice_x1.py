"""Практика Х1. Регуляризация = априор.

Запуск из корня репозитория: python course/tracks/bridges/practice/practice_x1.py
Рисунки сохраняются в course/tracks/bridges/images/.
"""

# %% [markdown]
# # Х1. Регуляризация = априор
#
# «Чемодан» прогнозирует недельный спрос на направление по 25 признакам: цены конкурентов,
# поисковый интерес, праздники, погода, реклама и т. п. Истории — 40 недель. Признаков почти
# столько же, сколько наблюдений, и обычная регрессия подгоняется под шум.
#
# Во второй части — конверсия в бронь по 60 городам вылета, где у половины городов
# всего несколько десятков посетителей в месяц.
#
# В этой практике мы:
# 1. покажем численно, что гребневая регрессия (L2-штраф) — это мода апостериора
#    при нормальном априоре на веса, и λ = σ²/τ²;
# 2. так же сопоставим L1-штраф и априор Лапласа;
# 3. увидим, что затухание весов в градиентном спуске приводит к тому же решению;
# 4. сравним траекторию градиентного спуска с путём гребневой регрессии: ранняя остановка —
#    неявная регуляризация;
# 5. посмотрим на частичное заимствование по городам как на штраф, силу которого
#    подбирают сами данные.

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
IMG = ROOT / "course" / "tracks" / "bridges" / "images"

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold

from lib import style
from lib.world import logistic, logit

style.setup()

# %% [markdown]
# ## 1. Данные: 40 недель, 25 признаков
#
# Спрос и признаки стандартизованы (среднее 0, стандартное отклонение 1), поэтому константы
# в модели нет. Признаки умеренно связаны между собой (соседние — с корреляцией 0,5), как
# цены конкурентов или поисковый интерес к похожим направлениям. Истинные веса берём
# из нормального распределения с разбросом τ = 0,3: каждый признак сдвигает спрос немного,
# а вместе они объясняют заметную долю колебаний. Шум недели σ = 1.

# %%
SIGMA = 1.0        # шум недельного спроса (в стандартных отклонениях)
TAU_TRUE = 0.3     # истинный разброс весов: в жизни его никто не знает
P, N_TRAIN, N_NEW = 25, 40, 5_000

r = np.random.default_rng(11)
corr = 0.5 ** np.abs(np.subtract.outer(np.arange(P), np.arange(P)))
chol = np.linalg.cholesky(corr)


def make_X(n, rng):
    return rng.normal(size=(n, P)) @ chol.T


w_true = r.normal(0, TAU_TRUE, P)
X = make_X(N_TRAIN, r)
y = X @ w_true + r.normal(0, SIGMA, N_TRAIN)
X_new = make_X(N_NEW, r)                       # «новые недели»: на них проверяем прогноз
y_new = X_new @ w_true + r.normal(0, SIGMA, N_NEW)


def ridge(X, y, lam):
    """Гребневая регрессия: минимум ||y − Xw||² + λ·||w||²."""
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def rmse(X, y, w):
    return float(np.sqrt(np.mean((y - X @ w) ** 2)))


w_ols = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"МНК без штрафа: RMSE на обучении {rmse(X, y, w_ols):.3f}, на новых неделях {rmse(X_new, y_new, w_ols):.3f}")
print(f"  наибольший |вес| {np.abs(w_ols).max():.2f} при истинном {np.abs(w_true).max():.2f}")
print(f"Истинные веса: RMSE на новых неделях {rmse(X_new, y_new, w_true):.3f} (предел — шум σ = {SIGMA})")
print(f"Прогноз средним (все веса 0): RMSE на новых неделях {rmse(X_new, y_new, np.zeros(P)):.3f}")

# %% [markdown]
# ## 2. L2-штраф = нормальный априор
#
# Байесовская модель: y ~ Normal(Xw, σ), каждый вес w_k ~ Normal(0, τ). Минус логарифм
# апостериора с точностью до константы:
#
#   (1 / 2σ²) · Σ(y − Xw)² + (1 / 2τ²) · Σ w².
#
# Умножим на 2σ² — точка минимума не сдвинется: Σ(y − Xw)² + (σ²/τ²) · Σ w².
# Это и есть функция потерь гребневой регрессии с λ = σ²/τ². Проверим численно тремя
# способами: оптимизатором по минус логарифму апостериора, гребневой регрессией из sklearn
# и точной формулой апостериорного среднего (для нормальной модели мода и среднее совпадают).

# %%
def neg_log_post(w, tau):
    return 0.5 * np.sum((y - X @ w) ** 2) / SIGMA**2 + 0.5 * np.sum(w**2) / tau**2


def grad_neg_log_post(w, tau):
    return -X.T @ (y - X @ w) / SIGMA**2 + w / tau**2


print(" τ      λ = σ²/τ²   |MAP − Ridge|   |среднее апостериора − Ridge|")
for tau in [0.1, 0.3, 1.0, 3.0]:
    lam = SIGMA**2 / tau**2
    w_map = optimize.minimize(neg_log_post, np.zeros(P), args=(tau,), jac=grad_neg_log_post,
                              method="BFGS", options={"gtol": 1e-11}).x
    w_skl = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
    A = X.T @ X / SIGMA**2 + np.eye(P) / tau**2
    w_post = np.linalg.solve(A, X.T @ y / SIGMA**2)
    print(f"{tau:4.1f}  {lam:9.2f}     {np.abs(w_map - w_skl).max():.1e}         {np.abs(w_post - w_skl).max():.1e}")

# %% [markdown]
# Совпадение до машинной точности: гребневая регрессия с λ = σ²/τ² — это мода (и среднее)
# апостериора при нормальном априоре шириной τ. Узкий априор (τ = 0,1) — сильный штраф
# (λ = 100), широкий (τ = 3) — почти МНК.
#
# Теперь путь: как меняются веса и ошибки, когда априор сужается.

# %%
taus = np.logspace(-2, 1.3, 70)
lams = SIGMA**2 / taus**2
W_path = np.array([ridge(X, y, l) for l in lams])
err_tr = np.array([rmse(X, y, w) for w in W_path])
err_new = np.array([rmse(X_new, y_new, w) for w in W_path])

# Кросс-валидация по 5 группам недель — так λ выбирают на практике
kf = KFold(5, shuffle=True, random_state=0)
cv = np.zeros(len(lams))
for tr, te in kf.split(X):
    for i, l in enumerate(lams):
        cv[i] += np.sum((y[te] - X[te] @ ridge(X[tr], y[tr], l)) ** 2)
i_cv = int(np.argmin(cv))
lam_cv, tau_cv = lams[i_cv], taus[i_cv]
w_cv = W_path[i_cv]

# Эмпирический байес: τ и σ по максимуму правдоподобия y ~ Normal(0, σ²I + τ²XXᵀ)
def neg_marg(theta):
    s, t = np.exp(theta)
    C = s**2 * np.eye(N_TRAIN) + t**2 * X @ X.T
    return -stats.multivariate_normal(np.zeros(N_TRAIN), C).logpdf(y)


s_eb, t_eb = np.exp(optimize.minimize(neg_marg, np.log([1.0, 0.5]), method="Nelder-Mead").x)
lam_eb = s_eb**2 / t_eb**2
lam_bayes = SIGMA**2 / TAU_TRUE**2

i_best = int(np.argmin(err_new))
print(f"Лучший τ по новым неделям: {taus[i_best]:.3f} (λ = {lams[i_best]:.1f}), RMSE {err_new[i_best]:.3f}")
print(f"Кросс-валидация: τ = {tau_cv:.3f}, λ = {lam_cv:.1f}; RMSE на обучении {err_tr[i_cv]:.3f}, на новых {err_new[i_cv]:.3f}")
print(f"Эмпирический байес: σ̂ = {s_eb:.2f}, τ̂ = {t_eb:.3f}, λ = {lam_eb:.1f}; RMSE на новых {rmse(X_new, y_new, ridge(X, y, lam_eb)):.3f}")
print(f"Истинный мир: σ²/τ² = {lam_bayes:.1f}; RMSE на новых {rmse(X_new, y_new, ridge(X, y, lam_bayes)):.3f}")
print(f"Наибольший |вес| при λ по CV: {np.abs(w_cv).max():.2f}")

# %%
top = np.argsort(-np.abs(w_true))[:3]
fig, axes = style.figure(1, 2, size=(10, 4.0))
ax = axes[0]
for k in range(P):
    if k not in top:
        ax.plot(taus, W_path[:, k], color=style.GREY, lw=1)
for k, c in zip(top, [style.C1, style.C2, style.C3]):
    ax.plot(taus, W_path[:, k], color=c, lw=2)
    ax.plot([taus[-1] * 1.25], [w_true[k]], marker="<", color=c, markeredgecolor=style.INK, ms=7, clip_on=False)
ax.axvline(tau_cv, color=style.INK2, lw=1, ls="--")
style.label(ax, tau_cv * 1.1, ax.get_ylim()[1] * 0.92, "выбор\nкросс-валидации", color=style.INK2, va="top")
ax.set_xscale("log")
ax.set_xlabel("ширина априора τ   (λ = σ²/τ²)")
ax.set_ylabel("вес признака")
ax.set_title("Веса стягиваются к нулю при узком априоре", fontsize=11)

ax = axes[1]
ax.plot(taus, err_tr, color=style.GREY)
ax.plot(taus, err_new, color=style.C1)
ax.axhline(SIGMA, color=style.TRUTH, lw=1, ls=":")
ax.axvline(tau_cv, color=style.INK2, lw=1, ls="--")
ax.axvline(TAU_TRUE, color=style.TRUTH, lw=1, ls=":")
style.label(ax, taus[-1], err_tr[-1] + 0.03, "на обучении", ha="right", va="bottom")
style.label(ax, taus[-1], err_new[-1] - 0.03, "на новых неделях", ha="right", va="top")
style.label(ax, 0.011, SIGMA - 0.02, "шум σ: предел", color=style.INK2, va="top")
style.label(ax, tau_cv * 0.9, 1.72, "кросс-\nвалидация", color=style.INK2, ha="right", va="top")
style.label(ax, TAU_TRUE * 1.1, SIGMA + 0.02, "истинный τ", color=style.INK2, ha="left", va="bottom")
ax.set_xscale("log")
ax.set_xlabel("ширина априора τ")
ax.set_ylabel("RMSE, ст. откл. спроса")
ax.set_title("Ошибка на обучении и на новых неделях", fontsize=11)
fig.suptitle("Гребневая регрессия как мода апостериора при априоре Normal(0, τ)", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, f"40 недель, 25 признаков, seed 11. Слева: цветом три самых сильных признака, треугольник того же цвета — "
                "их истинный вес. Данные синтетические.")
style.save(fig, IMG / "x1_ridge_path.png")

# %% [markdown]
# ## 3. L1-штраф = априор Лапласа
#
# Априор Лапласа: плотность ∝ exp(−|w| / b). Минус логарифм апостериора:
# (1 / 2σ²) · Σ(y − Xw)² + (1 / b) · Σ|w|. Умножим на σ²/n — получим функцию потерь
# лассо в записи sklearn, (1 / 2n) · Σ(y − Xw)² + α · Σ|w|, с α = σ² / (n·b).
# Модуль недифференцируем в нуле, поэтому моду ищем проксимальным градиентом (FISTA).

# %%
def lasso_map(X, y, b, iters=20_000):
    """Мода апостериора при априоре Лапласа(0, b): FISTA по минус логарифму апостериора."""
    Lc = np.linalg.eigvalsh(X.T @ X).max() / SIGMA**2
    w = z = np.zeros(X.shape[1]); t = 1.0
    for _ in range(iters):
        g = -X.T @ (y - X @ z) / SIGMA**2
        v = z - g / Lc
        w_new = np.sign(v) * np.maximum(np.abs(v) - 1 / (b * Lc), 0)   # мягкий порог
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + (t - 1) / t_new * (w_new - w)
        w, t = w_new, t_new
    return w


b = TAU_TRUE / np.sqrt(2)          # та же дисперсия, что у Normal(0, 0,3): Var = 2b²
w_lmap = lasso_map(X, y, b)
w_lskl = Lasso(alpha=SIGMA**2 / (N_TRAIN * b), fit_intercept=False, tol=1e-12, max_iter=200_000).fit(X, y).coef_
print(f"Лаплас b = {b:.3f}: α = σ²/(n·b) = {SIGMA**2 / (N_TRAIN * b):.3f}; |MAP − Lasso| = {np.abs(w_lmap - w_lskl).max():.1e}")
print(f"Нулевых весов в моде: {int(np.sum(w_lmap == 0))} из {P}")

# %% [markdown]
# Какой штраф лучше — зависит от того, какой априор ближе к правде. Сравним два мира
# с одинаковой суммарной силой признаков: «плотный» (все 25 весов малы, как выше)
# и «разреженный» (5 заметных весов, остальные ровно ноль). Силу штрафа в обоих случаях
# выбираем кросс-валидацией.

# %%
def cv_choose(X, y, fit, grid):
    scores = np.zeros(len(grid))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        for i, g in enumerate(grid):
            scores[i] += np.sum((y[te] - X[te] @ fit(X[tr], y[tr], g)) ** 2)
    return grid[int(np.argmin(scores))]


def lasso_fit(X, y, a):
    return Lasso(alpha=a, fit_intercept=False, max_iter=50_000).fit(X, y).coef_


r2 = np.random.default_rng(12)
w_sparse = np.zeros(P)
w_sparse[r2.choice(P, 5, replace=False)] = r2.choice([-1, 1], 5) * np.sqrt(np.sum(w_true**2) / 5)
worlds = {"плотный": w_true, "разреженный": w_sparse}
lasso_grid = np.logspace(-3, 0, 40)
fits = {}
print("\nмир            RMSE на новых: МНК   гребневая   лассо   (нулей у лассо)")
for name, wt in worlds.items():
    yw = X @ wt + r2.normal(0, SIGMA, N_TRAIN)
    ynw = X_new @ wt + r2.normal(0, SIGMA, N_NEW)
    w_o = np.linalg.lstsq(X, yw, rcond=None)[0]
    w_r = ridge(X, yw, cv_choose(X, yw, ridge, lams))
    w_l = lasso_fit(X, yw, cv_choose(X, yw, lasso_fit, lasso_grid))
    fits[name] = (wt, w_r, w_l)
    print(f"{name:<14} {rmse(X_new, ynw, w_o):10.3f} {rmse(X_new, ynw, w_r):10.3f} {rmse(X_new, ynw, w_l):8.3f}"
          f"   ({int(np.sum(w_l == 0))})")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]
grid_w = np.linspace(-1.2, 1.2, 601)
ax.plot(grid_w, stats.norm.pdf(grid_w, 0, TAU_TRUE), color=style.C1)
ax.plot(grid_w, stats.laplace.pdf(grid_w, 0, b), color=style.C2)
style.label(ax, 0.3, stats.norm.pdf(0.3, 0, TAU_TRUE) + 0.12, "нормальный → L2", ha="left")
style.label(ax, 0.08, stats.laplace.pdf(0, 0, b) * 0.97, "Лапласа → L1", ha="left")
ax.set_yticks([])
ax.set_xlabel("вес признака")
ax.set_title("Два априора одной дисперсии", fontsize=11)

ax = axes[1]
wt, w_r, w_l = fits["разреженный"]
order = np.argsort(wt)
xs = np.arange(P)
ax.axhline(0, color=style.GREY, lw=0.8)
ax.scatter(xs, w_r[order], color=style.C1, s=22, zorder=3, label="гребневая (L2)")
ax.scatter(xs, w_l[order], color=style.C2, s=22, marker="D", zorder=3, label="лассо (L1)")
ax.scatter(xs, wt[order], color=style.TRUTH, s=60, marker="_", linewidths=2, zorder=4, label="истинный вес")
ax.legend(loc="upper left")
ax.set_xticks([])
ax.set_xlabel("25 признаков, упорядочены по истинному весу")
ax.set_ylabel("вес признака")
ax.set_title("Разреженный мир: оценки весов", fontsize=11)
fig.suptitle("L1 и L2: разные априоры — разные оценки", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Справа: 5 заметных признаков, 20 нулевых; сила штрафа выбрана кросс-валидацией. Данные синтетические.")
style.save(fig, IMG / "x1_l1_l2.png")

# %% [markdown]
# ## 4. Затухание весов в градиентном спуске
#
# В нейросетях функцию потерь обычно пишут как среднее, L = (1/n) · Σ(y − Xw)², а штраф
# встраивают в шаг: w ← w − η · (∇L + λ_wd · w). Это затухание весов (weight decay): каждый
# шаг немного сжимает веса к нулю. В точке остановки ∇L + λ_wd · w = 0, то есть
# (XᵀX + n·λ_wd/2 · I) · w = Xᵀy — гребневая регрессия с λ = n·λ_wd / 2.
# Значит, затухание λ_wd соответствует априору шириной τ = √(2σ² / (n·λ_wd)).

# %%
lam_wd = 2 * SIGMA**2 / (N_TRAIN * TAU_TRUE**2)      # подобрано под τ = 0,3 при n = 40
w = np.zeros(P)
eta = 0.05
for _ in range(20_000):
    grad = 2 / N_TRAIN * X.T @ (X @ w - y)
    w = w - eta * (grad + lam_wd * w)
w_target = ridge(X, y, N_TRAIN * lam_wd / 2)
print(f"Затухание весов λ_wd = {lam_wd:.3f}: соответствует λ = {N_TRAIN * lam_wd / 2:.1f}; "
      f"|спуск − гребневая| = {np.abs(w - w_target).max():.1e}")
for n in [40, 400, 4000]:
    print(f"  тот же λ_wd при n = {n:5d} — это априор шириной τ = {np.sqrt(2 * SIGMA**2 / (n * lam_wd)):.3f}")

# %% [markdown]
# Ловушка видна в последних строках: в «средней» записи потерь одно и то же затухание
# при большем n означает всё более узкий априор. Переносить λ_wd между задачами разного
# размера — значит незаметно менять априор.
#
# ## 5. Ранняя остановка — неявная регуляризация
#
# Запустим обычный градиентный спуск без всякого штрафа из нуля. После t шагов с шагом η
# компонента весов вдоль направления с кривизной s сжата множителем 1 − (1 − ηs)^t,
# у гребневой регрессии — множителем s / (s + λ). При λ ≈ 1 / (ηt) эти множители близки:
# направления с большой кривизной спуск проходит быстро, с малой — медленно, и ровно их
# гребневая регрессия сжимает сильнее всего. Сначала посмотрим на двух признаках.

# %%
r3 = np.random.default_rng(5)
n2 = 30
c2 = np.array([[1, 0.9], [0.9, 1]])
X2 = r3.normal(size=(n2, 2)) @ np.linalg.cholesky(c2).T     # два сильно связанных признака
w2_true = np.array([0.6, 0.2])
y2 = X2 @ w2_true + r3.normal(0, SIGMA, n2)
w2_ols = np.linalg.solve(X2.T @ X2, X2.T @ y2)
ridge_curve = np.array([ridge(X2, y2, l) for l in np.logspace(4, -3, 300)])
s_max2 = np.linalg.eigvalsh(X2.T @ X2).max()
eta2 = 0.1 / s_max2
w = np.zeros(2); gd_curve = [w.copy()]
for t in range(1, 20_001):
    w = w + eta2 * X2.T @ (y2 - X2 @ w)        # шаг по ½·Σ(y − Xw)², без штрафа
    gd_curve.append(w.copy())
gd_curve = np.array(gd_curve)
dist = [np.min(np.linalg.norm(ridge_curve - p, axis=1)) for p in gd_curve[::50]]
print(f"Два признака: МНК ({w2_ols[0]:.2f}; {w2_ols[1]:.2f}), истина ({w2_true[0]}; {w2_true[1]})")
print(f"  наибольшее расстояние от траектории спуска до пути гребневой регрессии: {max(dist):.3f} "
      f"(длина пути {np.linalg.norm(w2_ols):.2f})")

# %% [markdown]
# Теперь 25 признаков: ошибка на новых неделях по ходу спуска против ошибки гребневой
# регрессии с λ = 1 / (ηt).

# %%
s_max = np.linalg.eigvalsh(X.T @ X).max()
eta = 1.0 / s_max
checkpoints = np.unique(np.round(np.logspace(0, 5, 120)).astype(int))
w = np.zeros(P); t_prev = 0
gd_err, gd_w = [], []
for t in checkpoints:
    for _ in range(t - t_prev):
        w = w + eta * X.T @ (y - X @ w)
    t_prev = t
    gd_err.append(rmse(X_new, y_new, w)); gd_w.append(w.copy())
gd_err = np.array(gd_err)
rd_err = np.array([rmse(X_new, y_new, ridge(X, y, 1 / (eta * t))) for t in checkpoints])
i_gd, i_rd = int(np.argmin(gd_err)), int(np.argmin(rd_err))
t_star = checkpoints[i_gd]
w_es = gd_w[i_gd]
w_match = ridge(X, y, 1 / (eta * t_star))
print(f"Спуск: лучший шаг t = {t_star}, RMSE на новых {gd_err[i_gd]:.3f}; к концу ({checkpoints[-1]} шагов) {gd_err[-1]:.3f}")
print(f"Гребневая с λ = 1/(ηt): лучший t = {checkpoints[i_rd]}, RMSE {rd_err[i_rd]:.3f}")
print(f"  λ, соответствующий остановке: {1 / (eta * t_star):.1f}; λ по кросс-валидации {lam_cv:.1f}")
print(f"  корреляция весов ранней остановки и гребневой регрессии: {np.corrcoef(w_es, w_match)[0, 1]:.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10, 4.2))
ax = axes[0]
g0 = np.linspace(-0.4, 1.4, 160); g1 = np.linspace(-0.8, 1.0, 160)
G0, G1 = np.meshgrid(g0, g1)
WW = np.stack([G0.ravel(), G1.ravel()], 1)
rss = np.sum((y2[None, :] - WW @ X2.T) ** 2, 1).reshape(G0.shape)
ax.contour(G0, G1, rss, levels=np.quantile(rss, [0.01, 0.04, 0.1, 0.2, 0.35, 0.5]), colors=style.GREY, linewidths=0.8)
ax.plot(ridge_curve[:, 0], ridge_curve[:, 1], color=style.C1, lw=3, alpha=0.7)
ax.plot(gd_curve[:, 0], gd_curve[:, 1], color=style.C2, lw=1.5, ls="--")
ax.scatter([0], [0], color=style.INK, s=20, zorder=4)
ax.scatter([w2_ols[0]], [w2_ols[1]], color=style.INK, s=30, zorder=4)
ax.scatter([w2_true[0]], [w2_true[1]], color=style.TRUTH, marker="x", s=50, zorder=4)
style.label(ax, 0.03, -0.08, "старт: w = 0", va="top")
style.label(ax, w2_ols[0] + 0.04, w2_ols[1], "МНК", ha="left")
style.label(ax, w2_true[0] + 0.04, w2_true[1] + 0.03, "истина", ha="left")
style.label(ax, 0.62, 0.72, "толстая — путь гребневой\nпунктир — градиентный спуск", ha="left", fontsize=9)
ax.set_xlabel("вес признака 1")
ax.set_ylabel("вес признака 2")
ax.set_title("Два связанных признака", fontsize=11)

ax = axes[1]
ax.plot(checkpoints, rd_err, color=style.C1, lw=3, alpha=0.7)
ax.plot(checkpoints, gd_err, color=style.C2, lw=1.5, ls="--")
ax.axvline(t_star, color=style.INK2, lw=1, ls="--")
style.label(ax, t_star * 1.15, gd_err.max() * 0.98, f"лучшая остановка:\nшаг {t_star}", color=style.INK2, va="top")
style.label(ax, checkpoints[-1], gd_err[-1] - 0.03, "спуск до конца = МНК", ha="right", va="top")
ax.set_xscale("log")
ax.set_xlabel("шаг спуска t   (для гребневой: λ = 1/(ηt))")
ax.set_ylabel("RMSE на новых неделях")
ax.set_title("25 признаков: ошибка по ходу обучения", fontsize=11)
fig.suptitle("Ранняя остановка повторяет путь гребневой регрессии", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Спуск без штрафа из нуля, шаг η = 1/(наибольшая кривизна). Данные синтетические.")
style.save(fig, IMG / "x1_early_stop.png")

# %% [markdown]
# ## 6. Частичное заимствование: штраф, силу которого подбирают данные
#
# Конверсия из посетителя в бронь по 60 городам вылета за месяц. Крупные города дают
# тысячи посетителей, малые — десятки. Нужен прогноз конверсии каждого города на
# следующий месяц.
#
# Штрафной взгляд: ищем конверсии городов α_j, минимизируя
# Σ_посетители (y − α_j)² + λ · Σ_города (α_j − μ)². Решение — α_j = (k_j + λμ) / (n_j + λ):
# вес собственных данных города n_j / (n_j + λ). Это гребневая регрессия, которая стягивает
# не к нулю, а к общему среднему μ, и λ = σ²/τ², где σ² = μ(1 − μ) — разброс одного посетителя,
# τ — разброс конверсии между городами. Многоуровневая модель (Б8) оценивает τ из данных —
# а значит, и силу штрафа.

# %%
J = 60
rc = np.random.default_rng(21)
n1 = np.clip(np.round(np.exp(rc.normal(np.log(150), 1.2, J))), 8, 8_000).astype(int)
p_true = logistic(rc.normal(logit(0.045), 0.3, J))          # истинная конверсия городов
k1 = rc.binomial(n1, p_true)                                  # прошлый месяц
n_next = np.maximum(5, np.round(n1 * rc.uniform(0.8, 1.2, J))).astype(int)
k_next = rc.binomial(n_next, p_true)                          # следующий месяц
print(f"Посетителей на город: медиана {int(np.median(n1))}, от {n1.min()} до {n1.max()}; "
      f"городов с n ≤ 50: {int(np.sum(n1 <= 50))}")
print(f"Истинная конверсия: от {p_true.min():.2%} до {p_true.max():.2%}, разброс τ = {p_true.std():.4f}")

mu = k1.sum() / n1.sum()
sig2 = mu * (1 - mu)
raw = k1 / n1


def pooled(lam, k=k1, n=n1, m=mu):
    return (k + lam * m) / (n + lam)


def err(est):
    return float(np.sqrt(np.mean((est - p_true) ** 2)))


# Эмпирический байес: доля города ~ Normal(μ, τ² + σ²/n_j); τ — по максимуму правдоподобия
def neg_ll_tau(log_tau):
    v = np.exp(log_tau) ** 2 + sig2 / n1
    return -np.sum(stats.norm.logpdf(raw, mu, np.sqrt(v)))


tau_hat = float(np.exp(optimize.minimize_scalar(neg_ll_tau, bounds=(-9, 0), method="bounded").x))
lam_eb_c = sig2 / tau_hat**2
lam_star = sig2 / p_true.std() ** 2

# Кросс-валидация по посетителям: 5 групп внутри каждого города
lam_grid = np.logspace(0, 5, 80)
cv_c = np.zeros(len(lam_grid))
folds = [rc.integers(0, 5, size=n) for n in n1]
ys = [np.r_[np.ones(k), np.zeros(n - k)][rc.permutation(n)] for k, n in zip(k1, n1)]
for f in range(5):
    k_tr = np.array([yj[fj != f].sum() for yj, fj in zip(ys, folds)])
    n_tr = np.array([np.sum(fj != f) for fj in folds])
    mu_tr = k_tr.sum() / n_tr.sum()
    for i, l in enumerate(lam_grid):
        a = pooled(l, k_tr, n_tr, mu_tr)
        cv_c[i] += sum(np.sum((yj[fj == f] - a[j]) ** 2) for j, (yj, fj) in enumerate(zip(ys, folds)))
lam_cv_c = lam_grid[int(np.argmin(cv_c))]

print(f"\nОбщая конверсия μ = {mu:.2%}; σ² = μ(1 − μ) = {sig2:.4f}")
print(f"τ̂ (эмпирический байес) = {tau_hat:.4f} → λ = σ²/τ̂² = {lam_eb_c:.0f}")
print(f"λ по кросс-валидации = {lam_cv_c:.0f};  «истинный» λ = σ²/τ² = {lam_star:.0f}")
errs_lam = np.array([err(pooled(l)) for l in lam_grid])
print(f"Ошибка прогноза (корень среднего квадрата, п.п.): своя доля {100 * err(raw):.2f}; "
      f"одна на всех {100 * err(np.full(J, mu)):.2f}; с заимствованием (λ эмп. байеса) {100 * err(pooled(lam_eb_c)):.2f}; "
      f"лучший λ задним числом {100 * errs_lam.min():.2f}")
print(f"Штраф к нулю вместо среднего (k/(n + λ)): {100 * err(k1 / (n1 + lam_eb_c)):.2f} п.п.")

# %%
fig, axes = style.figure(1, 2, size=(10, 4.0))
ax = axes[0]
est = pooled(lam_eb_c)
for nj, a, b_ in zip(n1, raw, est):
    ax.plot([nj, nj], [a, b_], color=style.GREY, lw=0.8)
ax.scatter(n1, raw, facecolor="white", edgecolor=style.INK2, linewidths=1.2, s=24, zorder=3)
ax.scatter(n1, est, color=style.C1, s=22, zorder=4)
ax.axhline(mu, color=style.INK2, lw=1, ls="--")
ax.set_xscale("log")
ax.yaxis.set_major_locator(plt.MultipleLocator(0.04))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("посетителей города за месяц")
ax.set_ylabel("конверсия в бронь")
ax.set_title(f"Белые — своя доля, синие — к общей {style.pct(mu, 1)}", fontsize=11)

ax = axes[1]
ax.plot(lam_grid, 100 * errs_lam, color=style.C1)
ax.axhline(100 * err(raw), color=style.GREY, lw=1, ls=":")
ax.axhline(100 * err(np.full(J, mu)), color=style.GREY, lw=1, ls=":")
style.label(ax, lam_grid[0] * 1.1, 100 * err(raw) + 0.03, "своя доля (λ = 0)", va="bottom", color=style.INK2)
ax.set_ylim(top=100 * err(raw) * 1.1)
style.label(ax, lam_grid[-1], 100 * err(np.full(J, mu)) + 0.02, "одна на всех (λ → ∞)", ha="right", va="bottom", color=style.INK2)
for l, txt, ls in [(lam_eb_c, "эмп. байес", "--"), (lam_cv_c, "кросс-валидация", "-.")]:
    ax.axvline(l, color=style.INK2, lw=1, ls=ls)
ax.axvline(lam_star, color=style.TRUTH, lw=1, ls=":")
(l_lo, t_lo), (l_hi, t_hi) = sorted([(lam_eb_c, "эмп.\nбайес"), (lam_cv_c, "кросс-\nвалидация")])
y_lab = 100 * errs_lam.min() * 0.4 + 100 * err(raw) * 0.6
style.label(ax, l_lo * 0.85, y_lab, t_lo, ha="right", color=style.INK2)
style.label(ax, l_hi * 1.15, y_lab, t_hi, ha="left", color=style.INK2)
ax.set_xscale("log")
ax.set_xlabel("сила стягивания λ (посетителей)")
ax.set_ylabel("ошибка прогноза, п.п.")
ax.set_title("Ошибка против истинной конверсии", fontsize=11)
fig.suptitle("Частичное заимствование как штраф к общему среднему", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"{J} городов, seed 21. Точечная вертикаль — «истинный» λ = σ²/τ² (известен только в симуляции). Данные синтетические.")
style.save(fig, IMG / "x1_pooling.png")

# %% [markdown]
# ## 7. Ответ заказчику: прогноз по малым городам

# %%
groups = [(0, 50, "до 50"), (51, 200, "51–200"), (201, 1000, "201–1000"), (1001, 10**6, "больше 1000")]
rows = []
print("\nпосетителей   городов   ошибка своей доли, п.п.   со стягиванием, п.п.   вес своих данных")
for lo, hi, name in groups:
    m = (n1 >= lo) & (n1 <= hi)
    e_raw = np.sqrt(np.mean((raw[m] - p_true[m]) ** 2))
    e_pool = np.sqrt(np.mean((est[m] - p_true[m]) ** 2))
    wgt = np.mean(n1[m] / (n1[m] + lam_eb_c))
    rows.append((name, e_raw, e_pool))
    print(f"{name:<12} {int(m.sum()):6d} {100 * e_raw:18.2f} {100 * e_pool:22.2f} {wgt:16.0%}")

# Проверка на следующем месяце: ошибка относительно наблюдённой конверсии, взвешенная по посетителям
obs_next = k_next / n_next
for name, e in [("своя доля", raw), ("со стягиванием", est)]:
    print(f"Следующий месяц, {name}: средняя абсолютная ошибка {100 * np.mean(np.abs(e - obs_next)):.2f} п.п. "
          f"(малые города, n ≤ 50: {100 * np.mean(np.abs(e - obs_next)[n1 <= 50]):.2f})")
small = np.argsort(n1)[:3]
for j in small:
    print(f"  город с {n1[j]} посетителями, забронировали {k1[j]}: своя доля {raw[j]:.1%}, прогноз {est[j]:.1%}, истина {p_true[j]:.1%}")

# %%
fig, ax = style.figure(size=(8, 3.8))
xg = np.arange(len(rows))
ax.bar(xg - 0.19, [100 * r_[1] for r_ in rows], width=0.36, color=style.GREY)
ax.bar(xg + 0.19, [100 * r_[2] for r_ in rows], width=0.36, color=style.C1)
for xi, (_, a, b_) in zip(xg, rows):
    style.label(ax, xi - 0.19, 100 * a + 0.05, style.fmt(100 * a), ha="center", va="bottom", color=style.INK2)
    style.label(ax, xi + 0.19, 100 * b_ + 0.05, style.fmt(100 * b_), ha="center", va="bottom")
ax.set_xticks(xg, [r_[0] for r_ in rows])
ax.set_xlabel("посетителей города за месяц")
ax.set_ylabel("ошибка прогноза, п.п.")
ax.set_ylim(0, max(100 * r_[1] for r_ in rows) * 1.15)
style.label(ax, 2.6, max(100 * r_[1] for r_ in rows) * 0.9, "серые — своя доля\nсиние — со стягиванием", ha="left")
style.title(ax, "Ошибка прогноза конверсии по размеру города",
            f"корень среднего квадрата против истины; λ эмпирического байеса = {lam_eb_c:.0f}")
style.note(fig, "Данные синтетические, seed 21.")
style.save(fig, IMG / "x1_cities.png")

# %% [markdown]
# Малым городам стягивание даёт больше всего: их собственная доля — почти шум. Крупные
# города почти не двигаются: их данных хватает. Сила стягивания не назначена руками —
# её выбрали данные, по тому, насколько различаются крупные города.
#
# ## Задания
#
# 1. Повторите раздел 2 с N_TRAIN = 400. Как изменились лучший τ, выбор кросс-валидации
#    и выигрыш гребневой регрессии над МНК? Почему?
# 2. В разделе 4 замените «среднюю» запись потерь на сумму (без 1/n) и выведите, какому λ и τ
#    теперь соответствует то же λ_wd. Что меняется при росте n?
# 3. В разделе 5 увеличьте корреляцию соседних признаков с 0,5 до 0,9. Где теперь лучшая
#    остановка и насколько МНК хуже ранней остановки?
# 4. В разделе 6 сделайте города одинаковыми (разброс логита 0,01 вместо 0,3). Какой τ̂ и λ
#    выберет эмпирический байес и что станет с прогнозами малых городов?
