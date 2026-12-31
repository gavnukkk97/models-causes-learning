"""Практика Б10. Гауссовские процессы: плавная неизвестная кривая с интервалом.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b10.py
Рисунки сохраняются в course/tracks/bayes/images/. PyMC нужен только в разделе 5.
"""

# %% [markdown]
# # Б10. Гауссовские процессы
#
# «Чемодан» продаёт к билету страховку от отмены. Цену проверили на 19 уровнях: каждому клиенту
# случайно показали одну из них. Нужно выбрать цену, а формулы кривой спроса никто не знает.
#
# В этой практике мы:
# 1. посмотрим, какие кривые гауссовский процесс считает возможными до данных;
# 2. обновим их по наблюдениям — это одна формула про многомерное нормальное распределение;
# 3. построим кривую спроса, кривую прибыли и распределение лучшей цены;
# 4. проверим на 200 независимых тестах, что интервалам можно верить, а решения лучше простых;
# 5. сверим быструю формулу с полной моделью в PyMC;
# 6. разложим недельный спрос на тренд и сезонность и сделаем прогноз на полгода.
#
# Данные синтетические, истинные кривые известны.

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
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize

from lib import style
from lib.world import logistic, logit

style.setup()
JOBS = 4                                             # сколько ядер занимать
PROB = [0.055, 0.945]                                # границы 89% интервала

# %% [markdown]
# ## 1. Априор на кривых
#
# Гауссовский процесс задаёт распределение сразу на функциях. Возьмём сетку цен и скажем, что
# значения кривой в этих точках — одно многомерное нормальное распределение. Ковариация двух
# точек зависит от расстояния между ценами: близкие цены — похожий спрос, далёкие — почти
# независимый. Функция, которая превращает расстояние в ковариацию, называется **ядром**.

# %%
GRID = np.arange(290, 1191, 10.0)


def rbf(a, b, scale, length):
    """Ядро: scale — насколько кривая отклоняется от среднего, length — на каком расстоянии успевает измениться."""
    return scale ** 2 * np.exp(-0.5 * ((a[:, None] - b[None, :]) / length) ** 2)


def draws(mean, cov, n, seed):
    """n случайных кривых из многомерного нормального распределения."""
    chol = np.linalg.cholesky(cov + 1e-6 * np.eye(len(mean)))
    return mean + np.random.default_rng(seed).normal(size=(n, len(mean))) @ chol.T


for length in (60, 200, 600):
    print(f"длина {length} ₽: корреляция спроса при ценах 500 и 550 — {np.exp(-0.5 * (50 / length) ** 2):.2f}, "
          f"при 500 и 900 — {np.exp(-0.5 * (400 / length) ** 2):.2f}")

fig, axes = style.figure(1, 3, size=(11.5, 3.9), sharey=True)
for ax, length in zip(axes, (60, 200, 600)):
    curves = draws(np.full(len(GRID), -2.0), rbf(GRID, GRID, 0.7, length), 6, seed=4)
    for c, color in zip(curves, [style.C1, style.C2, style.C3, style.C1, style.C2, style.C3]):
        ax.plot(GRID, 100 * logistic(c), color=color, lw=1.6)
    style.title(ax, f"Длина {length} ₽")
    ax.set_xlabel("цена страховки, ₽"), ax.set_ylim(0, 50)
axes[0].set_ylabel("доля купивших, %")
style.note(fig, "Шесть случайных кривых из априора в каждой панели, данных ещё нет. Размах одинаковый: 0,7 на шкале логита.")
style.save(fig, IMG / "b10_prior.png")

# %% [markdown]
# ## 2. Обновление: одна формула
#
# Наблюдения и неизвестные значения кривой вместе — тоже многомерное нормальное распределение.
# Условное распределение нормального вектора при известной части считается по готовой формуле.
# Это и есть апостериор: среднее и ковариация кривой после данных.
#
# Спрос — доля, поэтому работаем на шкале логита ([Б7](../lesson-b7.md)). Шум каждой точки
# известен: дисперсия логита доли примерно 1 / (n · p · (1 − p)).

# %%
COST = 140                                           # себестоимость страховки, ₽
MEAN, SHIFT = -2.0, 1.5                              # априор на средний уровень спроса на шкале логита


def true_logit(price):
    """Истинный спрос: плавно падает и заметно быстрее падает около 620 ₽."""
    return -1.35 - 0.0014 * (price - 290) - 0.9 * logistic((price - 620) / 70)


def run_test(seed, total=7600, n_prices=19):
    """Тест цен: клиенты распределены по ценам неравномерно, как бывает в жизни."""
    r = np.random.default_rng(seed)
    price = np.linspace(290, 1190, n_prices)
    n = np.maximum(20, r.dirichlet(np.full(n_prices, 8.0)) * total).astype(int)
    return price, n, r.binomial(n, logistic(true_logit(price)))


def to_logit(n, k):
    """Логит доли и его дисперсия; добавка 0,5 спасает от нулей."""
    p = (k + 0.5) / (n + 1)
    return logit(p), 1 / (n * p * (1 - p))


def gp_posterior(x, y, noise, x_new, scale, length):
    """Среднее и ковариация кривой в точках x_new и логарифм правдоподобия данных при таком ядре."""
    K = rbf(x, x, scale, length) + SHIFT ** 2 + np.diag(noise)
    K_new = rbf(x_new, x, scale, length) + SHIFT ** 2
    chol = np.linalg.cholesky(K)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y - MEAN))
    W = np.linalg.solve(chol, K_new.T)
    mean = MEAN + K_new @ alpha
    cov = rbf(x_new, x_new, scale, length) + SHIFT ** 2 - W.T @ W
    return mean, cov, -0.5 * (y - MEAN) @ alpha - np.log(np.diag(chol)).sum()


price, n, k = run_test(seed=7)
y, noise = to_logit(n, k)
true_curve = true_logit(GRID)
print(f"тест: {len(price)} цен, {n.sum()} клиентов, от {n.min()} до {n.max()} на цену, куплено {k.sum()}")

fig, axes = style.figure(1, 3, size=(11.5, 3.9), sharey=True)
order = [9, 2, 16, 5, 12, 0, 18, 7, 14, 3, 10, 17, 1, 6, 13, 4, 8, 11, 15]
for ax, m in zip(axes, (2, 5, 19)):
    use = np.sort(order[:m])
    mean, cov, _ = gp_posterior(price[use], y[use], noise[use], GRID, 0.7, 200)
    sd = np.sqrt(np.diag(cov))
    ax.fill_between(GRID, 100 * logistic(mean - 1.598 * sd), 100 * logistic(mean + 1.598 * sd), color=style.C1, alpha=0.18, lw=0)
    ax.plot(GRID, 100 * logistic(mean), color=style.C1)
    ax.plot(GRID, 100 * logistic(true_curve), color=style.TRUTH, ls="--", lw=1.4)
    ax.plot(price[use], 100 * k[use] / n[use], "o", color=style.C2, ms=5)
    style.title(ax, f"{m} цены" if m == 2 else f"{m} цен")
    ax.set_xlabel("цена страховки, ₽"), ax.set_ylim(0, 50)
    at = np.searchsorted(GRID, 540)
    print(f"цен в данных {m:2d}: спрос при 540 ₽ — {100 * logistic(mean[at]):.1f}%, 89% интервал "
          f"{100 * logistic(mean[at] - 1.598 * sd[at]):.1f}…{100 * logistic(mean[at] + 1.598 * sd[at]):.1f}%, на самом деле {100 * logistic(true_curve[at]):.1f}%")
axes[0].set_ylabel("доля купивших, %")
style.note(fig, "Синяя линия и полоса — среднее и 89% интервал, точки — наблюдаемые доли, пунктир — истина. Размах 0,7, длина 200 ₽.")
style.save(fig, IMG / "b10_update.png")

# %% [markdown]
# ### Та же кривая без вероятностей: ядровая гребневая регрессия
#
# Штраф за негладкость вместо априора: минимизируем сумму квадратов ошибок плюс λ · (норма кривой в
# пространстве ядра)². Если шум у всех точек одинаковый и λ равна его дисперсии, ответ обязан
# совпасть со средним гауссовского процесса.

# %%
from sklearn.kernel_ridge import KernelRidge

even = np.full(len(price), 0.02)                               # одинаковая дисперсия шума у каждой цены
gp_mean, gp_cov, _ = gp_posterior(price, y, even, GRID, 0.7, 200)
kern = lambda a, b: rbf(a, b, 0.7, 200) + SHIFT ** 2
ridge = KernelRidge(alpha=0.02, kernel="precomputed").fit(kern(price, price), y - MEAN)
kr = MEAN + ridge.predict(kern(GRID, price))
print(f"ядровая гребневая регрессия и среднее ГП: наибольшее расхождение на шкале логита {np.abs(kr - gp_mean).max():.1e}")
for lam_ in (0.002, 0.2, 2.0):
    other = MEAN + KernelRidge(alpha=lam_, kernel="precomputed").fit(kern(price, price), y - MEAN).predict(kern(GRID, price))
    print(f"  при λ = {lam_}: расхождение до {np.abs(logistic(other) - logistic(gp_mean)).max() * 100:.1f} п. п. спроса")

# %% [markdown]
# ## 3. Длину тоже не знаем
#
# Размах и длину ядра нельзя взять с потолка, но у них есть правдоподобие: насколько вероятны
# данные при таком ядре. Переберём сетку, домножим на априор и получим апостериор — как в
# [Б1](../lesson-b1.md). А потом усредним кривые по всем ядрам с этими весами.

# %%
SCALES, LENGTHS = np.geomspace(0.1, 2, 9), np.geomspace(50, 900, 12)


def fit_gp(x, n, k, x_new=GRID, n_draws=1000, seed=0):
    """Кривые из апостериора с усреднением по размаху и длине ядра; веса ядер."""
    y, noise = to_logit(n, k)
    log_post, parts = [], []
    for s in SCALES:
        for l in LENGTHS:
            mean, cov, log_lik = gp_posterior(x, y, noise, x_new, s, l)
            log_post.append(log_lik - 0.5 * s ** 2 - 0.5 * (np.log(l / 250) / 0.6) ** 2)
            parts.append((mean, cov))
    w = np.exp(np.array(log_post) - max(log_post))
    w /= w.sum()
    counts = np.random.default_rng(seed).multinomial(n_draws, w)
    curves = [draws(m, c, int(cnt), seed + 1 + i) for i, ((m, c), cnt) in enumerate(zip(parts, counts)) if cnt]
    return np.concatenate(curves), w.reshape(len(SCALES), len(LENGTHS))


def fit_poly(x, n, k, degree, x_new=GRID, n_draws=1000, seed=0):
    """Полином на шкале логита с теми же весами точек; широкий априор."""
    y, noise = to_logit(n, k)
    A, A_new = np.vander((x - 740) / 300, degree + 1), np.vander((x_new - 740) / 300, degree + 1)
    cov = np.linalg.inv(A.T @ (A / noise[:, None]))
    return np.random.default_rng(seed).multivariate_normal(cov @ A.T @ (y / noise), cov, size=n_draws) @ A_new.T


curves, weights = fit_gp(price, n, k)
by_length = weights.sum(axis=0)
low, high = LENGTHS[np.searchsorted(by_length.cumsum(), PROB[0])], LENGTHS[np.searchsorted(by_length.cumsum(), PROB[1])]
print(f"длина ядра: самая вероятная {LENGTHS[by_length.argmax()]:.0f} ₽, 89% апостериора от {low:.0f} до {high:.0f} ₽")

profit = (GRID - COST) * logistic(curves)            # прибыль с одного показа, ₽, для каждой кривой
true_profit = (GRID - COST) * logistic(true_curve)
raw_profit = (price - COST) * k / n
choice = GRID[profit.mean(axis=0).argmax()]
best_price = GRID[profit.argmax(axis=1)]
raw_choice = price[raw_profit.argmax()]
quad = (GRID - COST) * logistic(fit_poly(price, n, k, 2))
lo, hi = np.quantile(profit, PROB, axis=0)


def at(v):
    return int(np.searchsorted(GRID, v))


print(f"истина: лучшая цена {GRID[true_profit.argmax()]:.0f} ₽, прибыль с показа {true_profit.max():.1f} ₽")
print(f"лучшая из проверенных по сырым долям: {raw_choice:.0f} ₽, наблюдали {raw_profit.max():.1f} ₽, на самом деле {true_profit[at(raw_choice)]:.1f} ₽")
top = int(raw_profit.argmax())
print("рядом с ней: " + "; ".join(f"{price[i]:.0f} ₽ — {n[i]} клиентов, {raw_profit[i]:.1f} ₽" for i in (top - 1, top, top + 1)))
print(f"гауссовский процесс: {choice:.0f} ₽, ожидает {profit.mean(axis=0).max():.1f} ₽ [{lo[at(choice)]:.1f}; {hi[at(choice)]:.1f}], на самом деле {true_profit[at(choice)]:.1f} ₽")
print(f"квадратичная кривая: {GRID[quad.mean(axis=0).argmax()]:.0f} ₽, на самом деле {true_profit[quad.mean(axis=0).argmax()]:.1f} ₽")
print(f"лучшая цена: 89% апостериора от {np.quantile(best_price, PROB[0]):.0f} до {np.quantile(best_price, PROB[1]):.0f} ₽; "
      f"вероятность, что {choice:.0f} ₽ выгоднее нынешних 790 ₽: {(profit[:, at(choice)] > profit[:, at(790)]).mean():.3f}, "
      f"выигрыш {np.mean(profit[:, at(choice)] - profit[:, at(790)]):.1f} ₽ с показа")

fig, axes = style.figure(1, 2, size=(11.5, 4.5))
ax = axes[0]
d_lo, d_hi = 100 * np.quantile(logistic(curves), PROB, axis=0)
ax.fill_between(GRID, d_lo, d_hi, color=style.C1, alpha=0.18, lw=0)
ax.plot(GRID, 100 * logistic(curves).mean(axis=0), color=style.C1, label="гауссовский процесс, 89%")
ax.plot(GRID, 100 * logistic(true_curve), color=style.TRUTH, ls="--", lw=1.4, label="истина")
ax.scatter(price, 100 * k / n, s=n / 9, color=style.C2, zorder=3, label="тест, размер точки — клиенты")
ax.set_xlabel("цена страховки, ₽"), ax.set_ylabel("доля купивших, %"), ax.set_ylim(0, 25)
ax.legend(loc="upper right")
style.title(ax, "Спрос", "доля купивших при каждой цене")
ax = axes[1]
ax.fill_between(GRID, lo, hi, color=style.C1, alpha=0.18, lw=0)
ax.plot(GRID, profit.mean(axis=0), color=style.C1)
ax.plot(GRID, true_profit, color=style.TRUTH, ls="--", lw=1.4)
ax.scatter(price, raw_profit, s=n / 9, color=style.C2, zorder=3)
bins = np.arange(285, 1200, 20)
h = np.histogram(best_price, bins=bins)[0] / len(best_price)
ax.bar(bins[:-1] + 10, 14 * h / h.max(), width=17, color=style.C3, alpha=0.8)
style.label(ax, 700, 8, "где лучшая цена", va="center")
ax.set_xlabel("цена страховки, ₽"), ax.set_ylabel("прибыль с одного показа, ₽"), ax.set_ylim(0, 75)
style.title(ax, "Прибыль", "столбики внизу — апостериор лучшей цены")
style.note(fig, "Синтетический тест: 19 цен, около 7 600 клиентов. Высота столбиков — доля кривых, у которых максимум здесь.")
style.save(fig, IMG / "b10_price.png")

# %% [markdown]
# ## 4. Можно ли верить: 200 независимых тестов
#
# Повторим тест 200 раз и посмотрим на две вещи: сколько прибыли теряет решение каждого метода и
# как часто 89% интервал накрывает истинную кривую.


# %%
def one_world(seed, total=7600):
    price, n, k = run_test(seed, total)
    raw = at(price[((price - COST) * k / n).argmax()])
    loss, cover = [true_profit.max() - true_profit[raw]], [np.nan]
    fits = [fit_poly(price, n, k, d, n_draws=400, seed=seed) for d in (1, 2, 5)] + [fit_gp(price, n, k, n_draws=400, seed=seed)[0]]
    for f in fits:
        loss.append(true_profit.max() - true_profit[((GRID - COST) * logistic(f)).mean(axis=0).argmax()])
        lo, hi = np.quantile(f, PROB, axis=0)
        cover.append(np.mean((lo <= true_curve) & (true_curve <= hi)))
    return loss + cover


names = ["лучшая из проверенных", "прямая", "квадратичная", "полином 5-й степени", "гауссовский процесс"]
for total in (7600, 2500):
    res = np.array(Parallel(n_jobs=JOBS)(delayed(one_world)(1000 + i, total) for i in range(200)))
    out = pd.DataFrame({"потеря, ₽": res[:, :5].mean(axis=0), "худшие 10%, от": np.quantile(res[:, :5], 0.9, axis=0),
                        "накрывает истину": res[:, 5:].mean(axis=0)}, index=names)
    print(f"клиентов в тесте около {total}, лучшая прибыль с показа {true_profit.max():.1f} ₽:")
    print(out.round({"потеря, ₽": 2, "худшие 10%, от": 1, "накрывает истину": 3}).to_string())

# %% [markdown]
# ## 5. Сверка с PyMC
#
# Мы дважды упростили: заменили биномиальный шум нормальным и перебрали ядра на сетке. Полная
# модель в PyMC этого не делает: биномиальное правдоподобие и непрерывные априоры на ядро.

# %%
import arviz as az
import pymc as pm

with pm.Model():
    length = pm.LogNormal("length", np.log(2.5), 0.6)                       # в сотнях рублей
    scale = pm.HalfNormal("scale", 1)
    gp = pm.gp.Latent(mean_func=pm.gp.mean.Constant(MEAN),
                      cov_func=scale ** 2 * pm.gp.cov.ExpQuad(1, ls=length) + pm.gp.cov.Constant(SHIFT ** 2))
    f = gp.prior("f", X=price[:, None] / 100)
    pm.Binomial("k", n=n, p=pm.math.invlogit(f), observed=k)
    # значения кривой в соседних точках сильно связаны, поэтому матрица масс полная, а не диагональная
    idata = pm.sample(draws=400, tune=500, chains=4, cores=1, random_seed=10, target_accept=0.93,
                      init="jitter+adapt_full", progressbar=False)

check = az.summary(idata, var_names=["length", "scale", "f"], round_to="none")[["r_hat", "ess_bulk"]].astype(float)
f_mc = idata.posterior["f"].values.reshape(-1, len(price))
f_np = curves[:, [at(p) for p in price]]
gap = 100 * (logistic(f_mc).mean(axis=0) - logistic(f_np).mean(axis=0))
print(f"PyMC: дивергенций {int(idata.sample_stats['diverging'].values.sum())}, наибольший R-hat {check['r_hat'].max():.3f}, "
      f"наименьший ESS {check['ess_bulk'].min():.0f}, "
      f"длина ядра {100 * np.median(idata.posterior['length'].values):.0f} ₽")
print(f"средний спрос по 19 ценам: наибольшее расхождение с формулой {np.abs(gap).max():.2f} п. п.; "
      f"ширина 89% интервала в среднем {100 * np.ptp(np.quantile(logistic(f_mc), PROB, axis=0), axis=0).mean():.2f} п. п. против "
      f"{100 * np.ptp(np.quantile(logistic(f_np), PROB, axis=0), axis=0).mean():.2f}")

# %% [markdown]
# ## 6. Сложить ядра: тренд и сезонность
#
# Сумма двух гауссовских процессов — снова гауссовский процесс, а его ядро — сумма ядер. Поэтому
# модель спроса собирают из частей: медленный тренд, повторяющийся год, шум недели. Возьмём
# логарифм числа броней за 130 недель и предскажем следующие 26.


# %%
def weekly_demand(seed=5, weeks=208):
    """Логарифм броней за неделю: рост с замедлением, летний подъём, всплеск перед Новым годом, шум."""
    t = np.arange(weeks, dtype=float)
    week = t % 52
    trend = 6.4 + 0.75 * (1 - np.exp(-t / 90))
    season = 0.35 * np.exp(-0.5 * ((week - 27) / 6) ** 2) + 0.30 * np.exp(-0.5 * ((week - 50) / 2.2) ** 2) - 0.10 * np.exp(-0.5 * ((week - 5) / 4) ** 2)
    return t, trend + season, trend + season + np.random.default_rng(seed).normal(0, 0.06, weeks)


def year(a, b, scale, smooth):
    """Ядро, для которого недели с разницей в год — соседи."""
    return scale ** 2 * np.exp(-2 * np.sin(np.pi * (a[:, None] - b[None, :]) / 52) ** 2 / smooth ** 2)


KERNELS = {
    "только тренд": (lambda a, b, q: rbf(a, b, q[1], q[2]), [0.06, 0.4, 20]),
    "тренд + год": (lambda a, b, q: rbf(a, b, q[1], q[2]) + year(a, b, q[3], q[4]), [0.06, 0.4, 80, 0.3, 0.6]),
}
# априор на параметры ядра: логнормальный вокруг начальных значений, иначе тренд съедает сезонность
SPREAD = 0.7


def fit_kernel(kernel, start, t, y):
    """Наиболее правдоподобные параметры ядра с учётом априора."""
    start = np.log(start)

    def loss(z):
        q = np.exp(z)
        chol = np.linalg.cholesky(kernel(t, t, q) + 1.0 + q[0] ** 2 * np.eye(len(t)))
        return 0.5 * np.sum(np.linalg.solve(chol, y - 6.5) ** 2) + np.log(np.diag(chol)).sum() + 0.5 * np.sum(((z - start) / SPREAD) ** 2)

    return np.exp(minimize(loss, start, method="L-BFGS-B").x)


def forecast(kernel, q, t, y, t_new, part=None):
    """Среднее и разброс новых наблюдений; part — ядро одной части, если нужна только она."""
    K = kernel(t, t, q) + 1.0 + q[0] ** 2 * np.eye(len(t))
    K_new = part(t_new, t) if part else kernel(t_new, t, q) + 1.0
    prior = part(t_new, t_new) if part else kernel(t_new, t_new, q) + 1.0
    mean = K_new @ np.linalg.solve(K, y - 6.5) + (0 if part else 6.5)
    var = np.diag(prior - K_new @ np.linalg.solve(K, K_new.T)) + (0 if part else q[0] ** 2)
    return mean, np.sqrt(var)


t, clean, obs = weekly_demand()
TRAIN, AHEAD = 130, 26
tr, te = slice(0, TRAIN), slice(TRAIN, TRAIN + AHEAD)
fits = {}
for name, (kernel, start) in KERNELS.items():
    q = fit_kernel(kernel, start, t[tr], obs[tr])
    m, s = forecast(kernel, q, t[tr], obs[tr], t)
    fits[name] = (q, m, s)
    err = np.exp(m[te]) / np.exp(obs[te]) - 1
    inside = np.mean(np.abs(obs[te] - m[te]) < 1.598 * s[te])
    print(f"{name:13s}: средняя ошибка прогноза {np.abs(err).mean():.3f}, в 89% интервал попало {inside:.2f}, "
          f"ширина интервала в середине ±{np.exp(1.598 * s[te][13]) - 1:.2f}, на второй год ±{np.exp(1.598 * s[TRAIN + 65]) - 1:.2f}")
    print(f"               параметры ядра: шум {q[0]:.3f}, тренд {q[1]:.2f} и {q[2]:.0f} нед." + (f", год {q[3]:.2f} и {q[4]:.2f}" if len(q) > 3 else ""))
naive = np.exp(obs[TRAIN - 52:TRAIN - 52 + AHEAD]) / np.exp(obs[te]) - 1
print(f"как год назад: средняя ошибка {np.abs(naive).mean():.3f}, в среднем {naive.mean():+.3f}")

q, m, s = fits["тренд + год"]
s_mean, s_sd = forecast(KERNELS["тренд + год"][0], q, t[tr], obs[tr], np.arange(52.0), part=lambda a, b: year(a, b, q[3], q[4]))
peak = int(s_mean.argmax())
print(f"сезонная часть: максимум на неделе {peak + 1}, это {np.exp(s_mean[peak] - s_mean.mean()) - 1:+.2f} к среднему уровню года")

fig, axes = style.figure(1, 2, size=(11.5, 4.5), gridspec_kw=dict(width_ratios=[1.7, 1]))
ax = axes[0]
end = TRAIN + AHEAD
ax.plot(t[tr], np.exp(obs[tr]), ".", color=style.GREY, ms=5)
ax.plot(t[te], np.exp(obs[te]), "o", color=style.C2, ms=4.5, label="что было на самом деле")
for name, color in (("только тренд", style.C3), ("тренд + год", style.C1)):
    _, m, s = fits[name]
    ax.fill_between(t[te], np.exp(m[te] - 1.598 * s[te]), np.exp(m[te] + 1.598 * s[te]), color=color, alpha=0.16, lw=0)
    ax.plot(t[:end], np.exp(m[:end]), color=color, lw=1.8, label=f"ядро «{name}»")
ax.axvline(TRAIN - 0.5, color=style.INK2, lw=1, ls=":")
ax.set_ylim(400, 2100), ax.set_xlabel("неделя"), ax.set_ylabel("броней за неделю")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
ax.legend(loc="upper left")
style.title(ax, "Прогноз на 26 недель", "справа от пунктира модель данных не видела")
ax = axes[1]
truth_season = (clean - (6.4 + 0.75 * (1 - np.exp(-t / 90))))[:52]
ax.fill_between(np.arange(52), s_mean - s_mean.mean() - 1.598 * s_sd, s_mean - s_mean.mean() + 1.598 * s_sd, color=style.C1, alpha=0.18, lw=0)
ax.plot(np.arange(52), s_mean - s_mean.mean(), color=style.C1)
ax.plot(np.arange(52), truth_season - truth_season.mean(), color=style.TRUTH, ls="--", lw=1.4)
ax.set_xlabel("неделя года"), ax.set_ylabel("вклад в логарифм броней")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 1))
style.title(ax, "Сезонная часть", "пунктир — истина")
style.note(fig, "Синтетические данные: 130 недель обучения. Полосы — 89% интервал для наблюдений слева и для самой части справа.")
style.save(fig, IMG / "b10_season.png")

# %% [markdown]
# ## Задания
#
# 1. Поставьте себестоимость 300 ₽ (`COST`). Как сдвинулись лучшая цена и её интервал? Почему
#    интервал стал шире?
# 2. Зафиксируйте длину ядра: сначала 50 ₽, потом 900 ₽ (`LENGTHS = np.array([50.0])`). Что стало с
#    кривой, интервалом и накрытием в 200 тестах?
# 3. Можно проверить ещё одну цену. Для каждой цены сетки посчитайте разброс прибыли по кривым и
#    ожидаемый выигрыш — среднее от max(прибыль − прибыль при 550 ₽, 0). Где разброс больше всего и
#    где больше всего ожидаемый выигрыш? Какую цену стоит проверить?
# 4. Оставьте в обучении 45 недель вместо 130. Что модель «тренд + год» говорит о сезонности и
#    насколько расширился интервал прогноза?
