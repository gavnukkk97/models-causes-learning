"""Практика Б5. Переобучение: регуляризация, кросс-валидация, WAIC.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b5.py
Рисунки сохраняются в course/tracks/bayes/images/.
"""

# %% [markdown]
# # Б5. Переобучение
#
# «Чемодан» договаривается с авиакомпанией о блоках мест на летний сезон по направлению
# Казань — Сочи. Нужен прогноз недельного спроса на следующий сезон, а данные есть за 18 недель
# прошлого. Чем сложнее кривая, тем точнее она проходит через прошлогодние точки. Но прогноз
# нужен на **следующий** сезон.
#
# В этой практике мы:
# 1. подгоним полиномы растущей степени и сравним ошибку на обучении и на новом сезоне;
# 2. добавим регуляризирующий априор;
# 3. оценим качество на новых данных кросс-валидацией своими руками (LOO и 6 групп);
# 4. посчитаем WAIC по выборке апостериора вручную и посмотрим на идею PSIS-LOO;
# 5. выберем модель по качеству на новых данных.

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
from scipy.special import logsumexp

from lib import style
from lib.bayes import quap

style.setup()
T0 = time.time()

# %% [markdown]
# ## 0. Как появляются данные
#
# Истинный спрос — плавная сезонная кривая: пик в середине июля и лёгкий рост к концу сезона.
# Каждая неделя — истинный спрос плюс шум со стандартным отклонением 80 броней. Следующий
# сезон — та же кривая и новый шум. В жизни кривую никто не знает; здесь она нужна, чтобы
# честно посчитать ошибку на новом сезоне.

# %%
WEEKS = np.arange(18, 36)                       # недели года: с мая по август
NOISE = 80


def true_demand(w):
    return 250 + 650 * np.exp(-((w - 28) / 5.0) ** 2) + 5 * (w - 18)


r = np.random.default_rng(5)
y = true_demand(WEEKS) + r.normal(0, NOISE, len(WEEKS))       # прошлый сезон — обучение
f_true = true_demand(WEEKS)
y_next = true_demand(WEEKS) + r.normal(0, NOISE, len(WEEKS))  # один следующий сезон — для рисунка
n = len(y)
print(f"Недель: {n}; спрос от {y.min():.0f} до {y.max():.0f} броней в неделю")

# Масштабы: неделя → [−1; 1], спрос → стандартизованный (среднее 0, sd 1).
x = (WEEKS - WEEKS.mean()) / (WEEKS.max() - WEEKS.mean())
Y_MEAN, Y_SD = y.mean(), y.std()
ys = (y - Y_MEAN) / Y_SD
print(f"Среднее {Y_MEAN:.0f}, sd {Y_SD:.0f}; шум в стандартизованной шкале: {NOISE / Y_SD:.2f}")

# %% [markdown]
# ## 1. Модель: полином степени d
#
# спрос_ст ~ Normal(μ, σ), μ = b0 + b1·x + b2·x² + … + bd·x^d, x от −1 до 1.
# Априоры: bk ~ Normal(0, s), σ ~ Exponential(1).
#
# Почти плоский априор — s = 1000. Регуляризирующий — s = 10. Почему 10 уже «тесно»: x лежит
# в [−1; 1], значит, слагаемое bk·x^k меняет прогноз не больше чем на |bk| стандартных
# отклонений спроса. Коэффициент 10 — это размах в 10 sd, а весь спрос укладывается в ±2 sd.
# Априор с s = 10 запрещает только абсурдные коэффициенты.

# %%
LOG2PI = np.log(2 * np.pi)


def norm_logpdf(v, mu, sd):
    return -0.5 * ((v - mu) / sd) ** 2 - np.log(sd) - 0.5 * LOG2PI


def design(xv, d):
    return np.vander(xv, d + 1, increasing=True)      # столбцы 1, x, x², …, x^d


def fit(d, s_prior, idx=None):
    """Квадратичная аппроксимация для полинома степени d по наблюдениям idx."""
    idx = np.arange(n) if idx is None else idx
    X, yy = design(x[idx], d), ys[idx]

    def nlp(th):
        b, log_s = th[:-1], th[-1]
        sd = np.exp(log_s)
        lp = norm_logpdf(yy, X @ b, sd).sum() + norm_logpdf(b, 0, s_prior).sum()
        lp += -sd + log_s                                  # Exponential(1) и якобиан log σ
        return -lp

    b0 = np.linalg.lstsq(X, yy, rcond=None)[0]             # старт оптимизатора — МНК
    return quap(nlp, np.r_[b0, np.log(0.5)], [f"b{k}" for k in range(d + 1)] + ["log_sigma"])


def draws(q, size=2000, seed=0):
    rr = np.random.default_rng(seed)
    s = rr.multivariate_normal(q.mean, q.cov, size=size)
    return s[:, :-1], np.exp(s[:, -1])


def loglik_matrix(B, sig, idx):
    """log p(y_i | θ_s): строки — выборки апостериора, столбцы — наблюдения idx."""
    mu = B @ design(x[idx], B.shape[1] - 1).T
    return norm_logpdf(ys[idx][None, :], mu, sig[:, None])


def lpd(L):
    """Для каждого наблюдения: логарифм средней по выборке вероятности."""
    return logsumexp(L, axis=0) - np.log(L.shape[0])


def demand(q, xv):
    """Средний прогноз модели в бронях в неделю."""
    d = len(q.mean) - 2
    return (design(xv, d) @ q.mean[:-1]) * Y_SD + Y_MEAN


# %% [markdown]
# ## 2. Ошибка на обучении и на новом сезоне
#
# Для каждой степени 0…10 и двух априоров считаем:
# — RMSE на обучении: насколько средний прогноз отличается от прошлогодних точек;
# — RMSE на новом сезоне: ожидаемая ошибка на следующем сезоне. Её можно посчитать точно,
#   потому что истинная кривая известна: ошибка² = (прогноз − истина)² + шум².
# Ещё считаем отклонение (deviance, −2 · сумма логарифмов вероятности) — на обучении и в
# среднем по 200 возможным следующим сезонам.

# %%
DEGREES = list(range(0, 11))
PRIORS = {"почти плоский": 1000.0, "регуляризирующий": 10.0}
res = {name: {} for name in PRIORS}
r_new = np.random.default_rng(6)
Y_NEW = (f_true[None, :] + r_new.normal(0, NOISE, (200, n)) - Y_MEAN) / Y_SD    # 200 сезонов

for pname, sp in PRIORS.items():
    for d in DEGREES:
        q = fit(d, sp)
        B, sig = draws(q, seed=d)
        L = loglik_matrix(B, sig, np.arange(n))
        mu_mean = demand(q, x)
        mu = B @ design(x, d).T
        elpd_new = np.mean([lpd(norm_logpdf(yn[None, :], mu, sig[:, None])).sum() for yn in Y_NEW])
        res[pname][d] = {
            "q": q, "L": L,
            "rmse_train": np.sqrt(np.mean((mu_mean - y) ** 2)),
            "rmse_test": np.sqrt(np.mean((mu_mean - f_true) ** 2) + NOISE ** 2),
            "dev_train": -2 * lpd(L).sum(),
            "dev_test": -2 * elpd_new,
        }

print("RMSE, броней в неделю: обучение | новый сезон")
print(" степень    плоский априор       регуляризирующий")
for d in DEGREES:
    a, b = res["почти плоский"][d], res["регуляризирующий"][d]
    print(f"   {d:2d}      {a['rmse_train']:6.1f} | {a['rmse_test']:6.1f}      {b['rmse_train']:6.1f} | {b['rmse_test']:6.1f}")
for pname in PRIORS:
    best_test = min(DEGREES, key=lambda d: res[pname][d]["rmse_test"])
    print(f"Априор «{pname}»: лучшая степень на новом сезоне {best_test} "
          f"(RMSE {res[pname][best_test]['rmse_test']:.1f})")

# %%
fig, axes = style.figure(1, 3, size=(11, 3.7), sharey=True)
wf = np.linspace(WEEKS.min() - 0.3, WEEKS.max() + 0.3, 300)
xf = (wf - WEEKS.mean()) / (WEEKS.max() - WEEKS.mean())
for ax, d, head in zip(axes, [1, 4, 10], ["степень 1: недообучение", "степень 4", "степень 10: переобучение"]):
    rr_ = res["почти плоский"][d]
    ax.plot(wf, true_demand(wf), color=style.TRUTH, lw=1.2, ls="--")
    ax.scatter(WEEKS, y_next, s=18, color=style.GREY, zorder=2)
    ax.scatter(WEEKS, y, s=22, color=style.INK, zorder=3)
    ax.plot(wf, np.clip(demand(rr_["q"], xf), -100, 1400), color=style.C1, lw=2.2)
    ax.set_title(f"{head}\nRMSE: обучение {rr_['rmse_train']:.0f}, новый сезон {rr_['rmse_test']:.0f}",
                 loc="left", fontsize=10.5)
    ax.set_xlabel("неделя года")
    ax.set_ylim(0, 1250)
axes[0].set_ylabel("бронирований в неделю")
fig.suptitle("Полиномы растущей степени на прошлом сезоне", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5, y=1.04)
style.note(fig, "Чёрные точки — прошлый сезон (обучение), серые — один из следующих сезонов, пунктир — истинный "
                "спрос. Почти плоский априор. Данные синтетические.")
style.save(fig, IMG / "b5_fits.png")

# %% [markdown]
# ## 3. Регуляризирующий априор
#
# С почти плоским априором степень 10 гоняется за шумом: коэффициенты уходят в сотни, кривая
# виляет между точками. Априор Normal(0, 10) говорит: «такие коэффициенты абсурдны» — и
# сложная модель ведёт себя скромно. Но слишком узкий априор мешает даже нужным изгибам.

# %%
for pname in PRIORS:
    q = res[pname][10]["q"]
    print(f"Степень 10, априор «{pname}»: наибольший |коэффициент| {np.abs(q.mean[:-1]).max():.1f}")

S_GRID = [0.3, 1, 3, 10, 30, 100, 1000]
print("Степень 10 при разной ширине априора s: RMSE обучение | новый сезон")
sweep = {}
for sp in S_GRID:
    q = fit(10, sp)
    m = demand(q, x)
    sweep[sp] = (np.sqrt(np.mean((m - y) ** 2)), np.sqrt(np.mean((m - f_true) ** 2) + NOISE ** 2))
    print(f"   s = {sp:6g}:  {sweep[sp][0]:6.1f} | {sweep[sp][1]:6.1f}")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 3.9))
ax = axes[0]
ax.plot(wf, true_demand(wf), color=style.TRUTH, lw=1.2, ls="--")
ax.scatter(WEEKS, y, s=20, color=style.INK, zorder=3)
for pname, c in [("почти плоский", style.C2), ("регуляризирующий", style.C1)]:
    ax.plot(wf, np.clip(demand(res[pname][10]["q"], xf), -100, 1400), color=c, lw=2)
style.label(ax, 17.8, 1180, "оранжевая — априор Normal(0, 1000)\nсиняя — Normal(0, 10)", va="top", fontsize=9)
ax.set_ylim(0, 1250)
ax.set_xlabel("неделя года")
ax.set_ylabel("бронирований в неделю")
style.title(ax, "Полином степени 10 при двух априорах", "чёрные точки — прошлый сезон, пунктир — истина")
ax = axes[1]
ax.plot(DEGREES, [res["почти плоский"][d]["rmse_train"] for d in DEGREES], color=style.GREY, marker="o", ms=4)
ax.plot(DEGREES, [res["почти плоский"][d]["rmse_test"] for d in DEGREES], color=style.C2, marker="o", ms=4)
ax.plot(DEGREES, [res["регуляризирующий"][d]["rmse_test"] for d in DEGREES], color=style.C1, marker="o", ms=4)
style.label(ax, 10.3, res["почти плоский"][10]["rmse_train"], "обучение,\nплоский", fontsize=8.5)
style.label(ax, 10.3, res["почти плоский"][10]["rmse_test"] + 8, "новый сезон,\nплоский", fontsize=8.5)
style.label(ax, 10.3, res["регуляризирующий"][10]["rmse_test"] - 12, "новый сезон,\nрегуляризирующий", fontsize=8.5)
ax.set_xlim(-0.3, 13.6)
ax.set_ylim(0, 270)
ax.set_xticks(DEGREES)
ax.set_xlabel("степень полинома")
ax.set_ylabel("RMSE, броней в неделю")
style.title(ax, "Ошибка на обучении и на новом сезоне", "новый сезон: ожидаемая ошибка при известной истине")
style.save(fig, IMG / "b5_regularization.png")

# %% [markdown]
# ## 4. Кросс-валидация своими руками
#
# В жизни следующего сезона ещё нет. Имитируем его: прячем часть данных, обучаем модель на
# остальном и проверяем на спрятанном.
# — LOO (leave-one-out): по очереди прячем каждую из 18 недель — 18 обучений на модель;
# — 6 групп (k-fold): недели 1, 7, 13 — первая группа, 2, 8, 14 — вторая и т. д. — 6 обучений.
# Качество меряем логарифмической оценкой: log p(спрятанная неделя | модель без неё),
# усреднённой по выборке апостериора. В шкале отклонения это −2 · сумма; меньше — лучше.

# %%
def cv_deviance(d, sp, folds):
    pointwise = np.zeros(n)
    for k, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        q = fit(d, sp, train_idx)
        B, sig = draws(q, size=1000, seed=100 + k)
        pointwise[test_idx] = lpd(loglik_matrix(B, sig, test_idx))
    return -2 * pointwise.sum(), pointwise


loo_folds = [np.array([i]) for i in range(n)]
group_folds = [np.arange(k, n, 6) for k in range(6)]
t_cv = time.time()
for pname, sp in PRIORS.items():
    for d in DEGREES:
        res[pname][d]["dev_loo"], res[pname][d]["loo_i"] = cv_deviance(d, sp, loo_folds)
        res[pname][d]["dev_kfold"], _ = cv_deviance(d, sp, group_folds)
print(f"Кросс-валидация: {2 * len(DEGREES) * (n + 6)} обучений, {time.time() - t_cv:.0f} с")

# Какая неделя «взрывает» LOO у степени 10 с почти плоским априором?
flat = res["почти плоский"]
worst = int(np.argmin(flat[10]["loo_i"]))
keep = np.setdiff1d(np.arange(n), [worst])
print(f"Худшая неделя для LOO, степень 10, почти плоский: {WEEKS[worst]} (факт {y[worst]:.0f} броней)")
loo_fits = {}
for d in [4, 10]:
    for pname, sp in PRIORS.items():
        q = fit(d, sp, keep)
        loo_fits[(d, pname)] = q
        print(f"   степень {d:2d}, «{pname}»: прогноз без этой недели {demand(q, x[[worst]])[0]:8.0f}; "
              f"вклад в LOO-отклонение {-2 * res[pname][d]['loo_i'][worst]:8.1f}")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 3.8), sharey=True)
for ax, pname in zip(axes, PRIORS):
    ax.scatter(WEEKS[keep], y[keep], s=20, color=style.INK, zorder=3)
    ax.scatter(WEEKS[worst], y[worst], s=90, facecolors="none", edgecolors=style.INK, lw=1.5, zorder=4)
    style.label(ax, WEEKS[worst] - 0.4, y[worst] - 70, "спрятанная\nнеделя", ha="right", fontsize=8.5)
    for d, c in [(4, style.C1), (10, style.C2)]:
        ax.plot(wf, np.clip(demand(loo_fits[(d, pname)], xf), -200, 1500), color=c, lw=2)
    ax.set_ylim(0, 1250)
    ax.set_xlabel("неделя года")
    style.title(ax, f"Априор «{pname}»", "синяя — степень 4, оранжевая — степень 10")
axes[0].set_ylabel("бронирований в неделю")
style.note(fig, f"Модели обучены на 17 неделях без недели {WEEKS[worst]}; кружок — спрятанная неделя, которую "
                "нужно предсказать. Данные синтетические.")
style.save(fig, IMG / "b5_loo.png")

# %% [markdown]
# ## 5. WAIC по выборке апостериора — вручную
#
# Обучение одно, прятать ничего не нужно. Берём матрицу log p(y_i | θ_s) по выборкам s и
# неделям i:
# — lppd = Σ_i log(среднее_s p(y_i | θ_s)) — качество на обучающих данных;
# — штраф p_WAIC = Σ_i дисперсия_s log p(y_i | θ_s) — насколько предсказание каждой недели
#   зависит от неопределённости параметров (оценка «эффективного числа параметров»);
# — WAIC = −2 · (lppd − p_WAIC).
# Диагностика: если у отдельной недели дисперсия больше 0,4, WAIC для неё ненадёжен.

# %%
for pname in PRIORS:
    for d in DEGREES:
        L = res[pname][d]["L"]
        lppd = lpd(L).sum()
        var_i = L.var(axis=0, ddof=1)
        res[pname][d].update(lppd=lppd, p_waic=var_i.sum(), waic=-2 * (lppd - var_i.sum()),
                             waic_bad=int((var_i > 0.4).sum()))

for pname in PRIORS:
    print(f"Априор «{pname}»: отклонение, меньше — лучше")
    print(" степень  обучение   WAIC  p_WAIC  недель>0,4      LOO  6 групп  новый сезон")
    for d in DEGREES:
        rr_ = res[pname][d]
        print(f"   {d:2d}    {rr_['dev_train']:7.1f}  {rr_['waic']:6.1f}  {rr_['p_waic']:5.1f}  {rr_['waic_bad']:6d}     "
              f"{rr_['dev_loo']:8.1f} {rr_['dev_kfold']:8.1f}  {rr_['dev_test']:8.1f}")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 4.0), sharey=True)
YMAX = 70
for ax, pname in zip(axes, PRIORS):
    rr_ = res[pname]
    ax.plot(DEGREES, [rr_[d]["dev_train"] for d in DEGREES], color=style.GREY, marker="o", ms=4)
    ax.plot(DEGREES, [rr_[d]["waic"] for d in DEGREES], color=style.C1, marker="o", ms=4)
    loo = np.array([rr_[d]["dev_loo"] for d in DEGREES])
    ax.plot(DEGREES, np.minimum(loo, YMAX + 20), color=style.C2, marker="s", ms=4)
    for d in DEGREES:
        if loo[d] > YMAX:
            style.label(ax, d, YMAX - 3, f"LOO\n{style.fmt(loo[d], 0)}", fontsize=8, ha="center", va="top")
    ax.plot(DEGREES, [rr_[d]["dev_test"] for d in DEGREES], color=style.TRUTH, ls="--", lw=1.5)
    ax.set_xticks(DEGREES)
    ax.set_xlabel("степень полинома")
    ax.set_title(f"априор «{pname}»", loc="left", fontsize=11)
    ax.set_ylim(-25, YMAX)
axes[0].set_ylabel("отклонение: −2 · лог-оценка")
style.label(axes[1], 5.2, -5, "серая — обучение\nсиняя — WAIC\nоранжевая — LOO\nпунктир — новый сезон",
            va="top", fontsize=8.5)
fig.suptitle("Оценки качества на новых данных по одному сезону и истинное качество", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5, y=1.08)
style.note(fig, "Пунктир — среднее по 200 симуляциям следующего сезона (известно только в симуляции). "
                "Меньше — лучше. Данные синтетические.")
style.save(fig, IMG / "b5_criteria.png")

# %% [markdown]
# ## 6. Идея PSIS-LOO: LOO без 18 переобучений
#
# Апостериор без недели i можно получить из полного апостериора, перевзвесив выборки с весами,
# пропорциональными 1 / p(y_i | θ_s) (выборка по значимости, importance sampling). Беда в том,
# что веса бывают очень неравными: одна-две выборки забирают почти весь вес, и оценка
# становится шумной. PSIS сглаживает самые большие веса распределением Парето, а его параметр k
# служит диагностикой: k > 0,7 — этой оценке верить нельзя. Здесь посчитаем обычные веса.

# %%
print("Выборка по значимости (почти плоский априор): доля веса у самой тяжёлой выборки")
for d in DEGREES:
    rr_ = res["почти плоский"][d]
    L = rr_["L"]
    logw = -L                                                   # веса ∝ 1 / p(y_i | θ_s)
    w = np.exp(logw - logsumexp(logw, axis=0))
    share = w.max(axis=0)
    is_lpd = -(logsumexp(-L, axis=0) - np.log(L.shape[0]))     # log(1 / среднее(1/p))
    rr_["dev_is"] = -2 * is_lpd.sum()
    print(f"   степень {d:2d}: худшая неделя {WEEKS[share.argmax()]} — доля {share.max():.3f}; "
          f"недель с долей > 0,1: {(share > 0.1).sum():2d}; LOO по весам {rr_['dev_is']:7.1f}; "
          f"честный LOO {rr_['dev_loo']:8.1f}")

# %% [markdown]
# ## 7. Выбор модели
#
# Сравниваем модели по LOO и WAIC, а не по ошибке на обучении. Разница между моделями тоже
# неопределённа: её стандартную ошибку считаем по вкладам отдельных недель.

# %%
for pname in PRIORS:
    rr_ = res[pname]
    pick = {k: min(DEGREES, key=lambda d: rr_[d][k]) for k in ["dev_train", "waic", "dev_loo", "dev_kfold", "dev_test"]}
    print(f"Априор «{pname}»: лучшая степень по обучению {pick['dev_train']}, по WAIC {pick['waic']}, "
          f"по LOO {pick['dev_loo']}, по 6 группам {pick['dev_kfold']}, на новом сезоне {pick['dev_test']}")

reg = res["регуляризирующий"]
best = min(DEGREES, key=lambda d: reg[d]["dev_loo"])
for d in [2, 3, 6, 10]:
    diff = reg[d]["loo_i"] - reg[best]["loo_i"]
    print(f"LOO, регуляризирующий: степень {d} против {best}: разница отклонения "
          f"{-2 * diff.sum():.1f} ± {2 * np.sqrt(n * diff.var()):.1f}")
print(f"Степень {best} с регуляризирующим априором: RMSE на новом сезоне {reg[best]['rmse_test']:.1f}; "
      f"лучшее возможное среди степеней {min(reg[d]['rmse_test'] for d in DEGREES):.1f}")
print(f"Время практики: {time.time() - T0:.0f} с")

# %% [markdown]
# ## 8. Бритва Оккама: правдоподобие модели целиком
#
# Новая карточка отеля: 100 просмотров, k броней. Две модели. «Как обычно»: конверсия около 10%, априор
# Beta(50, 450). «Любая»: равномерный априор от 0 до 100%. Вероятность увидеть k под каждой моделью —
# интеграл по всем её конверсиям; для пары «бета и биномиальное» он считается точно.

# %%
from scipy import stats

ks = np.arange(0, 101)
usual, anyp = stats.betabinom(100, 50, 450), stats.betabinom(100, 1, 1)
print("«как обычно»: 95% конверсий в априоре между", " и ".join(f"{100 * v:.1f}%" for v in stats.beta(50, 450).ppf([0.025, 0.975])))
print(f"сумма вероятностей по всем k: {usual.pmf(ks).sum():.3f} и {anyp.pmf(ks).sum():.3f}; «любая» даёт каждому k по {anyp.pmf(10):.4f}")
for k_ in (10, 14, 16, 18, 20, 30):
    a, b = usual.pmf(k_), anyp.pmf(k_)
    best = stats.binom(100, k_ / 100).pmf(k_)
    print(f"броней {k_}: «как обычно» {a:.4f}, «любая» {b:.4f}, отношение {a / b:.2f}; вероятность «как обычно» при равных шансах {a / (a + b):.2f}; лучшая точка «любой» дала бы {best:.3f}")
narrower = stats.betabinom(100, 2, 18)
print(f"если «любую» заменить на Beta(2, 18): при 10 бронях отношение {usual.pmf(10) / narrower.pmf(10):.2f}, при 20 — {usual.pmf(20) / narrower.pmf(20):.2f}")
fig, ax = style.figure(size=(8.6, 4.0))
show = ks[:41]
ax.bar(show, usual.pmf(show), width=0.8, color=style.C1, label="«как обычно»: около 10%")
ax.step(np.r_[show, 41] - 0.5, np.r_[anyp.pmf(show), anyp.pmf(40)], where="post", color=style.C2, lw=2, label="«любая»: от 0 до 100%")
ax.set_xlabel("броней на 100 просмотров")
ax.set_ylabel("вероятность по модели")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend(loc="upper right")
style.title(ax, "Что обещает каждая модель до того, как увидела данные", "по всем k от 0 до 100 каждая модель раздаёт ровно 100%")
style.save(fig, IMG / "b5_occam.png")

# %% [markdown]
# ## Задания
#
# 1. Сократите прошлый сезон до 12 недель (`WEEKS = np.arange(22, 34)`). Какую степень теперь
#    выбирает LOO и насколько сильнее переобучается степень 10 с почти плоским априором?
# 2. Подберите ширину априора s для степени 10 по LOO: s = 0,3; 1; 3; 10; 100; 1000. Совпадает
#    ли лучшее s по LOO с лучшим по ошибке на новом сезоне (раздел 3)?
# 3. Посчитайте WAIC для степени 10 с почти плоским априором на 500 и на 8 000 выборках
#    апостериора. Стабилен ли штраф p_WAIC? Что это говорит о надёжности WAIC для такой модели?
# 4. Замените 6 перемешанных групп на 6 блоков по 3 соседние недели (`np.arange(k, k + 3)`).
#    Что происходит с полиномами высоких степеней на крайних блоках и почему?
