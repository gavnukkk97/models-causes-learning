"""Практика К2. Случайный лес и бустинг: усреднение, градиентный спуск деревьями, важность признаков.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k2.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К2. Случайный лес и бустинг
#
# В К1 одно дерево прошло 72% пути от «одной доли для всех» до потолка и сильно менялось от
# выгрузки к выгрузке. Есть два способа сделать из слабых деревьев сильную модель:
# усреднить много независимых деревьев (лес) или складывать маленькие деревья так, чтобы
# каждое исправляло ошибки предыдущих (бустинг).
#
# В этой практике мы:
# 1. усредним сотни деревьев и увидим, как падает ошибка;
# 2. проверим формулу, которая объясняет, почему лес лучше простого усреднения;
# 3. получим бесплатную проверку по броням «вне мешка»;
# 4. напишем градиентный бустинг в 15 строк и сверим его со scikit-learn;
# 5. подберём шаг, число деревьев и глубину;
# 6. сравним модели на выборках разного размера;
# 7. проверим, можно ли верить важности признаков.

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
IMG = ROOT / "course" / "tracks" / "tabular" / "images"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from lib import style
from lib.bookings import RU, make_bookings, matrix
from lib.world import logistic, logit

style.setup()
JOBS = 4      # сколько ядер занимать


def in_threads(fn, tasks):
    """Считает независимые задачи в нескольких потоках, порядок результатов сохраняется."""
    return Parallel(n_jobs=JOBS, prefer="threads")(delayed(fn)(*t) for t in tasks)

# %% [markdown]
# ## 1. Те же брони, те же мерки
#
# **Ошибка вероятности** — средний квадрат разницы между обещанной вероятностью и исходом (0 или 1).
# **Промах** — типичное расстояние до истинной вероятности, в п.п.; виден только в симуляции.

# %%
train, new = make_bookings(4000, seed=1), make_bookings(20_000, seed=999)
X, y = matrix(train), train["cancel"].to_numpy()
Xn, yn, pn = matrix(new), new["cancel"].to_numpy(), new["p_true"].to_numpy()
Xn32 = Xn.to_numpy(np.float32)      # для деревьев по одному: без повторных преобразований


def brier(p, t=yn):
    return float(np.mean((p - t) ** 2))


def miss(p, truth=pn):
    return float(100 * np.sqrt(np.mean((p - truth) ** 2)))


CONST, CEIL = brier(np.full(len(yn), y.mean())), brier(pn)
logreg = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
tree = DecisionTreeClassifier(ccp_alpha=0.0015, random_state=0).fit(X, y)       # лучшее дерево из К1
print(f"одна доля для всех {CONST:.4f}, регрессия {brier(logreg.predict_proba(Xn)[:, 1]):.4f}, дерево из К1 {brier(tree.predict_proba(Xn)[:, 1]):.4f}, потолок {CEIL:.4f}")

# %% [markdown]
# ## 2. Усредняем: бэггинг и случайный лес
#
# **Бэггинг**: берём из 4 000 броней случайную выборку с возвращением того же размера, растим большое
# дерево, повторяем много раз и усредняем вероятности. **Случайный лес** — то же самое, но в каждом
# разрезе дереву показывают только несколько случайных признаков (здесь 3 из 13).

# %%
def staged_forest(max_features, trees=300, seed=0):
    m = RandomForestClassifier(trees, max_features=max_features, min_samples_leaf=5, random_state=seed, n_jobs=JOBS, oob_score=True).fit(X, y)
    each = np.array([t.predict_proba(Xn32)[:, 1] for t in m.estimators_])
    return m, each, np.cumsum(each, axis=0) / np.arange(1, trees + 1)[:, None]


bag, bag_each, bag_avg = staged_forest(None)
forest, for_each, for_avg = staged_forest(3)
bag_err = np.array([brier(p) for p in bag_avg])
for_err = np.array([brier(p) for p in for_avg])
print(f"одно большое дерево: в среднем {np.mean([brier(p) for p in bag_each]):.4f}")
for b in (1, 5, 10, 30, 100, 300):
    print(f"деревьев {b:>3}: бэггинг {bag_err[b - 1]:.4f}, лес {for_err[b - 1]:.4f}")
print(f"промах при 300: бэггинг {miss(bag_avg[-1]):.1f}, лес {miss(for_avg[-1]):.1f} п.п.")

# %%
fig, ax = style.figure(size=(8.6, 4.5))
b = np.arange(1, 301)
ax.plot(b, bag_err, color=style.C2)
ax.plot(b, for_err, color=style.C1)
ax.axhline(brier(tree.predict_proba(Xn)[:, 1]), color=style.GREY, lw=1.6)
ax.axhline(CEIL, color=style.TRUTH, ls="--", lw=1.3)
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300])
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
ax.minorticks_off()
ax.set_xlim(1, 310)
ax.set_xlabel("сколько деревьев усредняем (логарифмическая шкала)")
ax.set_ylabel("ошибка вероятности")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.legend(["бэггинг: деревьям видны все 13 признаков", "случайный лес: 3 случайных признака в разрезе", "лучшее одиночное дерево из К1", "потолок"], loc="upper right")
style.title(ax, "Ошибка и число деревьев в среднем", "учили на 4 000 броней, проверяли на 20 000")
style.save(fig, IMG / "k2_forest.png")

# %% [markdown]
# ## 3. Почему усреднение помогает и почему не до конца
#
# Прогноз одного дерева для брони колеблется от выгрузки к выгрузке с дисперсией σ². Если бы
# деревья были независимы, среднее по B деревьям колебалось бы в B раз слабее. Но они учатся на
# одних и тех же бронях, и их прогнозы связаны с корреляцией ρ. Тогда дисперсия среднего —
#
# ρσ² + (1 − ρ)σ² / B.
#
# Второе слагаемое исчезает с ростом B, первое остаётся. Проверим: 40 разных выгрузок, в каждой по
# 30 деревьев. По первым 10 деревьям оценим ρ и σ², а предскажем дисперсию для других B.

# %%
points = matrix(make_bookings(400, seed=77)).to_numpy(np.float32)
B_ALL, SETS = 30, 40


def tree_table(max_features):
    """Прогнозы: выгрузка × дерево × бронь."""

    def one_set(s):
        d = make_bookings(1000, seed=8000 + s)
        m = RandomForestClassifier(B_ALL, max_features=max_features, min_samples_leaf=5, random_state=s).fit(matrix(d).to_numpy(), d["cancel"])
        return [t.predict_proba(points)[:, 1] for t in m.estimators_]

    return np.array(in_threads(one_set, [(s,) for s in range(SETS)]))


def variance_parts(T):
    """σ² и ρ: ковариация двух деревьев одной выгрузки, делённая на дисперсию одного дерева."""
    c = T - T.mean(axis=(0, 1), keepdims=True)
    s2 = (c**2).mean()
    b = T.shape[1]
    cov = ((c.sum(axis=1) ** 2 - (c**2).sum(axis=1)) / (b * (b - 1))).mean()
    return s2, cov / s2


fig, ax = style.figure(size=(8.6, 4.4))
for name, mf, col in [("бэггинг", None, style.C2), ("случайный лес", 3, style.C1)]:
    T = tree_table(mf)
    s2, rho = variance_parts(T[:, :10])
    bs = np.array([1, 2, 3, 5, 10, 20, 30])
    seen = np.array([T[:, :k].mean(axis=1).var(axis=0, ddof=1).mean() for k in bs])
    formula = rho * s2 + (1 - rho) * s2 / bs
    print(f"{name}: σ² = {s2:.4f}, ρ = {rho:.3f}, предел ρσ² = {rho * s2:.4f}")
    print("   B:", bs.tolist(), "\n   в симуляции:", seen.round(4).tolist(), "\n   по формуле: ", formula.round(4).tolist())
    grid = np.linspace(1, 30, 200)
    ax.plot(grid, 1000 * (rho * s2 + (1 - rho) * s2 / grid), color=col, label=f"{name}: формула")
    ax.plot(bs, 1000 * seen, "o", color=col, ms=6, label=f"{name}: симуляция")
    ax.axhline(1000 * rho * s2, color=col, ls=":", lw=1.2)
ax.set_xlim(0, 31)
ax.set_ylim(0)
ax.set_xlabel("сколько деревьев усредняем")
ax.set_ylabel("дисперсия прогноза, × 0,001")
ax.legend(loc="upper right")
style.title(ax, "Дисперсия среднего по B деревьям", "40 выгрузок по 1 000 броней; пунктир — предел ρσ² при бесконечном числе деревьев")
style.save(fig, IMG / "k2_variance.png")

# %% [markdown]
# ## 4. Бесплатная проверка: брони «вне мешка»
#
# В выборку с возвращением попадает не каждая бронь. Для каждой брони можно взять только те
# деревья, которые её не видели, и усреднить их прогнозы: получится честная проверка без
# отдельной валидации (out-of-bag, OOB).

# %%
r = np.random.default_rng(0)
inside = np.mean([len(np.unique(r.integers(0, 4000, 4000))) / 4000 for _ in range(200)])
print(f"в одну выборку попадает {inside:.3f} разных броней; теория: {1 - np.exp(-1):.3f}")
print(f"лес: на своих бронях {brier(forest.predict_proba(X)[:, 1], y):.4f}, вне мешка {brier(forest.oob_decision_function_[:, 1], y):.4f}, на новых {for_err[-1]:.4f}")

# %% [markdown]
# ## 5. Бустинг своими руками
#
# Бустинг складывает маленькие деревья. Прогноз живёт на шкале логита: F(x). Каждый шаг:
# 1. считаем вероятности p = 1 / (1 + e^(−F));
# 2. остаток y − p — это антиградиент кросс-энтропии: в какую сторону и как сильно двигать F у каждой брони;
# 3. учим маленькое дерево предсказывать остаток — так шаг распространяется и на новые брони;
# 4. прибавляем дерево к F с шагом обучения.
#
# Это градиентный спуск из Н3, только вместо весов двигаются сами прогнозы.


# %%
def boost(X, y, trees=100, rate=0.1, depth=3, min_leaf=1):
    start = logit(y.mean())
    F = np.full(len(y), start)
    steps = []
    for _ in range(trees):
        p = logistic(F)
        t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=0).fit(X, y - p)
        leaf = t.apply(X)
        up = np.bincount(leaf, y - p, t.tree_.node_count)            # сумма остатков в листе
        down = np.bincount(leaf, p * (1 - p), t.tree_.node_count)    # кривизна потерь: шаг Ньютона
        value = np.divide(up, down, out=np.zeros_like(up), where=down > 0)
        F += rate * value[leaf]
        steps.append((t, value))
    return start, rate, steps


def boost_predict(model, X, trees=None):
    start, rate, steps = model
    F = np.full(len(X), start)
    for t, value in steps[:trees]:
        F += rate * value[t.apply(X)]
    return logistic(F)


mine = boost(X.to_numpy(), y, trees=100, rate=0.1, depth=3)
sk = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0).fit(X.to_numpy(), y)
pm, ps = boost_predict(mine, Xn.to_numpy()), sk.predict_proba(Xn.to_numpy())[:, 1]
print(f"свой бустинг {brier(pm):.4f}, scikit-learn {brier(ps):.4f}; вероятности совпали у {np.mean(np.abs(pm - ps) < 1e-6):.3f} броней")

# %%
one = train[train["free_cancel"] == 1]
x1, y1 = one[["lead"]].to_numpy(float), one["cancel"].to_numpy()
wide = make_bookings(200_000, seed=5)
wide = wide[(wide["free_cancel"] == 1) & (wide["lead"] < 120)]
truth = wide.groupby(wide["lead"] // 4 * 4 + 2)["p_true"].mean()
gx = np.arange(0, 121, dtype=float)
model1 = boost(x1, y1, trees=1000, rate=0.3, depth=2, min_leaf=3)
fig, axes = style.figure(1, 4, size=(11.5, 3.6), sharey=True)
for ax, m in zip(axes, [1, 5, 20, 1000]):
    ax.plot(truth.index, truth, color=style.TRUTH, ls="--", lw=1.4)
    p = boost_predict(model1, gx[:, None], m)
    ax.step(gx, p, color=style.C1, where="mid", lw=1.8)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("глубина брони, дней")
    word = "дерево" if m == 1 else "деревьев"
    style.title(ax, f"{style.fmt(m, 0)} {word}")
    print(f"{m} деревьев: промах кривой {100 * np.sqrt(np.mean((np.interp(truth.index, gx, p) - truth) ** 2)):.1f} п.п.")
axes[0].set_ylabel("вероятность отмены")
axes[0].legend(["истина", "бустинг"], loc="upper left")
style.save(fig, IMG / "k2_steps.png")

# %% [markdown]
# ## 6. Шаг, число деревьев, глубина
#
# В лесу лишние деревья не вредят. В бустинге вредят: каждое новое дерево подгоняет модель всё
# ближе к обучающим броням.

# %%
def rate_curve(rate, trees):
    m = GradientBoostingClassifier(n_estimators=trees, learning_rate=rate, max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y)
    return m, np.array([brier(p[:, 1]) for p in m.staged_predict_proba(Xn)])


plan = [(1.0, 300), (0.2, 500), (0.05, 1000)]
curves = {}
for (rate, trees), (m, e) in zip(plan, in_threads(rate_curve, plan)):
    curves[rate] = e
    k = curves[rate].argmin()
    print(f"шаг {rate}: лучшее число деревьев {k + 1}, ошибка {curves[rate][k]:.4f}, в конце ({trees}) {curves[rate][-1]:.4f}, на обучении в конце {brier(m.predict_proba(X)[:, 1], y):.4f}")

fig, ax = style.figure(size=(8.6, 4.5))
ax.plot(np.arange(1, 301), for_err, color=style.GREY, lw=1.6)
for (rate, e), col in zip(curves.items(), [style.C2, style.C3, style.C1]):
    ax.plot(np.arange(1, len(e) + 1), e, color=col)
    k = e.argmin()
    ax.plot([k + 1], [e[k]], "o", color=col, ms=7)
ax.axhline(CEIL, color=style.TRUTH, ls="--", lw=1.3)
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300, 1000])
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
ax.minorticks_off()
ax.set_ylim(0.124, 0.185)
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.set_xlabel("число деревьев (логарифмическая шкала)")
ax.set_ylabel("ошибка вероятности на новых бронях")
ax.legend(handles=[Line2D([], [], color=c, lw=2, ls=ls) for c, ls in [(style.C2, "-"), (style.C3, "-"), (style.C1, "-"), (style.GREY, "-"), (style.TRUTH, "--")]],
          labels=["бустинг, шаг 1", "бустинг, шаг 0,2", "бустинг, шаг 0,05", "случайный лес", "потолок"], loc=(0.33, 0.66))
style.title(ax, "Ошибка бустинга: шаг и число деревьев", "деревья глубины 3; точка — лучшее число деревьев")
style.save(fig, IMG / "k2_rate.png")

# %%
# Число деревьев в жизни выбирают не по новым броням, а кросс-валидацией на своих.
folds = list(KFold(5, shuffle=True, random_state=0).split(X))
settings = dict(learning_rate=0.05, min_samples_leaf=20, subsample=0.5, random_state=0)


def fold_errors(depth, trees, tr, te):
    m = GradientBoostingClassifier(n_estimators=trees, max_depth=depth, **settings).fit(X.iloc[tr], y[tr])
    return depth, np.array([((p[:, 1] - y[te]) ** 2).sum() for p in m.staged_predict_proba(X.iloc[te])]) / len(y)


grid = {1: 400, 2: 300, 3: 200, 6: 120}      # глубина → сколько деревьев пробуем
done = in_threads(fold_errors, [(d, t, tr, te) for d, t in grid.items() for tr, te in folds])
models = {}
for depth in grid:
    cv_curve = sum(e for d, e in done if d == depth)
    k = int(cv_curve.argmin()) + 1
    e = cv_curve[k - 1]
    m = GradientBoostingClassifier(n_estimators=k, max_depth=depth, **settings).fit(X, y)
    p = m.predict_proba(Xn)[:, 1]
    models[depth] = (m, e)
    print(f"глубина {depth}: деревьев по кросс-валидации {k}, кросс-валидация {e:.4f}, на новых {brier(p):.4f}, промах {miss(p):.1f} п.п.")
best_depth = min(models, key=lambda d: models[d][1])
gbm = models[best_depth][0]
print("глубина, выбранная кросс-валидацией:", best_depth)

# %% [markdown]
# ## 7. Итог: кто ближе к потолку
#
# ROC AUC — вероятность того, что отменённой брони модель даст балл выше, чем неотменённой,
# если взять по одной наугад. Подробно о нём — в К3.

# %%
final = {
    "одна доля для всех": np.full(len(yn), y.mean()),
    "логистическая регрессия": logreg.predict_proba(Xn)[:, 1],
    "одно дерево (К1)": tree.predict_proba(Xn)[:, 1],
    "бэггинг, 300 деревьев": bag_avg[-1],
    "случайный лес, 300 деревьев": for_avg[-1],
    "бустинг": gbm.predict_proba(Xn)[:, 1],
    "потолок": pn,
}
for k, p in final.items():
    print(f"{k:<30} ошибка {brier(p):.4f}  промах {miss(p):5.1f} п.п.  путь {(CONST - brier(p)) / (CONST - CEIL):.2f}  AUC {roc_auc_score(yn, p):.3f}")

# %% [markdown]
# ## 8. Сколько нужно данных
#
# Повторим сравнение на выборках от 250 до 16 000 броней, по 5 разных выгрузок каждого размера
# (по 3 — для самых больших).
# Для скорости берём `HistGradientBoostingClassifier` — быстрый бустинг из scikit-learn, родственник
# LightGBM. Он сам откладывает пятую часть выборки и останавливается, когда ошибка на ней перестала
# падать (ранняя остановка из Н8); потом учим его заново на всей выборке с найденным числом шагов.

# %%
sizes = [250, 500, 1000, 2000, 4000, 8000, 16000]
Xs, ps_true = Xn.iloc[:4000], pn[:4000]
kw = dict(learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, random_state=0)


def one_run(n, s):
    d = make_bookings(n, seed=20_000 + 100 * s + n)
    A, t = matrix(d), d["cancel"].to_numpy()
    with threadpool_limits(1):                    # потоки уже заняты разными выгрузками
        probe = HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.2, n_iter_no_change=20, **kw).fit(A, t)
        fits = {
            "логистическая регрессия": make_pipeline(StandardScaler(), LogisticRegression()).fit(A, t),
            "случайный лес": RandomForestClassifier(100, max_features=3, min_samples_leaf=5, random_state=0).fit(A, t),
            "бустинг": HistGradientBoostingClassifier(max_iter=max(1, probe.n_iter_ - 20), early_stopping=False, **kw).fit(A, t),
        }
        return [(n, name, miss(m.predict_proba(Xs)[:, 1], ps_true)) for name, m in fits.items()]


rows = sum(in_threads(one_run, [(n, s) for n in sizes for s in range(5 if n <= 4000 else 3)]), [])
learn = pd.DataFrame(rows, columns=["n", "модель", "промах"]).pivot_table(index="n", columns="модель", values="промах")
print(learn.round(1).to_string())

# %%
fig, ax = style.figure(size=(8.6, 4.4))
for name, col in [("логистическая регрессия", style.C2), ("случайный лес", style.C3), ("бустинг", style.C1)]:
    ax.plot(learn.index, learn[name], "o-", color=col, label=name)
ax.set_xscale("log")
ax.set_xticks(sizes)
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
ax.minorticks_off()
ax.set_ylim(0)
ax.set_xlabel("броней в обучении (логарифмическая шкала)")
ax.set_ylabel("промах мимо истинной вероятности, п.п.")
ax.legend(loc="lower left")
style.title(ax, "Сколько данных нужно каждой модели", "среднее по 3–5 выгрузкам каждого размера; 0 — потолок")
style.save(fig, IMG / "k2_learning.png")

# %% [markdown]
# ## 9. Важность признаков: чему верить
#
# Встроенная важность леса складывает выигрыш от всех разрезов по признаку, посчитанный на
# обучающих бронях. Другой способ — перемешать значения признака на новых бронях и посмотреть,
# насколько вырастет ошибка. Вырастим лес с большими деревьями (лист от одной брони, как в
# scikit-learn по умолчанию) и сравним.

# %%
default = RandomForestClassifier(300, random_state=0, n_jobs=JOBS).fit(X, y)
built_in = pd.Series(default.feature_importances_, index=X.columns)
pi = permutation_importance(forest, Xn.iloc[:4000], yn[:4000], scoring="neg_brier_score", n_repeats=3, random_state=0)
perm = pd.Series(pi.importances_mean, index=X.columns)
imp = pd.DataFrame({"встроенная": built_in, "перемешивание, × 0,001": 1000 * perm}).sort_values("встроенная", ascending=False)
print(imp.round(3).to_string())
NOISE = ["hour", "weekday", "guests", "iOS", "Веб", "реклама"]
print(f"на признаки, которые ни на что не влияют, приходится {built_in[NOISE].sum():.3f} встроенной важности")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.6), sharey=True)
order = imp.index[::-1]
names = [RU.get(s, s) for s in order]
cols = [style.GREY if s in NOISE else style.C1 for s in order]
axes[0].barh(names, built_in[order], color=cols, height=0.65)
axes[0].xaxis.set_major_locator(MultipleLocator(0.05))
axes[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].set_xlabel("доля в общей важности")
style.title(axes[0], "Встроенная важность леса", "по обучающим броням; серые признаки ни на что не влияют")
axes[1].barh(names, 1000 * perm[order], color=cols, height=0.65)
axes[1].set_xlabel("рост ошибки, × 0,001")
style.title(axes[1], "Важность через перемешивание", "по 4 000 новых броней")
for ax in axes:
    ax.grid(axis="y", visible=False)
style.save(fig, IMG / "k2_importance.png")

# %% [markdown]
# ## Задания
#
# 1. В разделе 2 поменяйте число признаков в разрезе: 1, 3, 6, 13. Где ошибка наименьшая? Объясните
#    через ρ и σ².
# 2. В `boost` замените остаток `y - p` на остаток для квадрата ошибки: F живёт прямо на шкале вероятности,
#    шаг — среднее остатка в листе. Что может пойти не так с прогнозами?
# 3. Добавьте в `X` и `Xn` копию признака `lead` с небольшим шумом. Что стало с важностью глубины
#    через перемешивание? А с ошибкой модели?
# 4. Обучите лес и бустинг на бронях с глубиной до 30 дней, а проверьте на более дальних. Насколько
#    выросла ошибка по сравнению с обучением на всех бронях? Помогает ли больше деревьев?
