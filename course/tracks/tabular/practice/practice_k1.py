"""Практика К1. Деревья решений: разрез, рост, глубина, обрезка, неустойчивость.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k1.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К1. Деревья решений
#
# «Чемодан» продаёт отели, и примерно каждую пятую бронь отменяют. Продакт спрашивает: какие
# именно брони отменяют и можно ли описать их простыми правилами? Дерево решений отвечает
# ровно в такой форме: «если бесплатная отмена и до заезда больше месяца, то…».
#
# В этой практике мы:
# 1. найдём лучший разрез перебором, своими руками;
# 2. из одного разреза вырастим дерево и сверим его со scikit-learn;
# 3. увидим, как дерево делит плоскость признаков на прямоугольники;
# 4. посмотрим, что делает с ошибкой глубина, и обрежем дерево кросс-валидацией;
# 5. сравним дерево с логистической регрессией и проверим, где оно беспомощно;
# 6. переобучим дерево на других бронях и увидим, как легко оно меняется.
#
# Данные синтетические: механизм отмены записан в `course/lib/bookings.py`, поэтому у каждой
# брони известна истинная вероятность отмены. Лучше неё не предскажет никто — это потолок.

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
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from lib import style
from lib.bookings import RU, make_bookings, matrix

style.setup()

# %% [markdown]
# ## 1. Данные: брони и отмены
#
# 4 000 прошлых броней, про которые уже известно, чем они кончились, — на них учимся.
# Ещё 20 000 «новых» броней из того же механизма — только для проверки.

# %%
train, new = make_bookings(4000, seed=1), make_bookings(20_000, seed=999)
X, y = matrix(train), train["cancel"].to_numpy()
Xn, yn, pn = matrix(new), new["cancel"].to_numpy(), new["p_true"].to_numpy()

print(f"броней: {len(train)}, признаков: {X.shape[1]}, доля отмен: {y.mean():.3f}; на новых: {yn.mean():.3f}")
far = np.where(train["lead"] > 30, "дальше 30 дней", "до 30 дней")
fc = np.where(train["free_cancel"] == 1, "бесплатная отмена", "без неё")
print(train.pivot_table(values="cancel", index=fc, columns=far, aggfunc=["mean", "size"]).round(3))

# %% [markdown]
# ## 2. Один разрез: перебираем вопросы
#
# Группа броней «чистая», если в ней почти все отменены или почти никто. Меру нечистоты
# возьмём такую: p·(1 − p), где p — доля отмен в группе. Это средний квадрат ошибки, если всем
# броням группы назначить одну и ту же вероятность p. Чем лучше разрез, тем сильнее падает
# средняя нечистота двух половин. (Нечистота Джини — то же самое, умноженное на два.)


# %%
def best_split(x: np.ndarray, t: np.ndarray, min_leaf: int = 1):
    """Лучший порог для одного признака. Возвращает (выигрыш, порог, все пороги, все выигрыши)."""
    order = np.argsort(x, kind="stable")
    xs, ts = x[order], t[order]
    n = len(ts)
    nl = np.arange(1, n)                       # сколько броней слева
    sl = np.cumsum(ts)[:-1]                    # сколько отмен слева
    pl, pr = sl / nl, (ts.sum() - sl) / (n - nl)
    p = ts.mean()
    gain = p * (1 - p) - (nl * pl * (1 - pl) + (n - nl) * pr * (1 - pr)) / n
    ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (n - nl >= min_leaf)   # одинаковые значения не разделить
    if not ok.any():
        return 0.0, None, np.array([]), np.array([])
    cuts = (xs[1:] + xs[:-1]) / 2
    k = np.argmax(np.where(ok, gain, -1))
    return gain[k], cuts[k], cuts[ok], gain[ok]


p0 = y.mean()
print(f"нечистота до разреза: {p0 * (1 - p0):.4f}")
rows = []
for name in X.columns:
    g, c, _, _ = best_split(X[name].to_numpy(), y)
    left = X[name] <= c
    rows.append((name, c, g, left.sum(), y[left].mean(), (~left).sum(), y[~left].mean()))
splits = pd.DataFrame(rows, columns=["признак", "порог", "выигрыш", "n слева", "отмен слева", "n справа", "отмен справа"])
splits = splits.sort_values("выигрыш", ascending=False).reset_index(drop=True)
print(splits.round(4).to_string())

stump = DecisionTreeClassifier(max_depth=1).fit(X, y)
print("scikit-learn выбрал:", X.columns[stump.tree_.feature[0]], round(stump.tree_.threshold[0], 2))

# %%
fig, axes = style.figure(1, 2, size=(10.5, 4.3), width_ratios=[1.15, 1])
ax = axes[0]
g, c, cuts, gains = best_split(X["lead"].to_numpy(), y)
ax.plot(cuts, 1000 * gains, color=style.C1)
ax.plot([c], [1000 * g], "o", color=style.C2, ms=8)
style.label(ax, c + 6, 1000 * g, f"лучший порог: {style.fmt(c, 1)} дня")
ax.set_xlim(0, 180)
ax.set_ylim(0, 1000 * g * 1.18)
ax.set_xlabel("порог: глубина брони, дней")
ax.set_ylabel("выигрыш, × 0,001")
style.title(ax, "Один признак, все пороги", "на сколько падает нечистота после разреза")
ax = axes[1]
top = splits.iloc[::-1]
names = [RU.get(s, s) for s in top["признак"]]
ax.barh(names, 1000 * top["выигрыш"], color=[style.C1 if v > 0.002 else style.GREY for v in top["выигрыш"]], height=0.65)
for i, v in enumerate(top["выигрыш"]):
    style.label(ax, 1000 * v + 0.2, i, style.fmt(1000 * v, 1))
ax.set_xlim(0, 1000 * splits["выигрыш"].max() * 1.15)
ax.set_xlabel("выигрыш лучшего порога, × 0,001")
ax.grid(axis="y", visible=False)
style.title(ax, "Все признаки, лучший порог", "4 000 броней")
style.save(fig, IMG / "k1_split.png")

# %% [markdown]
# ## 3. Из разреза — дерево
#
# Дальше рецепт повторяется: каждую половину режем заново, как будто других броней нет.
# Останавливаемся на заданной глубине или когда в листе осталось слишком мало броней.


# %%
def grow(x: np.ndarray, t: np.ndarray, depth: int, min_leaf: int):
    """Дерево — вложенный словарь: либо лист с долей отмен, либо вопрос и две ветки."""
    if depth == 0 or t.min() == t.max():
        return {"p": t.mean(), "n": len(t)}
    found = [best_split(x[:, j], t, min_leaf)[:2] for j in range(x.shape[1])]
    j = int(np.argmax([g for g, _ in found]))
    gain, cut = found[j]
    if cut is None or gain <= 1e-12:
        return {"p": t.mean(), "n": len(t)}
    left = x[:, j] <= cut
    return {"j": j, "cut": cut,
            "yes": grow(x[left], t[left], depth - 1, min_leaf),
            "no": grow(x[~left], t[~left], depth - 1, min_leaf)}


def predict_one(node: dict, row: np.ndarray) -> float:
    while "p" not in node:
        node = node["yes"] if row[node["j"]] <= node["cut"] else node["no"]
    return node["p"]


def show(node: dict, names, level: int = 0, answer: str = "") -> None:
    pad = "      " * level + answer
    if "p" in node:
        print(f"{pad}→ броней {node['n']}, отмен {node['p']:.3f}")
        return
    print(f"{pad}{names[node['j']]} ≤ {node['cut']:.2f}?")
    show(node["yes"], names, level + 1, "да: ")
    show(node["no"], names, level + 1, "нет: ")


mine = grow(X.to_numpy(), y, depth=3, min_leaf=100)
show(mine, list(X.columns))
sk = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=0).fit(X, y)
p_mine = np.array([predict_one(mine, r) for r in Xn.to_numpy()[:5000]])
p_sk = sk.predict_proba(Xn[:5000])[:, 1]
print(f"наибольшее расхождение со scikit-learn на 5 000 новых броней: {np.abs(p_mine - p_sk).max():.6f}")

# %% [markdown]
# ## 4. Прямоугольники на плоскости
#
# Каждый вопрос вида «признак ≤ порог» — это прямая, параллельная оси. Поэтому дерево всегда
# делит пространство на прямоугольники и в каждом отвечает одним числом. Посмотрим на брони
# с бесплатной отменой и только два признака: глубину и цену.

# %%
sub = train[train["free_cancel"] == 1]
P2 = sub[["lead", "price"]].to_numpy(float)
P2[:, 1] /= 1000
t2 = sub["cancel"].to_numpy()


def boxes(tree, bounds):
    """Прямоугольники листьев: (x0, x1, y0, y1, доля отмен)."""
    t = tree.tree_
    out = []

    def rec(i, b):
        if t.children_left[i] == -1:
            out.append((*b, t.value[i][0][1]))
            return
        c = t.threshold[i]
        x0, x1, y0, y1 = b
        if t.feature[i] == 0:
            rec(t.children_left[i], (x0, min(x1, c), y0, y1)); rec(t.children_right[i], (max(x0, c), x1, y0, y1))
        else:
            rec(t.children_left[i], (x0, x1, y0, min(y1, c))); rec(t.children_right[i], (x0, x1, max(y0, c), y1))

    rec(0, bounds)
    return out


fig, axes = style.figure(1, 3, size=(11, 4.2), sharey=True)
for ax, depth in zip(axes, [2, 4, None]):
    tr = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(P2, t2)
    bx = boxes(tr, (0, 120, 1, 20))
    for x0, x1, y0, y1, v in bx:
        if x1 > x0 and y1 > y0:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=style.SEQ(v), edgecolor="white", lw=0.3 if depth is None else 1.2))
    ax.set_xlim(0, 120); ax.set_ylim(1, 20)
    ax.grid(False)
    ax.set_xlabel("глубина брони, дней")
    name = f"Глубина дерева {depth}" if depth else "Без ограничений"
    style.title(ax, name, f"листьев: {tr.get_n_leaves()}")
    print(name, "листьев", tr.get_n_leaves())
axes[0].set_ylabel("цена за ночь, тыс. ₽")
axes[0].yaxis.set_major_locator(MultipleLocator(5))
cb = fig.colorbar(ScalarMappable(cmap=style.SEQ), ax=axes, shrink=0.8, pad=0.01)
cb.set_label("доля отмен в листе", color=style.INK2)
cb.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
cb.outline.set_visible(False)
style.save(fig, IMG / "k1_plane.png")

# %% [markdown]
# ## 5. Глубина: сколько вопросов задавать
#
# Меряем двумя числами. **Ошибка вероятности** — средний квадрат разницы между обещанной
# вероятностью и тем, что случилось (0 или 1); её можно посчитать и в жизни. **Промах мимо
# истины** — типичное расстояние до истинной вероятности, в процентных пунктах; его видно
# только в симуляции.


# %%
def brier(p, t):
    return float(np.mean((p - t) ** 2))


def miss(p, truth):
    """Корень из среднего квадрата расстояния до истинной вероятности."""
    return float(np.sqrt(np.mean((p - truth) ** 2)))


CONST = brier(np.full(len(yn), y.mean()), yn)
CEIL = brier(pn, yn)
print(f"одна доля для всех: {CONST:.4f} (промах {100 * miss(np.full(len(pn), y.mean()), pn):.1f} п.п.); потолок: {CEIL:.4f}")

depths = list(range(1, 17))
curve = []
for d in depths:
    tr = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X, y)
    pt, p = tr.predict_proba(X)[:, 1], tr.predict_proba(Xn)[:, 1]
    curve.append((d, tr.get_n_leaves(), brier(pt, y), brier(p, yn), 100 * miss(p, pn)))
curve = pd.DataFrame(curve, columns=["глубина", "листьев", "на обучении", "на новых", "промах, п.п."])
print(curve.round(4).to_string(index=False))
full = DecisionTreeClassifier(random_state=0).fit(X, y)
p_full = full.predict_proba(Xn)[:, 1]
print(f"без ограничений: глубина {full.get_depth()}, листьев {full.get_n_leaves()}, на обучении {brier(full.predict_proba(X)[:, 1], y):.4f}, "
      f"на новых {brier(p_full, yn):.4f}, промах {100 * miss(p_full, pn):.1f} п.п.")

# %%
fig, ax = style.figure(size=(8.6, 4.6))
ax.plot(curve["глубина"], curve["на обучении"], "o-", color=style.GREY, ms=4)
ax.plot(curve["глубина"], curve["на новых"], "o-", color=style.C1, ms=5)
b = curve.loc[curve["на новых"].idxmin()]
ax.plot([b["глубина"]], [b["на новых"]], "o", color=style.C2, ms=9, zorder=5)
ax.axhline(CEIL, color=style.TRUTH, ls="--", lw=1.3)
ax.axhline(CONST, color=style.GREY, ls=":", lw=1.3)
style.label(ax, 16.1, CEIL + 0.007, "потолок", ha="right")
style.label(ax, 16.1, CONST + 0.007, "одна доля для всех", ha="right")
style.label(ax, 11.2, curve["на новых"].iloc[10] + 0.010, "новые брони", ha="right")
style.label(ax, 8.6, 0.078, "брони, на которых учились", ha="right")
style.label(ax, b["глубина"], b["на новых"] + 0.013, f"лучшая глубина: {int(b['глубина'])}", ha="center")
ax.set_xlabel("глубина дерева")
ax.set_ylabel("ошибка вероятности")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.set_xlim(0.5, 16.3)
style.title(ax, "Ошибка дерева и его глубина", "средний квадрат ошибки вероятности; учили на 4 000 броней, проверяли на 20 000")
style.save(fig, IMG / "k1_depth.png")

# %% [markdown]
# ## 6. Обрезка: сначала вырастить, потом подстричь
#
# Глубина режет все ветки на одном уровне. Обрезка умнее: растим большое дерево, а потом
# убираем те ветки, что дают мало. Цена одного листа — параметр α: сливаем ветку, если выигрыш
# от неё меньше α за лист. Подходящую α выбираем кросс-валидацией, новые брони не трогаем.
# (В scikit-learn нечистота Джини вдвое больше нашей, поэтому и α там в удвоенных единицах.)

# %%
alphas = np.geomspace(1e-4, 1.2e-2, 24)
cv = KFold(5, shuffle=True, random_state=0)
prune = []
for a in alphas:
    m = DecisionTreeClassifier(ccp_alpha=a, random_state=0)
    err = (cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1] - y) ** 2
    m.fit(X, y)
    prune.append((a, m.get_n_leaves(), err.mean(), err.std() / np.sqrt(len(y)), brier(m.predict_proba(Xn)[:, 1], yn), 100 * miss(m.predict_proba(Xn)[:, 1], pn)))
prune = pd.DataFrame(prune, columns=["α", "листьев", "кросс-валидация", "± SE", "на новых", "промах, п.п."])
print(prune.round(5).to_string(index=False))
best = prune.loc[prune["кросс-валидация"].idxmin()]
simple = prune[prune["кросс-валидация"] <= best["кросс-валидация"] + best["± SE"]].iloc[-1]
print("лучшая α по кросс-валидации:\n", best.round(5).to_string())
print("самое простое дерево в пределах одной стандартной ошибки:\n", simple.round(5).to_string())
pruned = DecisionTreeClassifier(ccp_alpha=best["α"], random_state=0).fit(X, y)
small = DecisionTreeClassifier(ccp_alpha=simple["α"], random_state=0).fit(X, y)

# Маленькое дерево целиком: что обещает каждый лист и что вышло на новых бронях.
t = small.tree_


def paths(i: int, rule: str = ""):
    if t.children_left[i] == -1:
        yield i, rule.strip("; ")
        return
    name, cut = X.columns[t.feature[i]], t.threshold[i]
    yield from paths(t.children_left[i], f"{rule}; {name} ≤ {cut:.1f}")
    yield from paths(t.children_right[i], f"{rule}; {name} > {cut:.1f}")


leaf_new = small.apply(Xn)
for i, rule in sorted(paths(0), key=lambda z: -t.value[z[0]][0][1]):
    on = leaf_new == i
    print(f"обещано {t.value[i][0][1]:.3f}, на новых {yn[on].mean():.3f}; броней {on.mean():.3f}, всех отмен {yn[on].sum() / yn.sum():.3f}; "
          f"обучение {t.n_node_samples[i]}: {rule}")

# %%
fig, ax = style.figure(size=(8.6, 4.4))
ax.plot(prune["листьев"], prune["кросс-валидация"], "o-", color=style.C1, ms=5)
ax.plot(prune["листьев"], prune["на новых"], "o-", color=style.C2, ms=4)
ax.fill_between(prune["листьев"], prune["кросс-валидация"] - prune["± SE"], prune["кросс-валидация"] + prune["± SE"], color=style.C1, alpha=0.13, lw=0)
ax.axhline(CEIL, color=style.TRUTH, ls="--", lw=1.3)
ax.set_xscale("log")
ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500])
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
ax.minorticks_off()
ax.set_xlabel("листьев после обрезки (логарифмическая шкала)")
ax.set_ylabel("ошибка вероятности")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
style.label(ax, 480, CEIL + 0.005, "потолок", ha="right")
ax.legend(["кросс-валидация на 4 000 броней", "20 000 новых броней"], loc="upper center")
style.title(ax, "Обрезка: число листьев и ошибка", "полоса — ± одна стандартная ошибка кросс-валидации")
style.save(fig, IMG / "k1_prune.png")

# %% [markdown]
# ## 7. Дерево против логистической регрессии
#
# Логистическая регрессия складывает эффекты признаков и проводит плавную кривую. Дерево не
# складывает ничего: оно задаёт вопросы. Посмотрим на одну и ту же бронь с бесплатной отменой
# и будем менять только глубину.

# %%
logreg = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
compare = {
    "одна доля для всех": np.full(len(yn), y.mean()),
    "логистическая регрессия": logreg.predict_proba(Xn)[:, 1],
    "дерево без ограничений": p_full,
    f"дерево после обрезки ({pruned.get_n_leaves()} листьев)": pruned.predict_proba(Xn)[:, 1],
    f"маленькое дерево ({small.get_n_leaves()} листьев)": small.predict_proba(Xn)[:, 1],
    "потолок": pn,
}
for k, p in compare.items():
    print(f"{k:<38} ошибка {brier(p, yn):.4f}  промах {100 * miss(p, pn):5.1f} п.п.  пройдено пути {(CONST - brier(p, yn)) / (CONST - CEIL):.2f}")

grid = pd.DataFrame({c: np.repeat(np.median(X[c]), 121) for c in X.columns})
grid["lead"], grid["free_cancel"], grid["past_orders"], grid["past_cancels"], grid["метапоиск"] = np.arange(121), 1, 0, 0, 0
from lib.bookings import cancel_logit
from lib.world import logistic

truth = logistic(cancel_logit(grid.assign(channel="прямой")))
curve_tree, curve_log = pruned.predict_proba(grid)[:, 1], logreg.predict_proba(grid)[:, 1]
for d in (10, 25, 35, 90):
    print(f"глубина {d}: истина {truth[d]:.3f}, регрессия {curve_log[d]:.3f}, дерево {curve_tree[d]:.3f}")

# Дерево не умеет продолжать рост: заказы растут каждый месяц, учимся на 24 месяцах, прогноз на 12.
r = np.random.default_rng(4)
month = np.arange(1, 37)
orders = 20 + 1.5 * month + r.normal(0, 2, 36)
reg_tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=2).fit(month[:24, None], orders[:24])
line = np.polyfit(month[:24], orders[:24], 1)
print(f"36-й месяц: факт {orders[35]:.1f}, дерево {reg_tree.predict([[36]])[0]:.1f}, прямая {np.polyval(line, 36):.1f}")

# %%
fig, axes = style.figure(1, 2, size=(10.8, 4.3))
ax = axes[0]
ax.plot(grid["lead"], truth, color=style.TRUTH, ls="--", lw=1.6)
ax.plot(grid["lead"], curve_log, color=style.C2)
ax.step(grid["lead"], curve_tree, color=style.C1, where="mid")
ax.set_ylim(0, 0.6)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("глубина брони, дней")
ax.set_ylabel("вероятность отмены")
ax.legend(["истина", "логистическая регрессия", "дерево"], loc="lower right")
style.title(ax, "Вероятность отмены и глубина брони", "бронь с бесплатной отменой, меняем только глубину")
ax = axes[1]
ax.plot(month, orders, "o", color=style.GREY, ms=5)
ax.step(month, reg_tree.predict(month[:, None]), color=style.C1, where="mid")
ax.plot(month, np.polyval(line, month), color=style.C2)
ax.axvline(24.5, color=style.INK2, lw=1, ls=":")
style.label(ax, 24, 21, "учились", ha="right", color=style.INK2)
style.label(ax, 25, 21, "прогноз", color=style.INK2)
ax.set_xlabel("месяц")
ax.set_ylabel("заказов, тыс.")
ax.legend(["факт", "дерево", "прямая"], loc="upper left")
style.title(ax, "Растущий ряд и прогноз на год вперёд", "обучение на первых 24 месяцах")
style.save(fig, IMG / "k1_shape.png")

# Монотонное преобразование признака дерево не замечает, а регрессия — замечает.
X_log, Xn_log = X.copy(), Xn.copy()
for c in ("lead", "price"):
    X_log[c], Xn_log[c] = np.log1p(X[c]), np.log1p(Xn[c])
same = DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=0)
pa = same.fit(X, y).predict_proba(X)[:, 1]
pb = same.fit(X_log, y).predict_proba(X_log)[:, 1]
la = logreg.predict_proba(X)[:, 1]
lb = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_log, y).predict_proba(X_log)[:, 1]
print(f"логарифм цены и глубины: у дерева изменилось прогнозов {np.mean(np.abs(pa - pb) > 1e-9):.3f}, у регрессии {np.mean(np.abs(la - lb) > 1e-9):.3f}")

# %% [markdown]
# ## 8. Дерево на других бронях
#
# Возьмём 200 разных выгрузок по 4 000 броней — как если бы мы пришли в другие месяцы, а мир
# не менялся. В каждой вырастим дерево с теми же настройками. Насколько похожи деревья?

# %%
one = pd.DataFrame([{"lead": 33, "nights": 3, "price": 9000, "guests": 2, "past_orders": 3, "past_cancels": 1,
                     "free_cancel": 1, "hour": 20, "weekday": 5, "channel": "реклама", "platform": "iOS"}])
p_one = logistic(cancel_logit(one))[0]
x_one = matrix(one)
first, second, preds, preds_log, leads = [], [], [], [], []
sample = matrix(make_bookings(2000, seed=77))
all_preds = []
for s in range(200):
    d = make_bookings(4000, seed=5000 + s)
    Xs, ys = matrix(d), d["cancel"].to_numpy()
    m = DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, random_state=0).fit(Xs, ys)
    t = m.tree_
    first.append(X.columns[t.feature[0]])
    second.append((X.columns[t.feature[t.children_left[0]]], X.columns[t.feature[t.children_right[0]]]))
    preds.append(m.predict_proba(x_one)[0, 1])
    preds_log.append(make_pipeline(StandardScaler(), LogisticRegression()).fit(Xs, ys).predict_proba(x_one)[0, 1])
    all_preds.append(m.predict_proba(sample)[:, 1])
print("первый вопрос:", pd.Series(first).value_counts(normalize=True).round(3).to_dict())
print("второй уровень:", pd.Series(second).value_counts(normalize=True).head(5).round(3).to_dict())
preds, preds_log = np.array(preds), np.array(preds_log)
print(f"одна бронь: истина {p_one:.3f}; дерево: среднее {preds.mean():.3f}, от {np.quantile(preds, .05):.3f} до {np.quantile(preds, .95):.3f} (90%), sd {preds.std():.3f}")
print(f"            регрессия: среднее {preds_log.mean():.3f}, от {np.quantile(preds_log, .05):.3f} до {np.quantile(preds_log, .95):.3f}, sd {preds_log.std():.3f}")
print(f"разброс прогноза в среднем по 2 000 броней: sd {np.array(all_preds).std(0).mean():.3f}")

# %%
fig, ax = style.figure(size=(8.6, 4.3))
bins = np.arange(0, 0.91, 0.025)
ax.hist(preds, bins=bins, color=style.C1, alpha=0.85, rwidth=0.92)
ax.hist(preds_log, bins=bins, color=style.C2, alpha=0.75, rwidth=0.92)
ax.axvline(p_one, color=style.TRUTH, ls="--", lw=1.5)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("вероятность отмены, которую обещает модель")
ax.set_ylabel("моделей из 200")
ax.set_xlim(0, 0.9)
ax.legend([f"истина: {style.pct(p_one)}", "деревья", "логистические регрессии"], loc="upper right")
style.title(ax, "Прогноз для одной и той же брони", "200 выгрузок по 4 000 броней, настройки одинаковые")
style.save(fig, IMG / "k1_unstable.png")

# %% [markdown]
# ## Задания
#
# 1. Поменяйте меру нечистоты в `best_split` на энтропию: −p·ln p − (1 − p)·ln(1 − p). Меняется ли
#    первый разрез? А порядок признаков?
# 2. Сократите обучение до 500 броней (`make_bookings(500, seed=1)`) и повторите раздел 5. Какая
#    глубина теперь лучшая? Обгоняет ли дерево логистическую регрессию?
# 3. Добавьте признак `X["id"] = np.arange(len(X))` (и такой же в `Xn`) и вырастите дерево без ограничений.
#    Сколько раз оно режет по номеру брони? О чём это говорит?
# 4. Уберите из механизма отмены перелом: в `cancel_logit` замените `far` на `d["lead"] / 100`. Кто теперь
#    выигрывает — дерево или логистическая регрессия?
