"""Практика К6. Почему модель так решила: ICE, значения Шепли, близнецы и неверные причины.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k6.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К6. Почему модель так решила
#
# Бустинг из К2 неплохо предсказывает отмены, но состоит из 191 дерева — прочитать его глазами нельзя.
# А вопросы задают: «на что он смотрит?», «почему этот клиент в списке?», «если убрать бесплатную
# отмену, отмен станет меньше?». Это три разных вопроса.
#
# В этой практике мы:
# 1. нарисуем, как прогноз меняется от одного признака, — в среднем и для каждой брони (PDP и ICE);
# 2. разложим прогноз одной брони на вклады признаков — посчитаем значения Шепли перебором;
# 3. добавим признаку близнеца и посмотрим, как важность «исчезает»;
# 4. поймаем модель, которая отвечает верно по неверной причине;
# 5. проверим, устойчивы ли объяснения;
# 6. увидим, почему объяснение модели — не причина в жизни.
#
# Данные синтетические, механизм — в `course/lib/bookings.py`: истинную причину каждой отмены мы знаем
# и можем проверять сами объяснения. В жизни такой проверки не бывает.

# %%
import sys
from itertools import permutations
from math import factorial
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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import style
from lib.bookings import cancel_logit, make_bookings, matrix
from lib.world import logistic

style.setup()

# %% [markdown]
# ## 1. Модель и новые брони
#
# Те же данные и тот же бустинг, что в К2 и К3.

# %%
train, new = make_bookings(4000, seed=1), make_bookings(20_000, seed=999)
X, y = matrix(train), train["cancel"].to_numpy()
Xn, yn, pn = matrix(new), new["cancel"].to_numpy(), new["p_true"].to_numpy()
COLS = list(X.columns)


def boosting(seed=0):
    return GradientBoostingClassifier(n_estimators=191, learning_rate=0.05, max_depth=2, min_samples_leaf=20, subsample=0.5, random_state=seed)


model = boosting().fit(X.to_numpy(), y)
predict = lambda m, A: m.predict_proba(np.asarray(A, float))[:, 1]
print(f"отмен на новых бронях {yn.mean():.3f}; ROC AUC бустинга {roc_auc_score(yn, predict(model, Xn)):.3f}, потолок {roc_auc_score(yn, pn):.3f}")

# %% [markdown]
# ## 2. Как прогноз зависит от одного признака: PDP и ICE
#
# Берём бронь, меняем в ней только глубину — 1 день, 2 дня, … 120 дней — и каждый раз спрашиваем модель.
# Получается линия этой брони (ICE). Среднее линий по всем броням — частная зависимость (PDP).
# Рядом — то же самое для истинной вероятности: в симуляции мы её знаем.

# %%
grid = np.array([1, 3, 5, 8, 12, 16, 20, 24, 27, 30, 33, 36, 40, 45, 52, 60, 75, 90, 120])
some = new.sample(400, random_state=3).reset_index(drop=True)


def ice(d, col, values, f):
    """Строка — бронь, столбец — значение признака."""
    out = np.empty((len(d), len(values)))
    for j, v in enumerate(values):
        e = d.copy()
        e[col] = v
        out[:, j] = f(e)
    return out


by_model = ice(some, "lead", grid, lambda e: predict(model, matrix(e)))
by_truth = ice(some, "lead", grid, lambda e: logistic(cancel_logit(e)))
free = some["free_cancel"].to_numpy() == 1
i12, i60 = list(grid).index(12), list(grid).index(60)
for name, m in [("все брони", np.ones(len(some), bool)), ("с бесплатной отменой", free), ("без бесплатной отмены", ~free)]:
    print(f"{name:<24} прогноз при глубине 12 и 60 дней: модель {by_model[m][:, i12].mean():.3f} → {by_model[m][:, i60].mean():.3f}; истина {by_truth[m][:, i12].mean():.3f} → {by_truth[m][:, i60].mean():.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10.8, 4.6), sharey=True)
ax = axes[0]
ax.plot(grid, by_model.mean(0), color=style.C3, label="модель, все брони")
ax.plot(grid, by_truth.mean(0), color=style.TRUTH, ls="--", lw=1.4, label="истина")
ax.set_ylabel("вероятность отмены")
style.title(ax, "Среднее по всем броням (PDP)", "400 новых броней, меняем только глубину")
ax = axes[1]
r = np.random.default_rng(5)
for m, col in [(free, style.C2), (~free, style.C1)]:
    for i in r.choice(np.where(m)[0], 30, replace=False):
        ax.plot(grid, by_model[i], color=col, lw=0.7, alpha=0.28)
    ax.plot(grid, by_model[m].mean(0), color=col, lw=2.6, label="с бесплатной отменой" if col == style.C2 else "без бесплатной отмены")
    ax.plot(grid, by_truth[m].mean(0), color=style.TRUTH, ls="--", lw=1.4)
style.title(ax, "Каждая бронь отдельно (ICE)", "тонкие линии — брони, толстые — среднее в группе")
for ax in axes:
    ax.set_xlabel("глубина брони, дней")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
fig.legend(loc="outside lower center", ncol=4)
style.save(fig, IMG / "k6_ice.png")

# %% [markdown]
# ## 3. Почему этот клиент в списке: значения Шепли
#
# Прогноз брони отличается от среднего прогноза. Кто «виноват»? Включаем признаки по одному: сначала все
# неизвестны (подставляем значения из случайных броней — фона), потом открываем первый, второй… Прирост
# при открытии — вклад признака. Но он зависит от порядка. Значение Шепли — среднее по всем порядкам.
#
# Признаки, которые люди понимают вместе, объединяем в одного «игрока»: семь игроков — 128 наборов,
# это можно перебрать честно.

# %%
PLAYERS = {
    "глубина брони": ["lead"],
    "бесплатная отмена": ["free_cancel"],
    "канал": ["метапоиск", "реклама"],
    "история клиента": ["past_orders", "past_cancels"],
    "цена за ночь": ["price"],
    "число ночей": ["nights"],
    "прочее": ["guests", "hour", "weekday", "iOS", "Веб"],
}
NAMES = list(PLAYERS)
M = len(NAMES)
IDX = [[COLS.index(c) for c in cols] for cols in PLAYERS.values()]
background = X.sample(200, random_state=0).to_numpy()


def coalition_values(f, x, bg=background):
    """v[S] — средний прогноз, если признаки из S взяты у брони x, а остальные — из фона."""
    block = np.repeat(bg[None], 2**M, axis=0)
    for s in range(2**M):
        for i in range(M):
            if s >> i & 1:
                block[s][:, IDX[i]] = x[IDX[i]]
    return f(block.reshape(-1, len(COLS))).reshape(2**M, len(bg)).mean(1)


WEIGHT = [factorial(k) * factorial(M - k - 1) / factorial(M) for k in range(M)]


def shapley(v):
    phi = np.zeros(M)
    for i in range(M):
        for s in range(2**M):
            if not s >> i & 1:
                phi[i] += WEIGHT[bin(s).count("1")] * (v[s | 1 << i] - v[s])
    return phi


f_model = lambda A: predict(model, A)
is_a = (new["lead"].between(55, 90)) & (new["free_cancel"] == 1) & (new["channel"] == "метапоиск") & (new["past_orders"] == 0)
is_b = (new["lead"] < 15) & (new["past_orders"] >= 3) & (new["past_cancels"] >= 2) & (new["price"] > 12_000)
cases = {"Бронь А": int(np.where(is_a)[0][0]), "Бронь Б": int(np.where(is_b)[0][0])}
phis, values = {}, {}
for name, i in cases.items():
    v = coalition_values(f_model, Xn.to_numpy()[i])
    phis[name], values[name] = shapley(v), v
    b = new.iloc[i]
    print(f"\n{name}: глубина {b.lead}, ночей {b.nights}, цена {b.price:.0f}, прошлых заказов {b.past_orders}, отмен {b.past_cancels}, бесплатная отмена {b.free_cancel}, {b.channel}")
    print(f"  средний прогноз {v[0]:.3f}, прогноз брони {v[-1]:.3f} (истина {b.p_true:.3f}); сумма вкладов {phis[name].sum():+.3f}")
    for n, p in sorted(zip(NAMES, phis[name]), key=lambda t: -abs(t[1])):
        print(f"  {n:<20}{p:+.3f}")

v = values["Бронь А"]
L, F = 1 << 0, 1 << 1
print(f"\nБронь А, порядок важен: сначала глубина {v[L] - v[0]:+.3f}, потом бесплатная отмена {v[L | F] - v[L]:+.3f}; наоборот: бесплатная отмена {v[F] - v[0]:+.3f}, потом глубина {v[L | F] - v[F]:+.3f}")
orders = np.zeros(M)
for order in permutations(range(M)):
    s = 0
    for i in order:
        orders[i] += v[s | 1 << i] - v[s]
        s |= 1 << i
print(f"среднее по всем {factorial(M)} порядкам совпало с формулой: наибольшая разница {np.abs(orders / factorial(M) - phis['Бронь А']).max():.1e}")

# %%
fig, axes = style.figure(1, 2, size=(11.2, 4.7))
for ax, (name, i) in zip(axes, cases.items()):
    b, phi, v = new.iloc[i], phis[name], values[name]
    text = {"глубина брони": f"глубина: {b.lead} дн.", "бесплатная отмена": f"бесплатная отмена: {'да' if b.free_cancel else 'нет'}", "канал": f"канал: {b.channel}",
            "история клиента": f"отменил {b.past_cancels} из {b.past_orders} заказов" if b.past_orders else "новый клиент", "цена за ночь": f"цена: {style.fmt(b.price, 0)} ₽", "число ночей": f"ночей: {b.nights}", "прочее": "прочее"}
    left = v[0]
    order = np.argsort(-np.abs(phi))
    for row, j in enumerate(order):
        ax.barh(row, phi[j], left=left, height=0.58, color=style.C2 if phi[j] > 0 else style.C1)
        end = left + phi[j]
        ax.plot([end, end], [row - 0.29, row + 1.29 if row < M - 1 else row + 0.7], color=style.GREY, lw=0.9)
        style.label(ax, max(left, end) + 0.012, row, ("+" if phi[j] > 0 else "") + style.fmt(100 * phi[j], 1))
        left = end
    ax.axvline(v[0], color=style.TRUTH, ls="--", lw=1.2)
    ax.set_yticks(range(M), [text[NAMES[j]] for j in order])
    ax.set_ylim(M - 0.3, -0.7)
    ax.set_xlim(0, 0.9)
    ax.xaxis.set_major_formatter(lambda t, _: f"{t:.0%}")
    ax.set_xlabel("вероятность отмены по модели")
    ax.grid(axis="y", visible=False)
    style.title(ax, f"{name}: прогноз {style.pct(v[-1])}", f"пунктир — средний прогноз {style.pct(v[0])}; вклады в п.п.")
style.save(fig, IMG / "k6_shapley.png")

# %% [markdown]
# ## 4. Насколько верны сами объяснения
#
# Мы знаем истинный механизм, поэтому можем разложить и его. Сравним разложения трёх «моделей» — бустинга,
# логистической регрессии и истины — на 300 новых бронях.

# %%
logreg = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.to_numpy(), y)


def f_truth(A):
    e = pd.DataFrame(A, columns=COLS)
    e["channel"] = np.where(e["метапоиск"] == 1, "метапоиск", "другой")
    return logistic(cancel_logit(e))


pick = np.random.default_rng(1).choice(len(new), 300, replace=False)
rows = Xn.to_numpy()[pick]
bg100 = background[:100]
many = {name: np.array([shapley(coalition_values(f, x, bg100)) for x in rows]) for name, f in
        [("бустинг", f_model), ("регрессия", lambda A: predict(logreg, A)), ("истина", f_truth)]}
size = pd.DataFrame({name: np.abs(p).mean(0) for name, p in many.items()}, index=NAMES)
print("средний размер вклада, доли вероятности:\n" + size.round(3).to_string())
top = {name: np.abs(p).argmax(1) for name, p in many.items()}
for name in ("бустинг", "регрессия"):
    err = np.abs(many[name] - many["истина"]).mean()
    print(f"{name}: средняя ошибка вклада {err:.3f}; главная причина та же, что в истине, у {np.mean(top[name] == top['истина']):.2f} броней")

# %% [markdown]
# ## 5. Близнецы: как важность исчезает
#
# Добавим почти копию глубины — «дней до срока бесплатной отмены»: на 1–3 дня меньше. Прогноз не изменится,
# ведь новой информации нет. Посмотрим на важность через перемешивание: насколько падает ROC AUC на
# новых бронях, если перемешать столбец.


# %%
def shuffle_drop(m, A, t, cols, repeats=5):
    """Падение ROC AUC, если перемешать столбцы cols вместе (одной и той же перестановкой)."""
    base, r = roc_auc_score(t, predict(m, A)), np.random.default_rng(0)
    out = []
    for _ in range(repeats):
        B = A.copy()
        B[:, cols] = B[r.permutation(len(B))][:, cols]
        out.append(base - roc_auc_score(t, predict(m, B)))
    return float(np.mean(out))


twin = lambda d, seed: d["lead"].to_numpy() - np.random.default_rng(seed).integers(1, 4, len(d))
X2, Xn2 = np.column_stack([X, twin(train, 10)]), np.column_stack([Xn, twin(new, 11)])
print(f"корреляция глубины и близнеца {np.corrcoef(X2[:, 0], X2[:, -1])[0, 1]:.4f}")
A1, T = Xn.to_numpy(), X2.shape[1] - 1
# max_features=4: в каждом узле дерево выбирает из четырёх случайных признаков, поэтому пользуется обоими близнецами
wide = lambda: GradientBoostingClassifier(n_estimators=191, learning_rate=0.05, max_depth=2, min_samples_leaf=20, subsample=0.5, max_features=4, random_state=0)
single, twins = wide().fit(X.to_numpy(), y), wide().fit(X2, y)
print(f"ROC AUC без близнеца {roc_auc_score(yn, predict(single, A1)):.3f}, с близнецом {roc_auc_score(yn, predict(twins, Xn2)):.3f}")
drops = {
    "одна глубина": shuffle_drop(single, A1, yn, [0]),
    "глубина": shuffle_drop(twins, Xn2, yn, [0]),
    "близнец": shuffle_drop(twins, Xn2, yn, [T]),
    "глубина и близнец вместе": shuffle_drop(twins, Xn2, yn, [0, T]),
}
others = {"бесплатная отмена": [COLS.index("free_cancel")], "история клиента": IDX[3], "канал": IDX[2], "цена за ночь": IDX[4]}
drops_1 = {k: shuffle_drop(single, A1, yn, c) for k, c in others.items()}
drops_2 = {k: shuffle_drop(twins, Xn2, yn, c) for k, c in others.items()}
print("падение ROC AUC:", {k: round(d, 4) for k, d in drops.items()})
print("остальные, без близнеца:", {k: round(d, 4) for k, d in drops_1.items()})
print("остальные, с близнецом: ", {k: round(d, 4) for k, d in drops_2.items()})
mixed = Xn.copy()
mixed["past_cancels"] = np.random.default_rng(2).permutation(mixed["past_cancels"].to_numpy())
print(f"перемешали прошлые отмены: броней, где отмен больше, чем заказов, — {np.mean(mixed['past_cancels'] > mixed['past_orders']):.3f}; до перемешивания {np.mean(Xn['past_cancels'] > Xn['past_orders']):.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10.8, 4.2), sharex=True)
left = sorted([("глубина брони", drops["одна глубина"], style.C2)] + [(k, d, style.GREY) for k, d in drops_1.items()], key=lambda t: t[1])
right = sorted([("глубина брони", drops["глубина"], style.C2), ("близнец глубины", drops["близнец"], style.C2)] + [(k, d, style.GREY) for k, d in drops_2.items()], key=lambda t: t[1])
right.append(("глубина и близнец\nвместе", drops["глубина и близнец вместе"], style.C1))
for ax, items, name, sub in [(axes[0], left, "Без близнеца", "насколько падает ROC AUC, если перемешать признак"), (axes[1], right, "С близнецом", "качество прогноза прежнее")]:
    ax.barh(range(len(items)), [d for _, d, _ in items], height=0.6, color=[c for *_, c in items])
    ax.set_yticks(range(len(items)), [k for k, *_ in items])
    for i, (_, d, _) in enumerate(items):
        style.label(ax, d + 0.002, i, style.fmt(d, 3))
    ax.set_xlabel("падение ROC AUC на новых бронях")
    ax.xaxis.set_major_formatter(lambda t, _: style.fmt(t, 2))
    ax.grid(axis="y", visible=False)
    style.title(ax, name, sub)
axes[0].set_xlim(0, max(d for _, d, _ in left + right) * 1.18)
style.save(fig, IMG / "k6_twins.png")

# %% [markdown]
# ## 6. Верный ответ по неверной причине
#
# Коллега собрал данные из двух систем. Живые брони пришли с точным часом, а большая часть отменённых — из
# журнала отмен, где хранится только дата: час там превратился в 0. Модель это заметит. Проверка на
# отложенной части той же выгрузки ничего не покажет — там та же ошибка.


# %%
def broken_export(d, seed, share=0.7):
    e = d.copy()
    lost = (e["cancel"] == 1) & (np.random.default_rng(seed).random(len(e)) < share)
    e.loc[lost, "hour"] = 0
    return e


bad_train, bad_test = broken_export(train, 21), broken_export(make_bookings(4000, seed=5), 22)
bad = boosting().fit(matrix(bad_train).to_numpy(), y)
Xb, yb = matrix(bad_test).to_numpy(), bad_test["cancel"].to_numpy()
h = COLS.index("hour")
print(f"коллега: ROC AUC на отложенной части выгрузки {roc_auc_score(yb, predict(bad, Xb)):.3f}, на живых бронях {roc_auc_score(yn, predict(bad, Xn)):.3f}; честная модель на живых {roc_auc_score(yn, predict(model, Xn)):.3f}")
bad_drops = {n: shuffle_drop(bad, Xb, yb, c) for n, c in {"час брони": [h], "глубина брони": [0], "бесплатная отмена": others["бесплатная отмена"], "история клиента": IDX[3], "канал": IDX[2], "цена за ночь": IDX[4]}.items()}
print("падение ROC AUC на его же выгрузке:", {k: round(d, 3) for k, d in bad_drops.items()})
hours = np.arange(24)
pdp_bad = ice(some, "hour", hours, lambda e: predict(bad, matrix(e))).mean(0)
pdp_ok = ice(some, "hour", hours, lambda e: predict(model, matrix(e))).mean(0)
pdp_true = logistic(cancel_logit(some)).mean()
print(f"средний прогноз модели коллеги: в 0 часов {pdp_bad[0]:.3f}, в остальные {pdp_bad[1:].mean():.3f}; честная модель: {pdp_ok.min():.3f}–{pdp_ok.max():.3f}; истина {pdp_true:.3f}")
print(f"на живых бронях модель коллеги обещает в среднем {predict(bad, Xn).mean():.3f} отмен, на деле {yn.mean():.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10.8, 4.3))
ax = axes[0]
items = sorted(bad_drops.items(), key=lambda t: t[1])
ax.barh(range(len(items)), [d for _, d in items], height=0.6, color=[style.C2 if k == "час брони" else style.GREY for k, _ in items])
ax.set_yticks(range(len(items)), [k for k, _ in items])
for i, (_, d) in enumerate(items):
    style.label(ax, d + 0.004, i, style.fmt(d, 3))
ax.set_xlim(0, items[-1][1] * 1.18)
ax.xaxis.set_major_formatter(lambda t, _: style.fmt(t, 2))
ax.set_xlabel("падение ROC AUC, если перемешать признак")
ax.grid(axis="y", visible=False)
style.title(ax, "На что смотрит модель коллеги", "проверка на отложенной части той же выгрузки")
ax = axes[1]
ax.plot(hours, pdp_bad, "o-", color=style.C2, ms=5, label="модель коллеги")
ax.plot(hours, pdp_ok, "o-", color=style.C1, ms=4, label="модель на исправных данных")
ax.axhline(pdp_true, color=style.TRUTH, ls="--", lw=1.3, label="истина: час не влияет")
ax.set_ylim(0, 1)
ax.set_xlim(-0.6, 23.6)
ax.yaxis.set_major_formatter(lambda t, _: f"{t:.0%}")
ax.set_xlabel("час брони")
ax.set_ylabel("средний прогноз отмены")
ax.legend(loc="upper right")
style.title(ax, "Прогноз в зависимости от часа (PDP)", "400 новых броней, меняем только час")
style.save(fig, IMG / "k6_wrong.png")

# %% [markdown]
# ## 7. Устойчивы ли объяснения
#
# Обучим 20 моделей на 20 других выборках по 4 000 броней — как если бы данные собрали в другие месяцы.
# Качество у всех почти одинаковое. А объяснение одной и той же брони?

# %%
again = []
for s in range(20):
    d = make_bookings(4000, seed=100 + s)
    again.append(boosting(s).fit(matrix(d).to_numpy(), d["cancel"].to_numpy()))
aucs = [roc_auc_score(yn, predict(m, Xn)) for m in again]
print(f"ROC AUC двадцати моделей: от {min(aucs):.3f} до {max(aucs):.3f}")
spread = {name: np.array([shapley(coalition_values(lambda A: predict(m, A), Xn.to_numpy()[i], bg100)) for m in again]) for name, i in cases.items()}
truth_phi = {name: shapley(coalition_values(f_truth, Xn.to_numpy()[i], bg100)) for name, i in cases.items()}
for name in cases:
    print(f"{name}: вклады по 20 моделям, п.п.")
    for j, n in enumerate(NAMES):
        q = 100 * spread[name][:, j]
        print(f"  {n:<20} от {q.min():+6.1f} до {q.max():+6.1f}, среднее {q.mean():+6.1f}, истина {100 * truth_phi[name][j]:+6.1f}")
few = rows[:60]
tops = np.array([[np.abs(shapley(coalition_values(lambda A: predict(m, A), x, bg100[:50]))).argmax() for x in few] for m in again[:10]])
pair = np.mean([np.mean(tops[a] == tops[b]) for a in range(10) for b in range(a)])
print(f"60 броней, 10 моделей: две модели называют одну и ту же главную причину в {pair:.2f} случаев")

# %%
fig, axes = style.figure(1, 2, size=(11.2, 4.5), sharex=True)
r = np.random.default_rng(0)
for ax, name in zip(axes, cases):
    order = np.argsort(-np.abs(truth_phi[name]))
    for row, j in enumerate(order):
        ax.plot(100 * spread[name][:, j], row + r.uniform(-0.18, 0.18, len(again)), "o", color=style.C1, ms=5, alpha=0.55, label="20 моделей" if row == 0 else None)
        ax.plot([100 * truth_phi[name][j]] * 2, [row - 0.32, row + 0.32], color=style.TRUTH, lw=2.4, label="истинный механизм" if row == 0 else None)
    ax.axvline(0, color=style.GREY, lw=1)
    ax.set_yticks(range(M), [NAMES[j] for j in order])
    ax.set_ylim(M - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("вклад в прогноз, п.п.")
    ax.xaxis.set_major_formatter(lambda t, _: style.fmt(t, 0))
    style.title(ax, f"{name}: вклады признаков", "каждая точка — модель, обученная на других данных")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
style.save(fig, IMG / "k6_stability.png")

# %% [markdown]
# ## 8. Объяснение модели — не причина
#
# CRM шлёт напоминание о поездке тем, кто после брони смотрит другие отели: эти клиенты колеблются.
# Напоминание помогает — снижает отмены. Но о просмотрах модель не знает, и для неё
# напоминание — признак колеблющегося клиента.


# %%
def with_reminders(n, seed):
    d = make_bookings(n, seed)
    r = np.random.default_rng(seed + 7)
    doubt = r.random(n) < 0.3                                          # смотрит другие отели; в данных модели этого нет
    remind = (r.random(n) < np.where(doubt, 0.8, 0.1)).astype(int)     # CRM напоминает в основном таким
    risk = lambda z: logistic(cancel_logit(d) - 0.5 + 1.6 * doubt - 0.5 * z)
    return d, remind, (r.random(n) < risk(remind)).astype(int), risk


d, z, c, _ = with_reminders(20_000, 31)
m = boosting().fit(np.column_stack([matrix(d), z]), c)
d1, z1, c1, risk1 = with_reminders(20_000, 32)
Z = matrix(d1).to_numpy()
on, off = predict(m, np.column_stack([Z, np.ones(len(Z))])), predict(m, np.column_stack([Z, np.zeros(len(Z))]))
print(f"напоминание получили {z1.mean():.3f}; отмен среди них {c1[z1 == 1].mean():.3f}, среди остальных {c1[z1 == 0].mean():.3f}")
print(f"модель: с напоминанием {on.mean():.3f}, без {off.mean():.3f}, разница {on.mean() - off.mean():+.3f}")
print(f"на деле: если напомнить всем {risk1(1).mean():.3f}, если никому {risk1(0).mean():.3f}, эффект {risk1(1).mean() - risk1(0).mean():+.3f}")
print(f"отключить напоминания: сейчас {risk1(z1).mean():.4f}; модель обещает {off.mean():.4f}, на деле будет {risk1(0).mean():.4f}; ROC AUC модели {roc_auc_score(c1, predict(m, np.column_stack([Z, z1]))):.3f}")

# %% [markdown]
# ## Задания
#
# 1. Посчитайте вклады брони А на шкале логита вместо вероятности (`logit` от прогноза каждой строки
#    до усреднения). Как изменились вклады глубины и бесплатной отмены? Сумма по-прежнему сходится?
# 2. Возьмите фоном не все брони, а только брони с бесплатной отменой. Что стало со вкладом бесплатной
#    отмены у брони А? На какой вопрос отвечает новое разложение?
# 3. Добавьте в `PLAYERS` близнеца глубины отдельным игроком и разложите прогноз модели `twins`.
#    Сколько вклада досталось каждому? Объедините их в одного игрока и сравните.
# 4. Испортите выгрузку слабее: час пропал у 10% отменённых броней (`share=0.1`). Видно ли это по ROC AUC
#    на отложенной части? А по графику PDP?
