"""Практика К5. Много метрик, мало осей: метод главных компонент.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k5.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К5. Много метрик, мало осей: PCA
#
# У «Чемодана» по каждому клиенту двадцать метрик: сессии, поиски, пуши, выручка, промокоды…
# Руководство просит одно число — «индекс активности». Главные компоненты умеют сворачивать
# метрики в несколько осей. Посмотрим, что при этом сохраняется, что теряется и чего индекс
# не обещал.
#
# В этой практике мы:
# 1. посмотрим, сколько в двадцати метриках повторов;
# 2. найдём первую главную ось поворотом, на двух метриках;
# 3. посчитаем все оси через SVD в четыре строки и сверим со scikit-learn;
# 4. увидим, что будет без приведения к одному масштабу;
# 5. решим, сколько осей оставить и можно ли их назвать;
# 6. проверим индекс на деле: предсказывает ли он повторную покупку, легко ли его сдвинуть.
#
# Данные синтетические: метрики созданы из трёх скрытых осей поведения и шума.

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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from lib import style
from lib.clients import AXES, make_activity

style.setup()

# %% [markdown]
# ## 1. Двадцать метрик и их повторы
#
# 5 000 клиентов, метрики за квартал. Все скошены вправо, поэтому берём логарифм (точнее,
# логарифм от «метрика плюс один», чтобы пережить нули) и приводим к среднему 0 и разбросу 1.

# %%
metrics, hidden = make_activity(5000, seed=1)
new, new_hidden = make_activity(20_000, seed=2)                     # новые клиенты — для проверки
NAMES = list(metrics.columns)
raw = metrics.to_numpy()
MU, SD = np.log1p(raw).mean(axis=0), np.log1p(raw).std(axis=0)


def scale(x):
    return (np.log1p(np.asarray(x, dtype=float)) - MU) / SD


Z, Zn = scale(raw), scale(new)
corr = np.corrcoef(Z.T)
off = corr[np.triu_indices(20, 1)]
print(metrics.describe().T[["min", "50%", "max"]].round(0).to_string())
print(f"пар метрик: {len(off)}, с корреляцией выше 0,5: {(off > 0.5).sum()}, самая сильная {off.max():.2f}")
print(f"сессии и поиски: {corr[0, 2]:.2f}; сессии и средний чек: {corr[0, NAMES.index('средний чек, ₽')]:.2f}")

fig, ax = style.figure(size=(8.6, 7.4))
im = ax.imshow(corr, cmap=style.DIV, vmin=-1, vmax=1)
ax.set_xticks(range(20), NAMES, rotation=60, ha="right", fontsize=8.5)
ax.set_yticks(range(20), NAMES, fontsize=8.5)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.75)
cb.set_label("корреляция")
cb.outline.set_visible(False)
style.title(ax, "Корреляции двадцати метрик", "5 000 клиентов, логарифмы метрик")
style.note(fig, "Данные синтетические.")
style.save(fig, IMG / "k5_corr.png")

# %% [markdown]
# ## 2. Первая ось: поворачиваем и меряем разброс
#
# Возьмём две похожие метрики, сессии и поиски. Проведём через центр облака прямую под углом
# θ и спроецируем на неё всех клиентов. У проекций какой-то разброс (дисперсия). Первая
# главная ось — та, вдоль которой он наибольший: одно число вдоль неё сохраняет о двух
# метриках больше всего.

# %%
two = Z[:, [0, 2]]
angles = np.arange(0, 180)
share = np.array([(two @ [np.cos(t), np.sin(t)]).var() for t in np.radians(angles)]) / two.var(axis=0).sum()
best = int(angles[share.argmax()])
print(f"лучший угол {best}°, доля разброса {share.max():.3f}; худший {angles[share.argmin()]}°, доля {share.min():.3f}; "
      f"вдоль одной метрики {share[0]:.3f}")
print(f"формула для двух стандартизованных метрик: (1 + r) / 2 = {(1 + corr[0, 2]) / 2:.3f}")

fig, axes = style.figure(1, 2, size=(11, 4.7), width_ratios=[1, 1.25])
ax = axes[0]
pick = np.random.default_rng(1).choice(len(two), 700, replace=False)
ax.scatter(two[pick, 0], two[pick, 1], s=9, color=style.GREY, alpha=0.7, lw=0)
for ang, color, name in [(best, style.C1, "первая ось"), ((best + 90) % 180, style.C2, "вторая ось")]:
    v = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    s = 2 * np.sqrt((two @ v).var())
    ax.plot([-s * v[0], s * v[0]], [-s * v[1], s * v[1]], color=color, lw=3, solid_capstyle="round", label=name)
ax.set_xlim(-3.6, 3.6), ax.set_ylim(-3.6, 3.6)
ax.set_aspect("equal")
ax.set_xlabel("сессии, в разбросах"), ax.set_ylabel("поиски, в разбросах")
ax.legend(loc="upper left")
style.title(ax, "Две метрики и две оси", "длина отрезка — два разброса вдоль оси")
ax = axes[1]
ax.plot(angles, share, color=style.C1)
ax.plot([best], [share.max()], "o", color=style.C1, ms=8)
style.label(ax, best + 6, share.max(), f"{best}°: {style.pct(share.max(), 0)}")
ax.set_ylim(0, 1), ax.set_xlim(0, 180)
ax.set_xticks(range(0, 181, 45))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("угол оси, градусов")
ax.set_ylabel("доля разброса вдоль оси")
style.title(ax, "Поворот оси и сохранённый разброс", "сумма разбросов двух метрик — 100%")
style.note(fig, "Показаны 700 из 5 000 клиентов. Данные синтетические.")
style.save(fig, IMG / "k5_rotate.png")

# %% [markdown]
# ## 3. Все оси сразу: SVD
#
# Для двадцати метрик поворачивать руками некуда, но есть готовое разложение матрицы:
# Z = U · S · Vᵀ. Строки Vᵀ — веса метрик в каждой оси, числа S — насколько велик разброс
# вдоль неё, а координаты клиентов на осях — просто Z · V.


# %%
def pca(X):
    """Доли разброса, веса метрик (строка — ось) и координаты клиентов."""
    X = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    sign = np.where(Vt.sum(axis=1) < 0, -1.0, 1.0)                  # знак оси произволен: берём сумму весов > 0
    return s ** 2 / (s ** 2).sum(), Vt * sign[:, None], (U * s) * sign


var, W, scores = pca(Z)
sk = PCA().fit(Z)
print(f"наибольшее расхождение долей со scikit-learn: {np.abs(var - sk.explained_variance_ratio_).max():.1e}")
print("доли разброса первых восьми осей:", var[:8].round(3), f"| первые три вместе {var[:3].sum():.3f}")
print(f"корреляция первой и второй оси: {abs(np.corrcoef(scores[:, 0], scores[:, 1])[0, 1]):.1e}")
print("веса метрик:")
print(pd.DataFrame(W[:3].T, index=NAMES, columns=["ось 1", "ось 2", "ось 3"]).round(2).to_string())
link = np.corrcoef(np.column_stack([scores[:, :3], hidden[AXES]]).T)[:3, 3:]
print("корреляции осей со скрытыми осями поведения:")
print(pd.DataFrame(link, index=["ось 1", "ось 2", "ось 3"], columns=AXES).round(2).to_string())

fig, ax = style.figure(size=(7.4, 7.0))
im = ax.imshow(W[:3].T, cmap=style.DIV, vmin=-0.5, vmax=0.5, aspect="auto")
ax.set_yticks(range(20), NAMES)
ax.set_xticks(range(3), [f"ось {j + 1}\n{style.pct(var[j], 0)} разброса" for j in range(3)])
ax.xaxis.tick_top()
ax.tick_params(length=0)
ax.grid(False)
for i in range(20):
    for j in range(3):
        ax.text(j, i, style.fmt(W[j, i], 2), ha="center", va="center", fontsize=9,
                color="white" if abs(W[j, i]) > 0.38 else style.INK)
ax.set_title("Веса метрик в трёх первых осях\n", loc="left", pad=34)
style.note(fig, "Знак оси произволен: важны только различия знаков внутри столбца. Данные синтетические.")
style.save(fig, IMG / "k5_weights.png")

# %% [markdown]
# Сколько информации о каждой метрике остаётся, если хранить не двадцать чисел, а одно, два, три?

# %%
Sn = Zn @ W.T
kept = {k: 1 - ((Zn - Sn[:, :k] @ W[:k]) ** 2).mean(axis=0) / Zn.var(axis=0) for k in (1, 2, 3)}
kept = pd.DataFrame(kept, index=NAMES)
print("доля разброса метрики, восстановленная по k осям (новые клиенты):")
print(kept.round(2).to_string())
print("в среднем:", kept.mean().round(3).to_dict())

# %% [markdown]
# ## 4. Масштаб решает всё
#
# PCA ищет, где разброс больше. Если выручка в рублях, а сессии в штуках, ответ известен заранее.

# %%
for name, X in {"как есть": raw, "логарифм без стандартизации": np.log1p(raw), "логарифм и стандартизация": Z}.items():
    v, w_, _ = pca(X)
    top = np.argsort(-np.abs(w_[0]))[:3]
    print(f"{name:28s}: первая ось {v[0]:.3f} разброса; главные веса " +
          ", ".join(f"{NAMES[i]} {w_[0, i]:.3f}" for i in top))

# %% [markdown]
# ## 5. Сколько осей оставить
#
# Даже у независимых метрик какая-то ось будет «первой». Поэтому сравниваем не с нулём, а с
# теми же данными, где каждый столбец перемешан отдельно: разбросы те же, связей нет. Второй
# способ — устойчивость: посчитать оси на двух независимых выгрузках и сравнить координаты
# одних и тех же клиентов.

# %%
r = np.random.default_rng(0)
shuffled = np.array([pca(np.column_stack([r.permutation(c) for c in Z.T]))[0] for _ in range(50)])
A, B = pca(scale(make_activity(5000, seed=11)[0]))[1], pca(scale(make_activity(5000, seed=12)[0]))[1]
same = np.array([abs(np.corrcoef(Zn @ A[j], Zn @ B[j])[0, 1]) for j in range(20)])
print("доля разброса у перемешанных данных:", shuffled.mean(axis=0)[:6].round(3), "| 95-й перцентиль", np.quantile(shuffled, 0.95, axis=0)[:3].round(3))
print("осей выше перемешанных:", int((var > np.quantile(shuffled, 0.95, axis=0)).argmin()))
print("согласие осей двух выгрузок:", same[:12].round(2))
big = int(np.abs(W[3]).argmax())
print(f"четвёртая ось — почти одна метрика: {NAMES[big]}, вес {W[3, big]:.2f}")

fig, ax = style.figure(size=(9, 4.5))
x = np.arange(1, 21)
ax.bar(x, var, color=[style.C1 if j < 3 else style.GREY for j in range(20)], width=0.7)
ax.plot(x, shuffled.mean(axis=0), color=style.C2, lw=2)
style.label(ax, 13.2, shuffled.mean(axis=0)[12] + 0.022, "те же метрики, столбцы перемешаны")
for j in range(3):
    style.label(ax, x[j], var[j] + 0.012, style.pct(var[j], 0), ha="center")
ax.set_xticks(x)
ax.set_ylim(0, 0.42)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="x", visible=False)
ax.set_xlabel("номер оси"), ax.set_ylabel("доля общего разброса")
style.title(ax, "Доля разброса на каждой оси", "5 000 клиентов, 20 стандартизованных метрик")
style.note(fig, "Оранжевая линия — среднее по 50 перемешиваниям. Данные синтетические.")
style.save(fig, IMG / "k5_scree.png")

# %% [markdown]
# ## 6. Индекс на деле
#
# «Индекс активности» — координата на первой оси. Три вопроса к нему.
#
# **Лучше ли он простого среднего** стандартизованных метрик? **Предсказывает ли он то, что
# нас волнует**, — повторную покупку? **Можно ли его сдвинуть**, ничего не изменив в жизни
# клиентов?

# %%
index, index_new = scores[:, 0], Sn[:, 0]
print(f"корреляция индекса с простым средним двадцати метрик: {np.corrcoef(index, Z.mean(axis=1))[0, 1]:.3f}")

y, yn, pn = hidden["repeat"].to_numpy(), new_hidden["repeat"].to_numpy(), new_hidden["p_true"].to_numpy()
floor, ceil = np.mean((yn - y.mean()) ** 2), np.mean((yn - pn) ** 2)
print(f"повторных покупок {yn.mean():.3f}; ошибка: одна доля для всех {floor:.4f}, потолок {ceil:.4f}, AUC потолка {roc_auc_score(yn, pn):.3f}")


def check(name, a, b):
    p = LogisticRegression(max_iter=2000).fit(a, y).predict_proba(b)[:, 1]
    err = np.mean((yn - p) ** 2)
    row = (roc_auc_score(yn, p), err, (floor - err) / (floor - ceil))
    print(f"{name:32s}: AUC {row[0]:.3f}, ошибка {row[1]:.4f}, пути до потолка {row[2]:.2f}")
    return row


check("простое среднее метрик", Z.mean(axis=1)[:, None], Zn.mean(axis=1)[:, None])
single = [check(f"только ось {j + 1}", scores[:, [j]], Sn[:, [j]]) for j in range(6)]
for k in (2, 3, 6):
    check(f"первые {k} осей", scores[:, :k], Sn[:, :k])
check("все 20 метрик", Z, Zn)

fig, axes = style.figure(1, 2, size=(10.5, 4.1), sharey=True)
pos = np.arange(6)[::-1]
axes[0].barh(pos, var[:6], color=style.C1, height=0.62)
axes[1].barh(pos, [max(s[2], 0) for s in single], color=style.C2, height=0.62)
for p_, v, s in zip(pos, var[:6], single):
    style.label(axes[0], v + 0.006, p_, style.pct(v, 0))
    style.label(axes[1], max(s[2], 0) + 0.006, p_, style.pct(max(s[2], 0), 0))
for ax in axes:
    ax.set_yticks(pos, [f"ось {j + 1}" for j in range(6)])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(0, 0.47)
    ax.grid(axis="y", visible=False)
axes[0].set_xlabel("доля разброса двадцати метрик")
axes[1].set_xlabel("доля пути от «одной доли для всех» до потолка")
style.title(axes[0], "Сколько разброса на оси", "PCA смотрит только на это")
style.title(axes[1], "Сколько ось говорит о повторной покупке", "регрессия на одной оси, новые клиенты")
style.note(fig, "5 000 клиентов для обучения, 20 000 новых. Данные синтетические.")
style.save(fig, IMG / "k5_outcome.png")

# %% [markdown]
# Теперь сдвинем индекс. Маркетинг вдвое чаще шлёт пуши: открытий и кликов стало больше,
# а поведение и покупки клиентов — те же самые. И второй опыт: в выгрузку добавили восемь
# столбцов, почти повторяющих метрику «промокоды» (по видам акций).

# %%
pushed, pushed_hidden = make_activity(20_000, seed=2, extra_pushes=np.log(2))
Sp = scale(pushed) @ W.T
print(f"открытых пушей на клиента: {new['открытые пуши'].mean():.1f} → {pushed['открытые пуши'].mean():.1f}; "
      f"индекс вырос на {(Sp[:, 0].mean() - index_new.mean()) / index_new.std():.2f} разброса; "
      f"повторных покупок {yn.mean():.3f} → {pushed_hidden['repeat'].mean():.3f}")
print(f"клиентов в «верхних 20% по индексу»: {(index_new > np.quantile(index_new, 0.8)).mean():.3f} → {(Sp[:, 0] > np.quantile(index_new, 0.8)).mean():.3f}")

k = NAMES.index("промокоды")
copies = np.column_stack([0.9 * Z[:, k] + np.sqrt(1 - 0.81) * r.normal(size=len(Z)) for _ in range(8)])
_, _, sc2 = pca(np.column_stack([Z, copies]))
for name, s in {"20 метрик": scores[:, 0], "20 метрик и 8 почти копий": sc2[:, 0]}.items():
    print(f"{name:26s}: связь первой оси с осями поведения " +
          ", ".join(f"{a} {abs(np.corrcoef(s, hidden[a])[0, 1]):.2f}" for a in AXES))

# %% [markdown]
# ## 7. Карта вместо осей: t-SNE и его обещания
#
# t-SNE раскладывает клиентов на плоскости так, чтобы соседи остались соседями. Проверим на данных, где
# правда известна: три группы — две рядом, третья далеко, и одна из них втрое плотнее. А потом — на
# облаке, где групп нет вовсе.

# %%
from sklearn.manifold import TSNE

r2 = np.random.default_rng(8)
centers = np.array([[0, 0], [5, 0], [40, 0]]) @ np.eye(2, 10)
known = np.repeat([0, 1, 2], 150)
pts = centers[known] + r2.normal(size=(450, 10)) * np.array([1.0, 0.3, 1.0])[known, None]
cloud = r2.normal(size=(450, 10))
maps = {p: TSNE(perplexity=p, init="random", random_state=1).fit_transform(pts) for p in (5, 50)}
flat_map = TSNE(perplexity=5, init="random", random_state=1).fit_transform(cloud)


def shape(M, g):
    c = np.array([M[g == j].mean(0) for j in range(3)])
    rad = [np.sqrt(((M[g == j] - c[j]) ** 2).sum(1).mean()) for j in range(3)]
    return np.linalg.norm(c[0] - c[1]), np.linalg.norm(c[0] - c[2]), rad


for name, M in [("на самом деле", pts), ("t-SNE, перплексия 5", maps[5]), ("t-SNE, перплексия 50", maps[50])]:
    a, b, rad = shape(M, known)
    print(f"{name}: до дальней группы в {b / a:.1f} раза дальше, чем до ближней; радиусы групп относительно первой 1 : {rad[1] / rad[0]:.2f} : {rad[2] / rad[0]:.2f}")
from sklearn.neighbors import NearestNeighbors
def kept(A, B, k=10):
    f = lambda M: NearestNeighbors(n_neighbors=k + 1).fit(M).kneighbors(M)[1][:, 1:]
    return np.mean([len(set(x) & set(y)) / k for x, y in zip(f(A), f(B))])
print(f"из десяти ближайших соседей на карте осталось: группы {kept(pts, maps[50]):.2f}, облако без групп {kept(cloud, flat_map):.2f}; PCA на плоскость: {kept(pts, pca(pts)[2][:, :2]):.2f} и {kept(cloud, pca(cloud)[2][:, :2]):.2f}")

fig, axes = style.figure(1, 4, size=(13, 3.7))
two_d = pts[:, :2]
for ax, M, g, (t1, t2) in zip(axes, [two_d, maps[5], maps[50], flat_map], [known, known, known, None],
                              [("Как на самом деле", "две оси из десяти"), ("t-SNE, перплексия 5", "те же клиенты"), ("t-SNE, перплексия 50", "те же клиенты"), ("t-SNE на облаке без групп", "перплексия 5")]):
    if g is None:
        ax.plot(M[:, 0], M[:, 1], "o", ms=3, color=style.GREY)
    else:
        for j, c in enumerate([style.C1, style.C2, style.C3]):
            ax.plot(M[g == j, 0], M[g == j, 1], "o", ms=3, color=c)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_aspect("equal", "datalim")
    style.title(ax, t1, t2)
style.save(fig, IMG / "k5_tsne.png")

# %% [markdown]
# ## Задания
#
# 1. Посчитайте индекс по пяти метрикам вместо двадцати: сессии, поиски, заказы, средний чек,
#    промокоды. Какова его корреляция с индексом из двадцати? Что стало с весами?
# 2. Обучите регрессию повторной покупки на трёх осях и умножьте её коэффициенты на веса `W`.
#    Получится «индекс повторной покупки» по исходным метрикам. У каких метрик вес больше всего
#    отличается от весов первой оси?
# 3. Возьмите k-средних из К4 с тремя группами и примените к двадцати метрикам, а потом к
#    первым трём осям. Насколько совпали группы? А есть ли здесь сегменты — что говорит BIC смеси
#    на трёх осях?
# 4. Уменьшите обучающую выборку до 200 клиентов и повторите раздел 5. Сколько осей теперь
#    устойчивы (согласие выше 0,95)?
