"""Практика П10. Воздействия во времени и g-методы.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c10.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П10. Воздействия во времени и g-методы
#
# CRM «Чемодана» три недели подряд решает, кому отправить пуш с подборкой туров. Правило
# простое: тем, кто на этой неделе не заходил в приложение, пуш отправляют чаще — «будим
# засыпающих». Пуш повышает шанс зайти на следующей неделе, а заходы ведут к брони.
# Получается петля: **активность → пуш → активность → пуш**.
#
# Маркетинг спрашивает: стоит ли слать пуши каждую неделю всем? Или только засыпающим?
#
# В этой практике мы:
# 1. создадим мир с такой петлёй, где эффект любой стратегии известен;
# 2. посмотрим, что видно в логах, и почему кажется, что пуши вредят;
# 3. убедимся, что обычная регрессия ошибается и с контролем активности, и без него;
# 4. посчитаем g-формулу — симуляцией по шагам;
# 5. посчитаем IP-взвешивание с произведением весов по неделям;
# 6. проверим методы на 200 мирах и ответим маркетингу.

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
IMG = ROOT / "course" / "tracks" / "causal" / "images"

import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from lib import style
from lib.world import logistic

style.setup()

# %% [markdown]
# ## 1. Мир: CRM-кампания из трёх недель
#
# Для каждого пользователя и каждой недели k = 1, 2, 3:
#
# - `L_k` — был ли пользователь активен на неделе k (заходил в приложение). Это мы видим.
# - `A_k` — отправили ли ему пуш в конце недели k. Правило CRM: неактивным — с вероятностью
#   0,7, активным — 0,3. Случайность в правиле есть (лимиты рассылок, тестовые сплиты),
#   поэтому в каждой ячейке истории встречаются и получившие пуш, и нет.
# - `U` — скрытое желание путешествовать в этом сезоне. Оно влияет и на активность, и на
#   бронь, но в логах его нет.
# - `Y` — бронь в неделю после кампании.
#
# Пуш повышает шанс быть активным на следующей неделе, сильнее у неактивных. Последний пуш
# ещё и напрямую подталкивает к брони. Бронь зависит от последней активности и от `U`.

# %%
K = 3
PARS = dict(
    l0=0.0, lu=1.2,               # активность на 1-й неделе: константа и влияние U
    c=-1.2, ll=2.2,               # активность дальше: константа и «привычка» (активен на прошлой неделе)
    a=1.5, al=1.0,                # эффект пуша на активность: 1,5 у неактивных, 1,5 − 1,0 = 0,5 у активных
    y0=-3.0, yl=1.3, yu=1.2,      # бронь: константа, последняя активность, U
    ya=0.6, yal=0.4,              # прямой эффект последнего пуша на бронь: 0,6 у неактивных, 0,2 у активных
    p0=0.7, p1=0.3,               # правило CRM: вероятность пуша неактивному и активному
)
A_COLS = [f"A{k}" for k in range(1, K + 1)]
L_COLS = [f"L{k}" for k in range(1, K + 1)]


def simulate(n, seed, strategy=None, p=PARS):
    """Логи кампании. strategy=None — как работала CRM; иначе функция «активность → пуш»."""
    r = np.random.default_rng(seed)
    U = r.normal(0, 1, n)
    L = np.zeros((n, K), int)
    A = np.zeros((n, K), int)
    L[:, 0] = r.random(n) < logistic(p["l0"] + p["lu"] * U)
    for k in range(K):
        if strategy is None:
            A[:, k] = r.random(n) < np.where(L[:, k] == 1, p["p1"], p["p0"])
        else:
            A[:, k] = strategy(L[:, k])
        if k + 1 < K:
            eta = p["c"] + p["ll"] * L[:, k] + A[:, k] * (p["a"] - p["al"] * L[:, k]) + p["lu"] * U
            L[:, k + 1] = r.random(n) < logistic(eta)
    eta = p["y0"] + p["yl"] * L[:, -1] + A[:, -1] * (p["ya"] - p["yal"] * L[:, -1]) + p["yu"] * U
    Y = (r.random(n) < logistic(eta)).astype(int)
    df = pd.DataFrame(np.column_stack([L, A]), columns=L_COLS + A_COLS)
    df["Y"], df["U"] = Y, U
    return df


STRATEGIES = {
    "никогда": lambda l: np.zeros_like(l),
    "всем каждую неделю": lambda l: np.ones_like(l),
    "только неактивным": lambda l: (l == 0).astype(int),
}

# Истина: «проводим» каждую стратегию на миллионе пользователей того же мира
truth = {}
for name, s in STRATEGIES.items():
    w = simulate(1_000_000, 1, s)
    truth[name] = (w.Y.mean(), w[A_COLS].sum(axis=1).mean(), w[L_COLS].mean().to_numpy())
nat = simulate(1_000_000, 1)
print("Истина (1 000 000 пользователей на стратегию):")
for name, (y, pushes, _) in truth.items():
    print(f"  {name:<20} бронь {y:.4f}   пушей на пользователя {pushes:.2f}")
print(f"  {'как работала CRM':<20} бронь {nat.Y.mean():.4f}   пушей на пользователя {nat[A_COLS].sum(axis=1).mean():.2f}")
TRUE_RD = truth["всем каждую неделю"][0] - truth["никогда"][0]
TRUE_RD_DYN = truth["только неактивным"][0] - truth["никогда"][0]
print(f"Истинный эффект «всем» против «никогда»: {100 * TRUE_RD:+.2f} п. п.; "
      f"«только неактивным» против «никогда»: {100 * TRUE_RD_DYN:+.2f} п. п.")

# %% [markdown]
# ## 2. Что видно в логах
#
# Логи кампании — 100 000 пользователей. Сравним бронирования по числу полученных пушей.

# %%
N = 100_000
df = simulate(N, 10)
df["pushes"] = df[A_COLS].sum(axis=1)
by_push = df.groupby("pushes").Y.agg(["mean", "size"])
print(by_push.round(3).to_string())
push_rate = {lab: df.loc[df[f"L{k}"] == v, f"A{k}"].mean() for k in (1,) for v, lab in [(0, "неактивные"), (1, "активные")]}
print("Доля получивших пуш на 1-й неделе:", {k: round(v, 3) for k, v in push_rate.items()})
print(f"Бронь среди тех, кто не получил ни одного пуша: {by_push['mean'][0]:.3f}, получил три: {by_push['mean'][3]:.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9), gridspec_kw={"width_ratios": [1, 2]})
ax = axes[0]
pr = [df.loc[df[f"L{k}"] == v, f"A{k}"].mean() for v in (0, 1) for k in (1, 2, 3)]
rates = [np.mean(pr[:3]), np.mean(pr[3:])]
ax.bar([0, 1], rates, color=[style.C2, style.GREY], width=0.6)
for i, v in enumerate(rates):
    style.label(ax, i, v + 0.02, style.pct(v), ha="center", va="bottom")
ax.set_xticks([0, 1], ["неактивные\nна этой неделе", "активные"])
ax.set_ylim(0, 0.85)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Кому CRM шлёт пуш", fontsize=11)
ax = axes[1]
ax.bar(by_push.index, by_push["mean"], color=style.C1, width=0.6)
for i, (m, n) in by_push.iterrows():
    style.label(ax, i, m + 0.008, f"{style.pct(m, 1)}\nn = {style.fmt(n, 0)}", ha="center", va="bottom")
ax.set_xticks(by_push.index, [f"{i} пуш." for i in by_push.index])
ax.set_ylim(0, 0.36)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Доля забронировавших по числу полученных пушей", fontsize=11)
fig.suptitle("Что видно в логах CRM-кампании", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"Логи {style.fmt(N, 0)} пользователей за три недели, seed 10. Данные синтетические.")
style.save(fig, IMG / "c10_logs.png")

# %% [markdown]
# Чем больше пушей, тем реже бронь. Причина не в пушах: их получают засыпающие, а
# засыпающие и так бронируют реже. Пуш — **следствие** низкой активности.
#
# ## 3. Обычная регрессия: без контроля активности и с ним
#
# Линейная регрессия брони на пуши трёх недель. Эффект стратегии «всем каждую неделю»
# против «никогда» в такой модели — сумма трёх коэффициентов при пушах.


# %%
def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def regression_effects(d):
    b_no = ols(d.Y.to_numpy(float), d[A_COLS].to_numpy(float))
    b_l = ols(d.Y.to_numpy(float), d[A_COLS + L_COLS].to_numpy(float))
    return b_no[1:4].sum(), b_l[1:4].sum(), b_no, b_l


rd_no, rd_l, b_no, b_l = regression_effects(df)
print("Без контроля активности: коэффициенты при пушах", np.round(b_no[1:4], 4), f"сумма {100 * rd_no:+.2f} п. п.")
print("С контролем активности:  коэффициенты при пушах", np.round(b_l[1:4], 4), f"сумма {100 * rd_l:+.2f} п. п.")
print(f"Истина: {100 * TRUE_RD:+.2f} п. п.")

# %% [markdown]
# Без контроля активности регрессия говорит «пуши вредят»: пуши спутаны с активностью.
# С контролем — «пуши почти бесполезны». Почему контроль не помог? Активность на 2-й и
# 3-й неделе играет две роли одновременно:
#
# - **конфаундер** для следующего пуша (от неё зависит, отправят ли пуш) — её надо учесть;
# - **следствие** прошлого пуша (пуш поднял активность) — через неё пуш и работает.
#   Учтя её, мы перекрываем путь, по которому действуют пуши 1-й и 2-й недели.
#
# Есть и третья проблема: активность — общее следствие пуша и скрытого `U`. Среди
# активных на 2-й неделе те, кому слали пуш, в среднем имеют более низкое `U`:
# их «дотащил» пуш, а не желание путешествовать. Контроль активности открывает путь
# «пуш → активность ← U → бронь». В жизни `U` не видно; в симуляции — можно проверить.

# %%
cells = df.groupby(["L2", "A1"]).U.agg(["mean", "size"])
print(cells.round(3).to_string())
fig, ax = style.figure(size=(8, 3.8))
xpos = {(0, 0): 0, (0, 1): 1, (1, 0): 2.6, (1, 1): 3.6}
for (l2, a1), row in cells.iterrows():
    x0 = xpos[(l2, a1)]
    ax.bar(x0, row["mean"], color=style.C1 if a1 else style.GREY, width=0.8)
    style.label(ax, x0, row["mean"] + (0.04 if row["mean"] >= 0 else -0.04), style.fmt(row["mean"], 2),
                ha="center", va="bottom" if row["mean"] >= 0 else "top")
ax.axhline(0, color=style.INK2, lw=0.8)
ax.set_xticks(list(xpos.values()), ["без пуша", "с пушем", "без пуша", "с пушем"])
style.label(ax, 0.5, -1.05, "неактивны на 2-й неделе", ha="center", color=style.INK2)
style.label(ax, 3.1, -1.05, "активны на 2-й неделе", ha="center", color=style.INK2)
ax.set_ylim(-1.15, 1.15)
ax.set_ylabel("среднее скрытое U")
style.title(ax, "Скрытое желание путешествовать: активность 2-й недели × пуш 1-й",
            "U не видно в логах; в симуляции видно, что внутри ячейки активности пуш и U связаны")
style.note(fig, "Синие столбики — получили пуш на 1-й неделе, серые — нет. Данные синтетические.")
style.save(fig, IMG / "c10_collider.png")

# %% [markdown]
# ## 4. g-формула: симуляция по шагам
#
# Идея: проиграть кампанию заново «на бумаге» для выбранной стратегии.
#
# 1. Берём активность на 1-й неделе как в данных.
# 2. Назначаем пуш по стратегии.
# 3. Разыгрываем активность на 2-й неделе по модели «активность | вся прошлая история»,
#    обученной на логах. Назначаем пуш, разыгрываем 3-ю неделю, и так далее.
# 4. В конце берём вероятность брони по модели «бронь | вся история» и усредняем.
#
# Все переменные здесь бинарные, поэтому самая гибкая модель каждого шага — доля в каждой
# ячейке истории (на бинарных данных это совпадает с логистической регрессией со всеми
# взаимодействиями). С непрерывной активностью вместо долей были бы регрессии.


# %%
def code(*bits):
    """Номер ячейки истории: биты (L1, A1, L2, …) → целое число."""
    c = np.zeros(len(bits[0]), int)
    for b in bits:
        c = c * 2 + b
    return c


def cell_share(keys, y):
    """Доля y = 1 в каждой ячейке истории: самая гибкая модель шага на бинарных данных."""
    c = code(*keys)
    size = 2 ** len(keys)
    return np.bincount(c, weights=y, minlength=size) / np.maximum(np.bincount(c, minlength=size), 1)


def g_formula(d, strategy, n_sim=200_000, seed=0):
    """g-формула симуляцией по шагам. d — словарь массивов L1…L3, A1…A3, Y."""
    t2 = cell_share([d["L1"], d["A1"]], d["L2"])                                # P(L2 | L1, A1)
    t3 = cell_share([d["L1"], d["A1"], d["L2"], d["A2"]], d["L3"])              # P(L3 | история)
    ty = cell_share([d["L1"], d["A1"], d["L2"], d["A2"], d["L3"], d["A3"]], d["Y"])  # P(Y | вся история)
    r = np.random.default_rng(seed)
    L1 = r.choice(d["L1"], n_sim)                                   # шаг 1: активность как в данных
    A1 = strategy(L1)                                               # шаг 2: пуш по стратегии
    L2 = (r.random(n_sim) < t2[code(L1, A1)]).astype(int)           # шаг 3: разыгрываем 2-ю неделю
    A2 = strategy(L2)
    L3 = (r.random(n_sim) < t3[code(L1, A1, L2, A2)]).astype(int)   # … и 3-ю
    A3 = strategy(L3)
    py = ty[code(L1, A1, L2, A2, L3, A3)]                           # шаг 4: вероятность брони
    return py.mean(), (A1 + A2 + A3).mean(), np.array([L1.mean(), L2.mean(), L3.mean()])


def as_arrays(d):
    return {c: d[c].to_numpy() for c in L_COLS + A_COLS + ["Y"]}


data = as_arrays(df)
g_res = {name: g_formula(data, s) for name, s in STRATEGIES.items()}
print("g-формула (200 000 виртуальных пользователей на стратегию):")
for name, (y, pushes, _) in g_res.items():
    print(f"  {name:<20} бронь {y:.4f} (истина {truth[name][0]:.4f})   пушей на пользователя {pushes:.2f}")
G_RD = g_res["всем каждую неделю"][0] - g_res["никогда"][0]
print(f"g-формула: эффект «всем» против «никогда» {100 * G_RD:+.2f} п. п. (истина {100 * TRUE_RD:+.2f})")

# %%
fig, axes = style.figure(1, 2, size=(10, 4.0), gridspec_kw={"width_ratios": [3, 2]})
ax = axes[0]
colors = {"никогда": style.GREY, "всем каждую неделю": style.C1, "только неактивным": style.C2}
for name in STRATEGIES:
    ax.plot([1, 2, 3], g_res[name][2], color=colors[name], marker="o")
    ax.plot([1, 2, 3], truth[name][2], color=style.TRUTH, lw=1.1, ls="--")
    style.label(ax, 3.08, g_res[name][2][-1], name)
ax.set_xlim(0.8, 4.3)
ax.set_xticks([1, 2, 3], ["1-я неделя", "2-я", "3-я"])
ax.yaxis.set_major_locator(MultipleLocator(0.05))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylabel("доля активных")
ax.set_title("Активность по неделям при каждой стратегии", fontsize=11)
ax = axes[1]
names = list(STRATEGIES)
ys = [g_res[n][0] for n in names]
ax.barh(range(3), ys, color=[colors[n] for n in names], height=0.55)
for i, n in enumerate(names):
    ax.plot([truth[n][0]] * 2, [i - 0.38, i + 0.38], color=style.TRUTH, lw=1.5, ls="--")
    style.label(ax, ys[i] + 0.004, i, f"{style.pct(ys[i], 1)}; {style.fmt(g_res[n][1], 2)} пуша", va="center")
ax.set_yticks(range(3), ["никогда", "всем", "только\nнеактивным"])
ax.invert_yaxis()
ax.set_xlim(0, 0.34)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Доля забронировавших", fontsize=11)
fig.suptitle("g-формула: кампания, проигранная заново для каждой стратегии", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Цветное — g-формула по логам; пунктир — истина (известна только в симуляции). "
                "Справа подписаны доля броней и пушей на пользователя.")
style.save(fig, IMG / "c10_steps.png")

# %% [markdown]
# ## 5. IP-взвешивание: произведение весов по неделям
#
# Второй путь — не моделировать активность, а «переписать» назначение пушей. У каждого
# пользователя считаем вероятность получить ровно ту последовательность пушей, которую он
# получил, при его активности: P(A1 | L1) · P(A2 | L2) · P(A3 | L3). Вес — обратная
# величина. Затем берём тех, чья история **совпала со стратегией**, и считаем у них
# взвешенную долю броней. Вес восполняет тех, кто стратегии не следовал.
#
# Для стратегии «только неактивным» следовавшие — те, кому пуш пришёл ровно в недели
# неактивности. Это динамическая стратегия: её «группа» определяется по ходу кампании.


# %%
def ip_weighting(d):
    """d — словарь массивов. Вес — 1 / Π P(полученный пуш | активность недели)."""
    w = np.ones(len(d["Y"]))
    for k in range(1, K + 1):
        L, A = d[f"L{k}"], d[f"A{k}"]
        p_push = cell_share([L], A)[L]                                 # P(A_k = 1 | L_k) по логам
        w *= np.where(A == 1, 1 / p_push, 1 / (1 - p_push))
    out = {}
    for name, s in STRATEGIES.items():
        follow = np.all([d[f"A{k}"] == s(d[f"L{k}"]) for k in range(1, K + 1)], axis=0)
        out[name] = (np.sum(w[follow] * d["Y"][follow]) / np.sum(w[follow]), follow.sum(), w[follow])
    return out


ipw = ip_weighting(data)
print("IP-взвешивание:")
for name, (y, n_f, wf) in ipw.items():
    print(f"  {name:<20} бронь {y:.4f} (истина {truth[name][0]:.4f})   следовали стратегии {n_f:,}".replace(",", " ")
          + f"   вес: медиана {np.median(wf):.1f}, максимум {wf.max():.1f}")
IPW_RD = ipw["всем каждую неделю"][0] - ipw["никогда"][0]
print(f"IP-взвешивание: эффект «всем» против «никогда» {100 * IPW_RD:+.2f} п. п. (истина {100 * TRUE_RD:+.2f})")

# %% [markdown]
# ## 6. Неопределённость и проверка на 200 мирах
#
# Бутстрап по пользователям даёт интервал для эффекта. А чтобы убедиться, что регрессия
# ошибается не из-за неудачной выборки, повторим весь анализ на 200 независимых логах
# того же мира.

# %%
rb = np.random.default_rng(7)
boot = []
for _ in range(200):
    b = rb.integers(0, N, N)
    d = {c: v[b] for c, v in data.items()}
    g = {n: g_formula(d, STRATEGIES[n], n_sim=50_000, seed=1)[0] for n in ("никогда", "всем каждую неделю", "только неактивным")}
    iw = ip_weighting(d)
    boot.append((g["всем каждую неделю"] - g["никогда"], g["только неактивным"] - g["никогда"],
                 iw["всем каждую неделю"][0] - iw["никогда"][0]))
boot = np.array(boot)
ci = np.percentile(boot, [2.5, 97.5], axis=0)
G_RD_DYN = g_res["только неактивным"][0] - g_res["никогда"][0]
print(f"g-формула «всем»: {100 * G_RD:+.2f} п. п., 95% интервал [{100 * ci[0, 0]:+.2f}; {100 * ci[1, 0]:+.2f}]")
print(f"g-формула «только неактивным»: {100 * G_RD_DYN:+.2f} п. п., 95% интервал "
      f"[{100 * ci[0, 1]:+.2f}; {100 * ci[1, 1]:+.2f}] (истина {100 * TRUE_RD_DYN:+.2f})")
print(f"IP-взвешивание «всем»: {100 * IPW_RD:+.2f} п. п., 95% интервал [{100 * ci[0, 2]:+.2f}; {100 * ci[1, 2]:+.2f}]")

# %%
reps = []
for seed in range(1000, 1200):
    raw = simulate(N, seed)
    rn, rl, _, _ = regression_effects(raw)
    d = as_arrays(raw)
    g1 = g_formula(d, STRATEGIES["всем каждую неделю"], n_sim=50_000, seed=seed)[0]
    g0 = g_formula(d, STRATEGIES["никогда"], n_sim=50_000, seed=seed)[0]
    iw = ip_weighting(d)
    reps.append((rn, rl, g1 - g0, iw["всем каждую неделю"][0] - iw["никогда"][0]))
reps = 100 * np.array(reps)
METHODS = ["регрессия без\nконтроля активности", "регрессия с\nконтролем активности", "g-формула", "IP-взвешивание"]
print("200 миров, эффект «всем» против «никогда», п. п.: среднее [2,5%; 97,5%]")
for m, col in zip(METHODS, reps.T):
    lo, hi = np.percentile(col, [2.5, 97.5])
    print(f"  {m.replace(chr(10), ' '):<36} {col.mean():+.2f} [{lo:+.2f}; {hi:+.2f}]")

# %%
fig, ax = style.figure(size=(8, 4.2))
jit = np.random.default_rng(3).uniform(-0.18, 0.18, len(reps))
for i, col in enumerate(reps.T):
    c = style.GREY if i < 2 else style.C1
    ax.scatter(col, i + jit, s=9, color=c, alpha=0.6, lw=0)
    ax.plot([col.mean()] * 2, [i - 0.3, i + 0.3], color=style.INK, lw=2)
    style.label(ax, col.mean(), i - 0.36, f"среднее {style.fmt(col.mean(), 1)}", ha="center", va="bottom", color=style.INK2)
ax.axvline(100 * TRUE_RD, color=style.TRUTH, lw=1.3, ls="--")
style.label(ax, 100 * TRUE_RD + 0.3, 3.45, f"истина {style.fmt(100 * TRUE_RD, 1)} п. п.", va="center")
ax.axvline(0, color=style.INK2, lw=0.8)
ax.set_yticks(range(4), METHODS)
ax.invert_yaxis()
ax.set_ylim(3.6, -0.6)
ax.set_xlabel("оценка эффекта «пуш всем каждую неделю» против «никогда», п. п.")
style.title(ax, "Оценки эффекта стратегии на 200 независимых логах",
            f"каждая точка — один мир из {N:,} пользователей".replace(",", " ") + "; тот же механизм, разные seed")
style.note(fig, "Пунктир — истинный эффект (известен только в симуляции). Данные синтетические.")
style.save(fig, IMG / "c10_estimates.png")

# %% [markdown]
# ## 7. Ответ маркетингу
#
# Сравним стратегии по эффекту и по числу пушей. «Эффект на пуш» — сколько п. п. брони
# добавляет каждый отправленный пуш в среднем.

# %%
print("Стратегия              бронь (g)  против «никогда»  пушей  п. п. на пуш")
for name in STRATEGIES:
    y, pushes, _ = g_res[name]
    rd = 100 * (y - g_res["никогда"][0])
    per = rd / pushes if pushes > 0 else float("nan")
    print(f"  {name:<20} {y:.4f}    {rd:+.2f} п. п.      {pushes:.2f}   {per:.2f}")

# %% [markdown]
# ## Задания
#
# 1. Сделайте правило CRM случайным: `p0 = p1 = 0.5` в `PARS`. Что станет с регрессией
#    без контроля активности? А с контролем? Объясните, почему вторая всё равно ошибается.
# 2. Уберите скрытое `U` из активности и брони (`lu = 0`, `yu = 0`). Какая из двух проблем
#    регрессии с контролем активности исчезнет, а какая останется?
# 3. Добавьте стратегию «пуш только активным» и сравните её с «только неактивным»
#    по эффекту и по эффекту на пуш.
# 4. Поставьте `p1 = 0.02` (активным пуш почти не шлют). Посмотрите на максимальный вес у
#    следовавших стратегии «всем» и на интервал IP-взвешивания. Как это связано с позитивностью?
