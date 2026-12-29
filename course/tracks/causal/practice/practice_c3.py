"""Практика П3. Три условия идентификации.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c3.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П3. Три условия идентификации
#
# Менеджеры удержания «Чемодана» дают клиентам персональную скидку на отель — по своему
# усмотрению, после переписки в чате. Продакт хочет автоматизировать скидки и просит:
# **«Оцените по логам, насколько скидка повышает повторную бронь отеля за 90 дней»**.
#
# Ответить можно, только если выполнены три условия: взаимозаменяемость, позитивность
# и согласованность. В этой практике мы ломаем их по одному в мире, где ответ известен:
# 1. скрытый отбор менеджеров — нарушение взаимозаменяемости;
# 2. корпоративным клиентам скидки запрещены — структурное нарушение позитивности;
#    много мелких слоёв — случайное нарушение;
# 3. «скидка» бывает 5% и 15% — версии воздействия и согласованность.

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
import statsmodels.api as sm

from lib import style
from lib.world import logistic, make_users

style.setup()

# %% [markdown]
# ## Мир «Чемодана»
#
# Что есть в логах (L): сегмент, платформа, вовлечённость (терциль). Чего в логах нет (U):
# **намерение уйти** — менеджер видит его в переписке («нашёл дешевле у конкурента»).
# U повышает шанс получить скидку и снижает шанс повторной брони.
#
# Эффекты скидки на шкале логита: 5% → +0,15, 10% → +0,40, 15% → +0,60. Корпоративным
# клиентам (за отель платит работодатель) скидка не нужна: эффект 0.

# %%
EFF = {"5%": 0.15, "10%": 0.40, "15%": 0.60}


def world(n, gamma=1.5, corp_share=0.0, versions=False, seed=1):
    """Синтетические логи. gamma — сила отбора менеджеров по скрытому намерению уйти."""
    users = make_users(n, seed=seed)
    r = np.random.default_rng(seed + 1)
    d = pd.DataFrame({
        "reg": (users.segment == "постоянный").astype(int).to_numpy(),
        "platform": users.platform.to_numpy(),
        "act": users.activity.to_numpy(),
        "city": users.city.to_numpy(),
        "tenure": users.tenure_days.to_numpy(),
    })
    d["act3"] = pd.qcut(d.act, 3, labels=False)
    d["corp"] = (r.random(n) < corp_share).astype(int)
    d["U"] = (r.random(n) < 0.3).astype(int)                        # намерение уйти — в логах его нет
    # Кому менеджер дал скидку: постоянным и вовлечённым (по терцилю) чуть чаще, «уходящим» — намного чаще
    p_a = logistic(-1.7 + 0.5 * d.reg + 0.4 * (d.act3 - 1) + gamma * d.U)
    d["p_a"] = np.where(d.corp == 1, 0.0, p_a)                       # корпоративным — запрещено правилами
    d["A"] = (r.random(n) < d.p_a).astype(int)
    # Какую скидку: если версий две, постоянным чаще 15%, новичкам чаще 5%
    if versions:
        q15 = np.where(d.reg == 1, 0.75, 0.25)
        d["q15"] = q15
        d["ver"] = np.where(d.A == 0, "нет", np.where(r.random(n) < q15, "15%", "5%"))
    else:
        d["ver"] = np.where(d.A == 0, "нет", "10%")
    # Потенциальные исходы: повторная бронь отеля за 90 дней
    lin0 = -1.0 + 0.8 * d.reg + 0.4 * d.act - 1.0 * d.U + 0.5 * d.corp
    d["p0"] = logistic(lin0)
    for v, e in EFF.items():
        d["p_" + v] = logistic(lin0 + np.where(d.corp == 1, 0.0, e))
    u = r.random(n)
    p_obs = np.where(d.ver == "нет", d.p0, 0.0)
    for v in EFF:
        p_obs = np.where(d.ver == v, d["p_" + v], p_obs)
    d["Y"] = (u < p_obs).astype(int)
    return d


def standardize(d, by):
    """Стандартизованная разность рисков по слоям `by`; слои без одной из групп выбрасываются."""
    g = d.groupby(by).agg(n=("Y", "size"), n1=("A", "sum"))
    g["n0"] = g.n - g.n1
    ok = g[(g.n1 > 0) & (g.n0 > 0)].index
    r1 = d[d.A == 1].groupby(by).Y.mean()
    r0 = d[d.A == 0].groupby(by).Y.mean()
    w = g.loc[ok, "n"] / g.loc[ok, "n"].sum()
    return float(((r1.loc[ok] - r0.loc[ok]) * w).sum()), 1 - g.loc[ok, "n"].sum() / g.n.sum()


L = ["reg", "platform", "act3"]

# %% [markdown]
# ## 1. Взаимозаменяемость: скрытый отбор менеджеров
#
# Пусть скидка одна — 10%, корпоративных клиентов нет. Меняем силу отбора по скрытому
# намерению уйти (gamma) и сравниваем: наивную разность, стандартизацию по L (всё, что есть
# в логах), стандартизацию по L и U (если бы намерение было в данных) и истину.

# %%
rows = []
for gamma in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
    d = world(200_000, gamma=gamma, seed=31)
    truth = (d["p_10%"] - d.p0).mean()
    naive = d[d.A == 1].Y.mean() - d[d.A == 0].Y.mean()
    std_L, _ = standardize(d, L)
    std_LU, _ = standardize(d, L + ["U"])
    rows.append((gamma, truth, naive, std_L, std_LU, d[d.A == 1].U.mean(), d[d.A == 0].U.mean()))
exch = pd.DataFrame(rows, columns=["gamma", "истина", "наивно", "станд. по L", "станд. по L+U", "U у получивших", "U у не получивших"])
print(exch.round(4).to_string(index=False))

# %%
fig, ax = style.figure(size=(8, 4.2))
ax.plot(exch.gamma, exch["истина"], color=style.TRUTH, ls="--", lw=1.4)
ax.plot(exch.gamma, exch["наивно"], color=style.GREY, marker="o")
ax.plot(exch.gamma, exch["станд. по L"], color=style.C1, marker="o")
ax.plot(exch.gamma, exch["станд. по L+U"], color=style.C3, marker="o")
last = exch.iloc[-1]
style.label(ax, 2.56, last["истина"] + 0.006, "истина", ha="left")
style.label(ax, 2.56, last["станд. по L+U"] - 0.006, "стандартизация по L и U\n(U нет в логах)", ha="left", va="top")
style.label(ax, 2.56, last["станд. по L"], "стандартизация по L", ha="left")
style.label(ax, 2.56, last["наивно"] - 0.004, "наивная разность", ha="left", va="top")
ax.axhline(0, color=style.INK2, lw=0.8)
ax.set_xlim(-0.1, 3.6)
ax.set_xticks(exch.gamma)
ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
ax.set_ylabel("эффект скидки, п.п.")
ax.set_xlabel("сила отбора менеджеров по скрытому намерению уйти (gamma)")
style.title(ax, "Оценка эффекта скидки при скрытом отборе",
            "200 000 пользователей; скидка 10%; L — сегмент, платформа, терциль вовлечённости")
style.note(fig, "Синтетические данные. U — намерение уйти: менеджер видит его в чате, в логах его нет.")
style.save(fig, IMG / "c3_exchange.png")

# %% [markdown]
# Чем сильнее менеджеры выбирают «уходящих», тем сильнее занижена оценка по L — при
# gamma от 1,5 скидка выглядит почти бесполезной. Стандартизация по L и U попадает в истину,
# но U в логах нет.
#
# Проверка баланса это **не** ловит: после IPW по L группы идеально выровнены по всему,
# что мы видим.

# %%
d = world(200_000, gamma=1.5, seed=31)
X = pd.get_dummies(d[L].astype(str), drop_first=True).astype(float)
ps = sm.Logit(d.A, sm.add_constant(X)).fit(disp=0).predict(sm.add_constant(X))
w = np.where(d.A == 1, 1 / ps, 1 / (1 - ps))


def smd(x, a, w):
    m1 = np.average(x[a == 1], weights=w[a == 1])
    m0 = np.average(x[a == 0], weights=w[a == 0])
    s = np.sqrt((x[a == 1].var() + x[a == 0].var()) / 2)
    return (m1 - m0) / s


a = d.A.to_numpy()
smd_L = {c: smd(X[c].to_numpy(), a, w) for c in X.columns}
smd_U = smd(d.U.to_numpy().astype(float), a, w)
ipw_est = np.average(d.Y[a == 1], weights=w[a == 1]) - np.average(d.Y[a == 0], weights=w[a == 0])
print(f"После IPW по L: max |SMD| по признакам L = {max(abs(v) for v in smd_L.values()):.3f};"
      f" SMD по скрытому U = {smd_U:.2f}")
print(f"IPW по L: {ipw_est:+.2%}; истина {(d['p_10%'] - d.p0).mean():+.2%}")

# %% [markdown]
# ## 2. Позитивность
#
# ### 2а. Структурное нарушение: корпоративным скидка запрещена
#
# Теперь отбор только по L (gamma = 0, взаимозаменяемость по L выполнена), но 8% клиентов —
# корпоративные, и им скидку не дают никогда. В этом слое нет ни одного получившего скидку.

# %%
d = world(100_000, gamma=0.0, corp_share=0.08, seed=32)
share_a = d.groupby(["corp", "reg"]).A.mean()
print("Доля получивших скидку по слоям:\n", share_a.round(3).to_string())
truth_all = (d["p_10%"] - d.p0).mean()
truth_noncorp = (d.loc[d.corp == 0, "p_10%"] - d.loc[d.corp == 0, "p0"]).mean()
std_noncorp, _ = standardize(d[d.corp == 0], L)
std_all, dropped = standardize(d, L + ["corp"])
# «Решение» моделью: логистическая регрессия без взаимодействия переносит эффект на корпоративных
Xm = pd.get_dummies(d[L].astype(str), drop_first=True).astype(float)
Xm["corp"] = d.corp
Xm["A"] = d.A
fit = sm.Logit(d.Y, sm.add_constant(Xm)).fit(disp=0)
X1, X0 = Xm.copy(), Xm.copy()
X1["A"], X0["A"] = 1, 0
gform_all = (fit.predict(sm.add_constant(X1, has_constant="add")) - fit.predict(sm.add_constant(X0, has_constant="add"))).mean()
gform_corp = (fit.predict(sm.add_constant(X1, has_constant="add"))[d.corp == 1] - fit.predict(sm.add_constant(X0, has_constant="add"))[d.corp == 1]).mean()
print(f"\nИстина для всех {truth_all:+.2%}, для некорпоративных {truth_noncorp:+.2%}, для корпоративных 0")
print(f"Стандартизация по слоям с корпоративными: выброшено {dropped:.1%} аудитории, оценка {std_all:+.2%}"
      " — это эффект для некорпоративных, а не для всех")
print(f"Стандартизация среди некорпоративных: {std_noncorp:+.2%}")
print(f"Модель без взаимодействия, «для всех»: {gform_all:+.2%}; для корпоративных модель придумала {gform_corp:+.2%}")

# %%
fig, ax = style.figure(size=(8, 3.6))
labels = ["новички", "постоянные", "корпоративные\nновички", "корпоративные\nпостоянные"]
vals = [share_a[(0, 0)], share_a[(0, 1)], share_a[(1, 0)], share_a[(1, 1)]]
colors = [style.C1, style.C1, style.C2, style.C2]
ax.bar(range(4), vals, color=colors, width=0.6)
for i, v in enumerate(vals):
    style.label(ax, i, v + 0.008, style.pct(v, 1), ha="center", va="bottom")
style.label(ax, 2.5, 0.07, "нет ни одного\nполучившего скидку", ha="center", color=style.INK2)
ax.set_xticks(range(4), labels)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, max(vals) * 1.35)
ax.set_ylabel("доля получивших скидку")
style.title(ax, "Доля получивших скидку по слоям",
            "100 000 пользователей; 8% корпоративных, им скидка запрещена правилами")
style.save(fig, IMG / "c3_structural.png")

# %% [markdown]
# ### 2б. Случайное нарушение: слоёв больше, чем людей
#
# Скидку получает около 20%. Чем больше признаков мы берём в стандартизацию, тем больше
# мелких слоёв, где по случайности все получили скидку или никто. Какая доля аудитории
# оказывается в таких слоях?

# %%
big = world(200_000, gamma=0.0, seed=33)
big["act10"] = pd.qcut(big.act, 10, labels=False)
big["tenure5"] = pd.qcut(big.tenure, 5, labels=False, duplicates="drop")
covs = ["reg", "platform", "city", "act10", "tenure5"]
cov_names = ["сегмент", "+ платформа", "+ город", "+ дециль\nвовлечённости", "+ квинтиль\nстажа"]
print(f"Получили скидку: {big.A.mean():.1%}")
rand = {}
for n in [2_000, 20_000, 200_000]:
    sub = big.iloc[:n]
    shares = []
    for k in range(1, len(covs) + 1):
        g = sub.groupby(covs[:k]).A.agg(["size", "sum"])
        bad = g[(g["sum"] == 0) | (g["sum"] == g["size"])]["size"].sum()
        shares.append(bad / n)
    rand[n] = shares
    print(f"n = {n:>7}: доля аудитории в слоях без одной из групп —", [f"{s:.1%}" for s in shares])
g_all = big.groupby(covs).A.agg(["size", "sum"])
n_bad = int(((g_all["sum"] == 0) | (g_all["sum"] == g_all["size"])).sum())
print(f"Непустых слоёв при всех пяти признаках (n = 200 000): {len(g_all)}; без одной из групп: {n_bad},"
      f" в них {g_all[(g_all['sum'] == 0) | (g_all['sum'] == g_all['size'])]['size'].sum()} чел.")

# %%
fig, ax = style.figure(size=(8, 4.0))
x = np.arange(len(covs))
for (n, shares), c in zip(rand.items(), [style.C2, style.C1, style.C3]):
    ax.plot(x, shares, color=c, marker="o")
    style.label(ax, x[-1] + 0.12, shares[-1], f"n = {n:,}".replace(",", " "), ha="left")
ax.set_xticks(x, cov_names)
ax.set_xlim(-0.3, len(covs) - 0.2)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylabel("доля аудитории в слоях\nбез одной из групп")
style.title(ax, "Случайное нарушение позитивности",
            "стандартизация по всё большему набору признаков; скидку получили около 20%")
style.save(fig, IMG / "c3_random.png")

# %% [markdown]
# ## 3. Согласованность: какая скидка?
#
# Теперь в логах две версии: 5% и 15%. Менеджеры дают постоянным чаще 15%, новичкам —
# чаще 5%. Отбор только по L (gamma = 0), корпоративных нет. Оценка «эффекта скидки»
# по логам — это эффект **смеси версий**, которая сложилась в логах.

# %%
d = world(200_000, gamma=0.0, versions=True, seed=34)
print("Версии у получивших скидку:\n", pd.crosstab(d[d.A == 1].reg, d[d.A == 1].ver, normalize="index").round(2).to_string())
est_all, _ = standardize(d, L)
mix = (d.q15 * (d["p_15%"] - d.p0) + (1 - d.q15) * (d["p_5%"] - d.p0)).mean()
t5, t15, t10 = [(d["p_" + v] - d.p0).mean() for v in ["5%", "15%", "10%"]]
print(f"\nОценка «эффекта скидки» по логам: {est_all:+.2%}")
print(f"Истина: смесь версий как в логах {mix:+.2%}; 5% всем {t5:+.2%}; 15% всем {t15:+.2%};"
      f" 10% всем {t10:+.2%} (такой версии в логах нет)")
ver_rows = []
for reg_v, name in [(0, "новички"), (1, "постоянные")]:
    s = d[d.reg == reg_v]
    est, _ = standardize(s, ["platform", "act3"])
    mix_s = (s.q15 * (s["p_15%"] - s.p0) + (1 - s.q15) * (s["p_5%"] - s.p0)).mean()
    ver_rows.append((name, est, mix_s, (s["p_5%"] - s.p0).mean(), (s["p_15%"] - s.p0).mean()))
ver = pd.DataFrame(ver_rows, columns=["сегмент", "оценка по логам", "смесь как в логах", "5% всем", "15% всем"]).set_index("сегмент")
print(ver.round(4).to_string())

# %%
fig, ax = style.figure(size=(8, 4.0))
x = np.arange(2)
wdt = 0.26
ax.bar(x - wdt, ver["5% всем"], width=wdt, color=style.GREY)
ax.bar(x, ver["оценка по логам"], width=wdt, color=style.C1)
ax.bar(x + wdt, ver["15% всем"], width=wdt, color=style.C2)
for xi in x:
    for off, col in [(-wdt, "5% всем"), (0, "оценка по логам"), (wdt, "15% всем")]:
        v = ver[col].iloc[xi]
        style.label(ax, xi + off, v + 0.002, f"{style.fmt(100 * v, 1)}", ha="center", va="bottom",
                    color=style.INK if col == "оценка по логам" else style.INK2)
        style.label(ax, xi + off, -0.004, {"5% всем": "5%\nвсем", "оценка по логам": "«скидка»\nпо логам", "15% всем": "15%\nвсем"}[col],
                    ha="center", va="top", color=style.INK2, fontsize=8.5)
ax.set_xticks(x, ["новички", "постоянные"])
ax.tick_params(axis="x", pad=30, length=0)
ax.set_ylim(0, ver.max().max() * 1.2)
ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
ax.set_ylabel("эффект на повторную бронь, п.п.")
style.title(ax, "«Эффект скидки» по логам и эффекты конкретных версий",
            "200 000 пользователей; постоянным 15% в 75% случаев, новичкам — в 25%")
style.note(fig, "Синтетические данные: эффект каждой версии на шкале логита одинаков в обоих сегментах; различаются базовые риски и смесь версий.")
style.save(fig, IMG / "c3_versions.png")

# %% [markdown]
# По логам «скидка» действует на постоянных намного сильнее, чем на новичков. Но большая
# часть разницы — не в людях, а в версиях: постоянным просто чаще давали 15%. А на вопрос
# «что будет, если давать всем 10%» логи не отвечают вовсе: такой версии в них нет.
#
# ## Задания
#
# 1. В разделе 1 сделайте U повышающим повторную бронь (коэффициент +1,0 вместо −1,0).
#    В какую сторону теперь смещена стандартизация по L? Какой «рассказ» о менеджерах это описывает?
# 2. В разделе 2а добавьте в логистическую модель взаимодействие A × corp. Что модель скажет
#    о корпоративных клиентах и почему это честнее?
# 3. В разделе 2б найдите, при каком n доля аудитории в «плохих» слоях при пяти признаках
#    опускается ниже 5%.
# 4. В разделе 3 поменяйте правило версий: всем 15% с вероятностью 0,5. Совпадёт ли
#    оценка по логам с «10% всем»? Почему нет?
