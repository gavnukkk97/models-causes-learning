"""Практика П2. Рандомизация, стандартизация и IPW.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c2.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П2. Рандомизация, стандартизация и IPW
#
# После первой поездки «Чемодан» дарит промокод «−1 500 ₽ на вторую поездку». Промокод
# разыгрывали случайно, но CRM решила, что постоянные клиенты ценнее: им промокод выпадал
# с вероятностью 70%, новичкам — 20%. Исход — повторная бронь за 60 дней.
#
# Вопрос продакта: **на сколько вырастет доля повторных броней, если дарить промокод всем?**
#
# В этой практике мы:
# 1. посчитаем руками стандартизацию и обратное взвешивание (IPW) на таблице из четырёх клеток;
# 2. убедимся, что они дают одно и то же, и построим псевдопопуляцию;
# 3. повторим эксперимент 500 раз и сравним наивную разность, стандартизацию и IPW;
# 4. посмотрим, что происходит с весами, когда воздействие в слое редкое.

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
from lib.world import logistic, logit, make_users

style.setup()

# %% [markdown]
# ## 1. Таблица из четырёх клеток
#
# 1 000 пользователей после первой поездки: 600 новичков и 400 постоянных. L — сегмент,
# A — промокод, Y — повторная бронь за 60 дней. Внутри каждого сегмента промокод выпадал
# случайно — это **условная рандомизация**: монетка своя для каждого слоя L.

# %%
cells = pd.DataFrame({
    "L": ["новичок", "новичок", "постоянный", "постоянный"],
    "A": [0, 1, 0, 1],
    "n": [480, 120, 120, 280],        # 20% новичков и 70% постоянных получили промокод
    "y": [48, 24, 36, 126],           # сколько из них вернулись за 60 дней
})
cells["риск"] = cells.y / cells.n
print(cells.to_string(index=False))

N_ALL = cells.n.sum()
p_L = cells.groupby("L").n.sum() / N_ALL                       # P(L): состав всей аудитории
p_A_given_L = cells.set_index(["L", "A"]).n / cells.groupby("L").n.sum().reindex(
    cells.L).to_numpy()                                         # P(A = a | L)
print("\nP(L):", p_L.round(2).to_dict())
print("P(A = 1 | L):", {l: round(float(p_A_given_L[(l, 1)]), 2) for l in p_L.index})

naive1 = cells.query("A == 1").y.sum() / cells.query("A == 1").n.sum()
naive0 = cells.query("A == 0").y.sum() / cells.query("A == 0").n.sum()
print(f"\nНаивно: с промокодом {naive1:.1%}, без {naive0:.1%}, разность {naive1 - naive0:+.1%}")
for l in p_L.index:
    r1 = cells.query("L == @l and A == 1").риск.item()
    r0 = cells.query("L == @l and A == 0").риск.item()
    print(f"  {l}: с промокодом {r1:.0%}, без {r0:.0%}, разность {r1 - r0:+.0%}")

# %% [markdown]
# ## 2. Стандартизация руками
#
# Риск в мире «промокод всем» = средний риск получивших промокод **внутри слоёв**,
# взвешенный по составу **всей** аудитории:
#
# E[Y(a)] = Σ_l P(Y = 1 | A = a, L = l) · P(L = l)

# %%
def standardize(cells, weights_L):
    """Стандартизованный риск для A = 1 и A = 0 по заданному составу слоёв."""
    out = {}
    for a in (0, 1):
        risk = cells.query("A == @a").set_index("L").риск
        out[a] = float((risk * weights_L).sum())
    return out


std = standardize(cells, p_L)
for a in (1, 0):
    terms = " + ".join(f"{p_L[l]:.1f} · {cells.query('L == @l and A == @a').риск.item():.0%}" for l in p_L.index)
    print(f"E[Y({a})] = {terms} = {std[a]:.1%}")
print(f"Стандартизация: средний эффект {std[1] - std[0]:+.1%}")

# %% [markdown]
# ## 3. Обратное взвешивание руками
#
# Каждому пользователю — вес 1 / P(A = его фактическое воздействие | L). Новичок с промокодом
# получил его с вероятностью 0,2 — его вес 5: он «представляет» пятерых новичков, из которых
# промокод достался бы одному. Взвешенные группы образуют **псевдопопуляцию**.

# %%
cells["P(A|L)"] = [p_A_given_L[(l, a)] for l, a in zip(cells.L, cells.A)]
cells["вес"] = 1 / cells["P(A|L)"]
cells["n_псевдо"] = cells.n * cells["вес"]
cells["y_псевдо"] = cells.y * cells["вес"]
print(cells[["L", "A", "n", "y", "P(A|L)", "вес", "n_псевдо", "y_псевдо"]].round(2).to_string(index=False))

ipw = {a: cells.query("A == @a").y_псевдо.sum() / cells.query("A == @a").n_псевдо.sum() for a in (0, 1)}
print(f"\nПсевдопопуляция: {cells.n_псевдо.sum():.0f} человек — каждый из {N_ALL} встречается и с промокодом, и без")
print(f"IPW: E[Y(1)] = {ipw[1]:.1%}, E[Y(0)] = {ipw[0]:.1%}, средний эффект {ipw[1] - ipw[0]:+.1%}")
print(f"Расхождение со стандартизацией: {abs((ipw[1] - ipw[0]) - (std[1] - std[0])):.1e}")

# Стабилизированные веса P(A) / P(A | L): та же оценка, псевдопопуляция исходного размера
p_A = cells.groupby("A").n.sum() / N_ALL
cells["вес_стаб"] = cells.A.map(p_A) / cells["P(A|L)"]
sw = {a: (cells.query("A == @a").y * cells.query("A == @a").вес_стаб).sum()
      / (cells.query("A == @a").n * cells.query("A == @a").вес_стаб).sum() for a in (0, 1)}
print(f"Стабилизированные веса: {cells.вес_стаб.round(2).tolist()}, размер псевдопопуляции "
      f"{(cells.n * cells.вес_стаб).sum():.0f}, эффект {sw[1] - sw[0]:+.1%}")

# %% [markdown]
# ## 4. Чью популяцию стандартизуем
#
# Если взвесить слои по составу **получивших** промокод, получим эффект у получивших (ATT);
# по составу не получивших — эффект у не получивших. Эффект в слоях разный (10 и 15 п.п.),
# состав разный — и ответы разные. Линейная регрессия с контролем на сегмент тоже взвешивает
# слои — но по-своему: по дисперсии воздействия в слое.

# %%
comp = {
    "вся аудитория": p_L,
    "получившие": cells.query("A == 1").set_index("L").n / cells.query("A == 1").n.sum(),
    "не получившие": cells.query("A == 0").set_index("L").n / cells.query("A == 0").n.sum(),
}
for name, w in comp.items():
    s = standardize(cells, w)
    print(f"{name:<15} доля новичков {w['новичок']:.0%}: Y(1) {s[1]:.1%}, Y(0) {s[0]:.1%}, эффект {s[1] - s[0]:+.1%}")

# Линейная регрессия Y ~ A + сегмент на тех же 1 000 строках: ещё один способ взвесить слои
rows_1000 = cells.loc[cells.index.repeat(cells.n)].reset_index(drop=True)
rows_1000["Y"] = np.concatenate([[1] * y + [0] * (n - y) for n, y in zip(cells.n, cells.y)])
X = sm.add_constant(np.column_stack([rows_1000.A, (rows_1000.L == "постоянный").astype(int)]).astype(float))
beta_A = sm.OLS(rows_1000.Y.to_numpy(float), X).fit().params[1]
w_ols = {l: p_L[l] * p_A_given_L[(l, 1)] * (1 - p_A_given_L[(l, 1)]) for l in p_L.index}
tot = sum(w_ols.values())
print(f"Регрессия Y ~ A + сегмент: коэффициент при A {beta_A:+.2%}; веса слоёв "
      + ", ".join(f"{l} {w / tot:.2f}" for l, w in w_ols.items()) + " (пропорциональны P(L)·P(A|L)·(1 − P(A|L)))")

# %%
fig, ax = style.figure(size=(8, 4.0))
rows = [("новички", 0), ("постоянные", 1), ("все (наивно)", 2.3)]
for (name, y), (r0, r1) in zip(rows, [
        (cells.риск[0], cells.риск[1]), (cells.риск[2], cells.риск[3]), (naive0, naive1)]):
    ax.plot([r0, r1], [y, y], color=style.GREY, lw=2, zorder=1)
    ax.scatter([r0], [y], color=style.GREY, s=70, zorder=2)
    ax.scatter([r1], [y], color=style.C1, s=70, zorder=3)
    style.label(ax, r1 + 0.012, y, f"+{style.fmt(100 * (r1 - r0), 1)} п.п.", ha="left")
ax.scatter([std[0]], [3.3], color=style.GREY, s=70, zorder=2)
ax.scatter([std[1]], [3.3], color=style.C1, s=70, zorder=3)
ax.plot([std[0], std[1]], [3.3, 3.3], color=style.GREY, lw=2, zorder=1)
style.label(ax, std[1] + 0.012, 3.3, f"+{style.fmt(100 * (std[1] - std[0]), 1)} п.п.", ha="left")
ax.set_yticks([0, 1, 2.3, 3.3], ["новички", "постоянные", "все: наивно", "все: стандартизация"])
ax.invert_yaxis()
ax.set_xlim(0, 0.6)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("доля повторных броней за 60 дней")
style.label(ax, naive0, 2.3 - 0.38, "без промокода", ha="center", color=style.INK2, fontsize=9)
style.label(ax, naive1, 2.3 - 0.38, "с промокодом", ha="center", color=style.INK2, fontsize=9)
ax.set_ylim(3.7, -0.5)
style.title(ax, "Повторные брони с промокодом и без: в слоях, наивно и после стандартизации",
            "1 000 пользователей; промокод получили 20% новичков и 70% постоянных")
style.save(fig, IMG / "c2_strata.png")

# %%
fig, ax = style.figure(size=(8, 3.6))
bars = [
    ("вся аудитория", p_L["новичок"]),
    ("получили промокод", comp["получившие"]["новичок"]),
    ("не получили", comp["не получившие"]["новичок"]),
    ("псевдопопуляция: с промокодом", cells.query("A == 1").set_index("L").n_псевдо["новичок"] / cells.query("A == 1").n_псевдо.sum()),
    ("псевдопопуляция: без", cells.query("A == 0").set_index("L").n_псевдо["новичок"] / cells.query("A == 0").n_псевдо.sum()),
]
for i, (name, s_new) in enumerate(bars):
    ax.barh(i, s_new, color=style.C1, height=0.6)
    ax.barh(i, 1 - s_new, left=s_new, color=style.C2, height=0.6)
    style.label(ax, s_new / 2, i, style.pct(s_new), ha="center", color="white", weight="bold")
    style.label(ax, s_new + (1 - s_new) / 2, i, style.pct(1 - s_new), ha="center", color="white", weight="bold")
ax.set_yticks(range(len(bars)), [b[0] for b in bars])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="y", visible=False)
style.label(ax, 0.01, -0.75, "новички", color=style.INK, ha="left", weight="bold")
style.label(ax, 0.99, -0.75, "постоянные", color=style.INK, ha="right", weight="bold")
ax.set_ylim(len(bars) - 0.5, -1.1)
style.title(ax, "Состав групп: в логах и в псевдопопуляции IPW", "доля новичков (синий) и постоянных (оранжевый)")
style.save(fig, IMG / "c2_pseudo.png")

# %% [markdown]
# В логах среди получивших промокод новичков 30%, среди не получивших — 80%. Сравнивать
# такие группы — значит сравнивать разных людей. В псевдопопуляции обе группы устроены
# как вся аудитория: 60% новичков, 40% постоянных. Промокод в ней от сегмента не зависит —
# как в эксперименте с одной монеткой для всех.
#
# ## 5. Повторяем эксперимент 500 раз
#
# Таблица выше — одна реализация. Сгенерируем 500 аудиторий по 5 000 пользователей
# с тем же механизмом: сегмент из `make_users`, промокод с вероятностью 20% / 70%,
# потенциальные исходы с теми же рисками, что в таблице. Сравним три оценки:
# наивную разность, стандартизацию и IPW с известными по дизайну вероятностями.

# %%
RISK0 = {"новичок": 0.10, "постоянный": 0.30}
RISK1 = {"новичок": 0.20, "постоянный": 0.45}


def one_world(n, p_new, p_reg, seed):
    users = make_users(n, seed=seed)
    r = np.random.default_rng(seed + 10_000)
    reg = (users.segment == "постоянный").to_numpy()
    pa = np.where(reg, p_reg, p_new)                                # P(A = 1 | L) — по дизайну
    a = (r.random(n) < pa).astype(int)
    u = r.random(n)                                                 # общий шум: Y(1) ≥ Y(0) у каждого
    y0 = (u < np.where(reg, RISK0["постоянный"], RISK0["новичок"])).astype(int)
    y1 = (u < np.where(reg, RISK1["постоянный"], RISK1["новичок"])).astype(int)
    y = np.where(a == 1, y1, y0)
    return reg, a, y, pa, (y1 - y0).mean()


def estimates(reg, a, y, pa):
    naive = y[a == 1].mean() - y[a == 0].mean()
    # стандартизация по долям слоёв в этой аудитории
    st = 0.0
    for m in (reg, ~reg):
        st += m.mean() * (y[m & (a == 1)].mean() - y[m & (a == 0)].mean())
    # IPW с вероятностями из дизайна (отношение Хорвица — Томпсона)
    w = np.where(a == 1, 1 / pa, 1 / (1 - pa))
    ipw_known = (w * y * a).sum() / len(y) - (w * y * (1 - a)).sum() / len(y)
    return naive, st, ipw_known


sims = []
for s in range(500):
    reg, a, y, pa, true_ace = one_world(5_000, 0.2, 0.7, seed=100 + s)
    sims.append((*estimates(reg, a, y, pa), true_ace))
sims = pd.DataFrame(sims, columns=["наивно", "стандартизация", "IPW", "истина"])
print(sims.describe().loc[["mean", "std"]].round(4).to_string())
TRUE_ACE = 0.6 * (RISK1["новичок"] - RISK0["новичок"]) + 0.4 * (RISK1["постоянный"] - RISK0["постоянный"])
print(f"Истинный средний эффект в генеральной совокупности: {TRUE_ACE:+.1%}")

# %%
fig, ax = style.figure(size=(8, 4.0))
bins = np.linspace(0.04, 0.30, 66)
ax.hist(sims["наивно"], bins=bins, color=style.GREY, alpha=0.9)
ax.hist(sims["стандартизация"], bins=bins, color=style.C1, alpha=0.75)
ax.hist(sims["IPW"], bins=bins, histtype="step", color=style.C2, lw=1.8)
ax.axvline(TRUE_ACE, color=style.TRUTH, ls="--", lw=1.2)
ymax = ax.get_ylim()[1] * 1.3
ax.set_ylim(0, ymax)
ax.set_xlim(0, 0.30)
style.label(ax, TRUE_ACE + 0.003, ymax * 0.97, "истинный эффект", ha="left", va="top")
style.label(ax, sims["наивно"].mean(), ymax * 0.9, "наивная разность", ha="center")
style.label(ax, 0.004, ymax * 0.97, "стандартизация (синий)\nи IPW (оранжевый контур)", ha="left", va="top")
ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
ax.set_xlabel("оценка среднего эффекта, п.п.")
ax.set_ylabel("число симуляций")
style.title(ax, "Оценки эффекта промокода в 500 симуляциях",
            "по 5 000 пользователей; промокод 20% новичкам и 70% постоянным")
style.note(fig, "Синтетические данные: истинный эффект известен по построению.")
style.save(fig, IMG / "c2_sims.png")

# %% [markdown]
# Стандартизация и IPW попадают в истину в среднем, наивная разность — нет.
# Разброс у IPW с вероятностями «из дизайна» чуть больше, чем у стандартизации.
# Если в IPW подставить не заданные, а **посчитанные по данным** доли промокода в слоях,
# IPW совпадёт со стандартизацией в каждой симуляции — проверим.

# %%
reg, a, y, pa, _ = one_world(5_000, 0.2, 0.7, seed=100)
pa_hat = np.where(reg, a[reg].mean(), a[~reg].mean())               # доли промокода в слоях по данным
w_hat = np.where(a == 1, 1 / pa_hat, 1 / (1 - pa_hat))
ipw_hat = (w_hat * y * a).sum() / (w_hat * a).sum() - (w_hat * y * (1 - a)).sum() / (w_hat * (1 - a)).sum()
print(f"Одна симуляция: стандартизация {estimates(reg, a, y, pa)[1]:+.4f}, IPW с долями из данных {ipw_hat:+.4f}")

# %% [markdown]
# ## 6. Редкие пользователи «размножаются»
#
# Что, если новичкам промокод выпадал совсем редко? Вес новичка с промокодом — 1 / P(A = 1 | новичок):
# при 2% это 50. Пятьдесят человек «представлены» одним, и оценка начинает зависеть от
# горстки пользователей.

# %%
rare = []
for p_new in [0.5, 0.2, 0.1, 0.05, 0.02]:
    est = []
    for s in range(300):
        reg, a, y, pa, _ = one_world(5_000, p_new, 0.7, seed=5_000 + s)
        est.append(estimates(reg, a, y, pa)[1:])
    est = np.array(est)
    n_treated_new = int(round(5_000 * 0.6 * p_new))
    rare.append((p_new, 1 / p_new, n_treated_new, est[:, 0].std(), est[:, 1].std(), est[:, 0].mean()))
rare = pd.DataFrame(rare, columns=["P(A=1|новичок)", "макс. вес", "новичков с промокодом", "sd станд.", "sd IPW", "среднее станд."])
print(rare.round(4).to_string(index=False))

# %%
fig, ax = style.figure(size=(8, 3.8))
x = np.arange(len(rare))
ax.plot(x, rare["sd станд."], color=style.C1, marker="o")
ax.plot(x, rare["sd IPW"], color=style.C2, marker="o")
style.label(ax, x[-1] + 0.1, rare["sd IPW"].iloc[-1], "IPW с вероятностями\nиз дизайна", ha="left")
style.label(ax, x[-1] + 0.1, rare["sd станд."].iloc[-1] - 0.002, "стандартизация", ha="left", va="top")
for xi, (w, k) in enumerate(zip(rare["макс. вес"], rare["новичков с промокодом"])):
    style.label(ax, xi, 0.0035, f"вес {style.fmt(w, 0)}\n~{k} чел.", ha="center", color=style.INK2, fontsize=8.5)
ax.set_xticks(x, [style.pct(p) for p in rare["P(A=1|новичок)"]])
ax.set_xlim(-0.4, len(rare) + 0.9)
ax.set_ylim(0, rare[["sd станд.", "sd IPW"]].max().max() * 1.2)
ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.1f}")
ax.set_xlabel("вероятность промокода у новичков")
ax.set_ylabel("разброс оценки (sd), п.п.")
style.title(ax, "Разброс оценки эффекта, когда воздействие в слое редкое",
            "300 симуляций по 5 000 пользователей; постоянным промокод с вероятностью 70%")
style.note(fig, "Подписи внизу: вес новичка с промокодом, 1 / P(A = 1 | новичок), и сколько таких новичков в среднем в выборке.")
style.save(fig, IMG / "c2_rare.png")

# %% [markdown]
# Оценки остаются несмещёнными, но разброс растёт в разы: при 2% промокод в среднем
# достаётся 60 новичкам из 3 000, и каждый из них весит 50. Это не недостаток метода,
# а честное отражение того, как мало информации об эффекте у новичков.
#
# ## 7. Чего стандартизация по сегменту не умеет
#
# Всё выше работало, потому что промокод зависел **только** от сегмента. Пусть CRM
# вдобавок чаще дарила промокод вовлечённым, а вовлечённость влияет на повторную бронь.
# Стандартизация по одному сегменту больше не спасает — это вопрос взаимозаменяемости (П3).

# %%
n_big = 200_000
users = make_users(n_big, seed=7)
r = np.random.default_rng(7)
reg = (users.segment == "постоянный").to_numpy()
act = users.activity.to_numpy()
act_c = act - np.where(reg, 0.6, -0.4)                         # вовлечённость внутри сегмента
pa = logistic(logit(np.where(reg, 0.7, 0.2)) + 1.0 * act_c)    # промокод чаще вовлечённым
a = (r.random(n_big) < pa).astype(int)
base0 = logit(np.where(reg, 0.30, 0.10)) + 0.8 * act_c
u = r.random(n_big)
y0 = (u < logistic(base0)).astype(int)
y1 = (u < logistic(base0 + 0.75)).astype(int)
y = np.where(a == 1, y1, y0)
st_seg = sum(m.mean() * (y[m & (a == 1)].mean() - y[m & (a == 0)].mean()) for m in (reg, ~reg))
print(f"Истинный эффект {(y1 - y0).mean():+.1%}; стандартизация только по сегменту {st_seg:+.1%}")

# %% [markdown]
# ## Задания
#
# 1. Поменяйте в таблице вероятности промокода на 50% и 50%. Что станет с наивной разностью,
#    стандартизацией и весами? Почему?
# 2. Посчитайте руками эффект у не получивших промокод (стандартизация по их составу) и
#    проверьте через IPW: не получившим вес 1, получившим — P(A = 0 | L) / P(A = 1 | L).
# 3. В разделе 6 добавьте вариант P(A = 1 | новичок) = 0,005. Сколько новичков с промокодом
#    в среднем окажется в выборке и что станет с оценкой в отдельных симуляциях?
# 4. В разделе 7 стандартизуйте по сегменту и децилю вовлечённости. Насколько уменьшится смещение?
