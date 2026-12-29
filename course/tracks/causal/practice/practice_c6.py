"""Практика П6. Модификация эффекта и взаимодействие.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c6.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П6. Модификация эффекта и взаимодействие
#
# «Чемодан» провёл A/B-тест промокода «−700 ₽ на отель»: случайная половина пользователей
# получила промокод, исход — бронь отеля за 14 дней. Средний эффект положительный, и маркетинг
# хочет раздать промокод всем. Финансы спрашивают: **кому промокод действительно нужен, а кто
# купил бы и так?**
#
# В этой практике мы:
# 1. посчитаем эффект в подгруппах на шкале разностей и отношений и увидим, что «есть ли
#    модификация» зависит от шкалы;
# 2. стандартизуем средний эффект на другую аудиторию;
# 3. переведём эффект в деньги и выберем, кому давать промокод;
# 4. нарежем тест на 60 срезов и посмотрим, сколько «открытий» даёт шум;
# 5. отличим модификацию эффекта от взаимодействия на тесте 2 × 2 «скидка × пуш».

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
from scipy import stats

from lib import style
from lib.world import CITIES, PLATFORMS, logistic, make_users

style.setup()


def contrast(y, a):
    """Доли в группах, разность рисков (RD) и отношение рисков (RR) с 95%-ми интервалами."""
    y1, y0 = y[a == 1], y[a == 0]
    n1, n0 = len(y1), len(y0)
    p1, p0 = y1.mean(), y0.mean()
    se_rd = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    se_lrr = np.sqrt((1 - p1) / (n1 * p1) + (1 - p0) / (n0 * p0))
    rd, rr = p1 - p0, p1 / p0
    return dict(n=n1 + n0, p0=p0, p1=p1, rd=rd, rd_lo=rd - 1.96 * se_rd, rd_hi=rd + 1.96 * se_rd,
                rr=rr, rr_lo=rr * np.exp(-1.96 * se_lrr), rr_hi=rr * np.exp(1.96 * se_lrr), se_rd=se_rd)


def pp(x, d=2):
    return style.fmt(100 * x, d)


# %% [markdown]
# ## 1. Мир и тест
#
# Механизм данных (в симуляции истина известна):
#
# - вероятность брони без промокода зависит от сегмента (постоянные бронируют чаще),
#   платформы (на iOS чаще, в вебе реже) и активности;
# - промокод сдвигает логит брони на **0,6 у новичков** и на **0,1 у постоянных**: новичкам он
#   помогает решиться на первую бронь, постоянные бронируют и так;
# - от платформы эффект на шкале логита **не зависит**.

# %%
N = 120_000
users = make_users(N, seed=6)
r = np.random.default_rng(61)                               # свой seed: поток make_users(seed=6) не повторяем
reg = (users["segment"] == "постоянный").to_numpy().astype(int)
plat = users["platform"].to_numpy()
act = users["activity"].to_numpy()
a = (r.random(N) < 0.5).astype(int)                                  # промокод: монетка 50/50

PLAT_SHIFT = {"iOS": 0.3, "Android": 0.0, "Веб": -0.5}
base = -3.2 + 1.3 * reg + 0.5 * act + np.vectorize(PLAT_SHIFT.get)(plat)
TAU = np.where(reg == 1, 0.1, 0.6)                                   # эффект промокода на шкале логита
p0_true, p1_true = logistic(base), logistic(base + TAU)
y = (r.random(N) < np.where(a == 1, p1_true, p0_true)).astype(int)

true_rd = (p1_true - p0_true).mean()
print(f"Пользователей {N}, новичков {style.pct(1 - reg.mean(), 1)}")
print(f"Истинный средний эффект промокода: {pp(true_rd)} п.п.")

strata = {"все": np.ones(N, bool), "новички": reg == 0, "постоянные": reg == 1}
strata.update({p: plat == p for p in PLATFORMS})
rows = []
for name, m in strata.items():
    c = contrast(y[m], a[m])
    c["name"] = name
    c["true_rd"] = (p1_true[m] - p0_true[m]).mean()
    c["true_rr"] = p1_true[m].mean() / p0_true[m].mean()
    c["true_or"] = (p1_true[m].mean() / (1 - p1_true[m].mean())) / (p0_true[m].mean() / (1 - p0_true[m].mean()))
    rows.append(c)
tab = pd.DataFrame(rows).set_index("name")
print("\nСлой         без промо  с промо   RD, п.п. [95%]          RR [95%]           истинные RD / RR / OR")
for nm, c in tab.iterrows():
    print(f"{nm:<11} {style.pct(c.p0, 1):>8} {style.pct(c.p1, 1):>8}   {pp(c.rd):>5} [{pp(c.rd_lo)}; {pp(c.rd_hi)}]"
          f"   {style.fmt(c.rr)} [{style.fmt(c.rr_lo)}; {style.fmt(c.rr_hi)}]"
          f"   {pp(c.true_rd)} / {style.fmt(c.true_rr)} / {style.fmt(c.true_or)}")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 4.2), sharey=True)
order = ["новички", "постоянные", "iOS", "Android", "Веб"]
ypos = [0, 1, 2.6, 3.6, 4.6]
for ax, (key, lo, hi, scale, overall, lab) in zip(axes, [
        ("rd", "rd_lo", "rd_hi", 100, tab.loc["все", "rd"], "разность рисков, п.п."),
        ("rr", "rr_lo", "rr_hi", 1, tab.loc["все", "rr"], "отношение рисков")]):
    for yp, nm in zip(ypos, order):
        c = tab.loc[nm]
        col = style.C1 if nm in ("новички", "постоянные") else style.C3
        ax.plot([scale * c[lo], scale * c[hi]], [yp, yp], color=col, lw=2.5)
        ax.plot(scale * c[key], yp, "o", color=col, markersize=7)
        txt = pp(c[key], 1) if key == "rd" else style.fmt(c[key])
        style.label(ax, scale * c[key], yp - 0.28, txt, ha="center", va="bottom")
    ax.axvline(scale * overall, color=style.GREY, lw=1.2, ls="--")
    ax.set_xlabel(lab)
    if key == "rr":
        ax.axvline(1, color=style.INK2, lw=0.8)
ax0, ax1 = axes
ax0.set_yticks(ypos, order)
ax0.set_ylim(5.1, -0.7)
ax0.set_xlim(0, 4.5)
ax1.set_xlim(0.95, 2.0)
style.label(ax0, 100 * tab.loc["все", "rd"] + 0.05, 1.8, "в среднем", color=style.INK2, ha="left")
style.label(ax1, tab.loc["все", "rr"] + 0.01, 1.8, "в среднем", color=style.INK2, ha="left")
ax0.set_title("Шкала разностей", fontsize=11)
ax1.set_title("Шкала отношений", fontsize=11)
fig.suptitle("Эффект промокода на бронь отеля в подгруппах", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"Синтетический A/B-тест: n = {N:,}".replace(",", " ") + ", seed 6 и 61; 95%-е интервалы. "
           "Синий — сегменты, бирюзовый — платформы; пунктир — эффект на всех.")
style.save(fig, IMG / "c6_strata.png")

# %% [markdown]
# По сегментам картина одна на обеих шкалах: новичкам промокод помогает сильнее. По платформам —
# нет: на шкале разностей эффект на iOS заметно больше, чем в вебе, а на шкале отношений почти
# одинаков. Причина в базовом уровне: та же «сила» промокода даёт больше дополнительных броней
# там, где броней и так больше. Поэтому вопрос «есть ли модификация эффекта платформой?» без
# указания шкалы не имеет ответа.
#
# ## 2. Средний эффект зависит от состава аудитории
#
# Средний эффект — это взвешенная сумма эффектов в сегментах. Если промокод запускают на
# аудиторию с другим составом (например, трафик нового партнёра, где 85% новичков), средний эффект
# будет другим. Стандартизуем: умножим эффекты в сегментах на доли сегментов в новой аудитории.

# %%
share_new_ours = 1 - reg.mean()
rd_new, rd_reg = tab.loc["новички", "rd"], tab.loc["постоянные", "rd"]
for label, s_new in [("наша аудитория", share_new_ours), ("трафик партнёра", 0.85)]:
    print(f"{label:<16} новичков {style.pct(s_new, 0)} → средний эффект {pp(s_new * rd_new + (1 - s_new) * rd_reg)} п.п.")

# %% [markdown]
# ## 3. Кому давать промокод: эффект в деньгах
#
# Маржа «Чемодана» с брони отеля — 3 000 ₽, промокод стоит 700 ₽ с **каждой** брони, в которой его
# применили, в том числе с тех, что случились бы и без него. Дополнительная прибыль на одного
# пользователя, которому дали промокод:
#
# прибыль = 3 000 · P(бронь | промо) − 700 · P(бронь | промо) − 3 000 · P(бронь | без промо).

# %%
MARGIN, PROMO = 3000, 700


def profit_per_user(c):
    est = (MARGIN - PROMO) * c["p1"] - MARGIN * c["p0"]
    se = np.sqrt((MARGIN - PROMO) ** 2 * c["p1"] * (1 - c["p1"]) / (c["n"] / 2)
                 + MARGIN ** 2 * c["p0"] * (1 - c["p0"]) / (c["n"] / 2))
    return est, est - 1.96 * se, est + 1.96 * se


prof = {nm: profit_per_user(tab.loc[nm]) for nm in ["новички", "постоянные", "все"]}
for nm, (e, lo, hi) in prof.items():
    print(f"Прибыль на пользователя, {nm:<10}: {style.fmt(e, 1)} ₽ [{style.fmt(lo, 1)}; {style.fmt(hi, 1)}]")

n_new, n_reg = (reg == 0).sum(), (reg == 1).sum()
per100k = 100_000 / N
policies = {
    "никому": 0.0,
    "всем": (prof["новички"][0] * n_new + prof["постоянные"][0] * n_reg) * per100k,
    "только новичкам": prof["новички"][0] * n_new * per100k,
}
for nm, v in policies.items():
    print(f"Политика «{nm}»: {style.fmt(v / 1000, 0)} тыс. ₽ на 100 000 пользователей")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 3.9), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]
for i, nm in enumerate(["новички", "постоянные"]):
    e, lo, hi = prof[nm]
    ax.bar(i, e, width=0.55, color=style.C1 if e > 0 else style.C2)
    ax.plot([i, i], [lo, hi], color=style.INK, lw=1.2)
    style.label(ax, i + 0.32, e, f"{style.fmt(e, 0)} ₽", ha="left")
ax.axhline(0, color=style.INK2, lw=0.8)
ax.set_xticks([0, 1], ["новички", "постоянные"])
ax.set_xlim(-0.6, 1.9)
ax.set_ylabel("доп. прибыль на пользователя, ₽")
ax.set_title("Эффект в деньгах по сегментам", fontsize=11)
ax = axes[1]
names = list(policies)
vals = [policies[k] / 1000 for k in names]
ax.barh(range(3), vals, color=[style.GREY, style.C2 if vals[1] < 0 else style.C1, style.C1], height=0.55)
off = 0.04 * max(abs(min(vals)), max(vals))
for i, v in enumerate(vals):
    style.label(ax, v + (off if v >= 0 else -off), i, f"{style.fmt(v, 0)} тыс. ₽", ha="left" if v >= 0 else "right")
ax.axvline(0, color=style.INK2, lw=0.8)
ax.set_yticks(range(3), names)
ax.invert_yaxis()
lim = max(abs(min(vals)), max(vals)) * 1.9
ax.set_xlim(-lim, lim)
ax.set_xlabel("доп. прибыль на 100 000 пользователей, тыс. ₽")
ax.set_title("Три политики раздачи промокода", fontsize=11)
fig.suptitle("Промокод «−700 ₽ на отель» в деньгах", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Маржа с брони 3 000 ₽, промокод 700 ₽ с каждой брони, где применён. Синтетический A/B-тест, "
           "95%-е интервалы; доли сегментов — как в нашей аудитории.")
style.save(fig, IMG / "c6_policy.png")

# %% [markdown]
# Средний эффект промокода положительный, но в деньгах «всем» хуже, чем «только новичкам»:
# постоянные бронируют и так, и промокод для них — чистая скидка. Решение принимают не по
# среднему эффекту и не по шкале отношений, а по **абсолютному** эффекту в деньгах в каждой
# группе, которой мы можем дать или не дать промокод.
#
# ## 4. Шестьдесят срезов: сколько «открытий» даёт шум
#
# Соблазн — нарезать тест на города × платформы × сегменты и искать, где промокод «особенно
# хорош» или «вредит». Истинный эффект в каждой ячейке мы знаем (он зависит от сегмента и
# базового уровня, но везде положителен). Посмотрим, что показывают оценки.

# %%
city = users["city"].to_numpy()
cells = []
for c_ in CITIES:
    for p_ in PLATFORMS:
        for s_, s_name in [(0, "новички"), (1, "постоянные")]:
            m = (city == c_) & (plat == p_) & (reg == s_)
            cc = contrast(y[m], a[m])
            z = cc["rd"] / cc["se_rd"]
            cells.append(dict(cell=f"{c_}, {p_}, {s_name}", seg=s_, n=m.sum(), rd=cc["rd"], lo=cc["rd_lo"],
                              hi=cc["rd_hi"], p=2 * stats.norm.sf(abs(z)),
                              true=(p1_true[m] - p0_true[m]).mean()))
cells = pd.DataFrame(cells).sort_values("rd").reset_index(drop=True)
print(f"Ячеек: {len(cells)}, размер от {cells.n.min()} до {cells.n.max()}, медиана {int(cells.n.median())}")
print(f"Оценка < 0, хотя истина везде > 0: {(cells.rd < 0).sum()} ячеек")
print(f"Значимы на 5% (без поправки): {(cells.p < 0.05).sum()}; после поправки Бонферрони: {(cells.p < 0.05 / len(cells)).sum()}")
best, worst = cells.iloc[-1], cells.iloc[0]
print(f"Лучшая ячейка: {best.cell} — оценка {pp(best.rd, 1)} п.п., истина {pp(best.true, 1)} п.п., n = {best.n}")
print(f"Худшая ячейка: {worst.cell} — оценка {pp(worst.rd, 1)} п.п., истина {pp(worst.true, 1)} п.п., n = {worst.n}")
top5 = cells.tail(5)
print(f"Пять лучших ячеек: средняя оценка {pp(top5.rd.mean(), 1)} п.п., средняя истина {pp(top5.true.mean(), 1)} п.п.")

# %%
fig, ax = style.figure(size=(9, 4.6))
xs = np.arange(len(cells))
for s_, col in [(0, style.C1), (1, style.C2)]:
    m = cells.seg == s_
    ax.vlines(xs[m], 100 * cells.lo[m], 100 * cells.hi[m], color=col, lw=1.4, alpha=0.6)
    ax.plot(xs[m], 100 * cells.rd[m], "o", color=col, markersize=4.5)
ax.plot(xs, 100 * cells.true, "_", color=style.TRUTH, markersize=9, mew=1.6)
ax.axhline(0, color=style.INK2, lw=0.8)
style.label(ax, 1, 100 * cells.hi.max() * 0.93, "новички", color=style.INK, ha="left")
ax.plot(0.3, 100 * cells.hi.max() * 0.93, "o", color=style.C1, markersize=5)
style.label(ax, 1, 100 * cells.hi.max() * 0.82, "постоянные", color=style.INK, ha="left")
ax.plot(0.3, 100 * cells.hi.max() * 0.82, "o", color=style.C2, markersize=5)
style.label(ax, 1, 100 * cells.hi.max() * 0.71, "чёрная черта — истинный эффект ячейки", color=style.INK2, ha="left")
ax.annotate(f"«лучшая» ячейка: {best.cell}\nоценка {pp(best.rd, 1)} п.п., истина {pp(best.true, 1)} п.п.",
            xy=(len(cells) - 1, 100 * best.rd), xytext=(len(cells) - 4, 100 * cells.hi.max() + 1.2),
            ha="right", va="bottom", fontsize=9, color=style.INK,
            arrowprops=dict(arrowstyle="->", color=style.INK2, lw=0.9))
ax.set_ylim(None, 100 * cells.hi.max() + 3.5)
ax.set_xticks([])
ax.set_xlabel("60 ячеек «город × платформа × сегмент», упорядочены по оценке")
ax.set_ylabel("эффект промокода, п.п.")
style.title(ax, "Оценки эффекта промокода в 60 срезах теста",
            "95%-е интервалы без поправки на множественные сравнения; n = 120 000, seed 6 и 61")
style.save(fig, IMG / "c6_slices.png")

# %% [markdown]
# Ячеек с отрицательной оценкой хватает, хотя промокод нигде не вредит. «Лучшая» ячейка обещает
# эффект в разы больше настоящего — это проклятие победителя: выбирая максимум из шумных оценок,
# мы выбираем и максимум шума. Правила: решать на уровне заранее заданных, крупных и осмысленных
# групп (сегмент, а не «Самара, веб, постоянные»), поправлять на множественные сравнения
# (САБ 2.4), стягивать оценки малых ячеек к общему (Б8) или строить модель эффекта (Х2).
#
# ## 5. Взаимодействие: скидка и пуш
#
# Модификация эффекта — эффект **одного** воздействия различается по подгруппам, которые мы
# не назначаем (сегмент, платформа). Взаимодействие — про **два** воздействия, которыми мы
# управляем: эффект их совместного применения не равен сумме отдельных эффектов.
#
# Тест 2 × 2 на новичках: промокод (да/нет) × пуш-напоминание (да/нет), по 25 000 человек в ячейке.
# Истинные доли броней: ничего — 5,0%, только пуш — 5,6%, только промокод — 7,0%, оба — 9,5%.
# Пуш напоминает о промокоде, поэтому вместе они работают лучше суммы.

# %%
n_cell = 25_000
TRUE_P = {(0, 0): 0.050, (0, 1): 0.056, (1, 0): 0.070, (1, 1): 0.095}       # (промокод, пуш)
r5 = np.random.default_rng(66)
obs = {k: (r5.random(n_cell) < v).mean() for k, v in TRUE_P.items()}
var = {k: v * (1 - v) / n_cell for k, v in obs.items()}
for k, v in obs.items():
    print(f"промокод {k[0]}, пуш {k[1]}: доля броней {style.pct(v, 2)} (истина {style.pct(TRUE_P[k], 1)})")

rd_promo = obs[1, 0] - obs[0, 0]
rd_push = obs[0, 1] - obs[0, 0]
rd_both = obs[1, 1] - obs[0, 0]
inter_add = obs[1, 1] - obs[1, 0] - obs[0, 1] + obs[0, 0]
se_inter = np.sqrt(sum(var.values()))
inter_mult = (obs[1, 1] * obs[0, 0]) / (obs[1, 0] * obs[0, 1])
print(f"Эффект промокода без пуша {pp(rd_promo)} п.п., пуша без промокода {pp(rd_push)} п.п., обоих {pp(rd_both)} п.п.")
print(f"Взаимодействие на шкале разностей: {pp(inter_add)} п.п. [{pp(inter_add - 1.96 * se_inter)}; {pp(inter_add + 1.96 * se_inter)}]")
print(f"Взаимодействие на шкале отношений: RR(оба) / (RR(промо) · RR(пуш)) = {style.fmt(inter_mult)}")
print(f"Эффект пуша: без промокода {pp(obs[0, 1] - obs[0, 0])} п.п., с промокодом {pp(obs[1, 1] - obs[1, 0])} п.п.")
print(f"Если бы эффекты складывались, доля броней «оба» была бы {style.pct(obs[1, 0] + obs[0, 1] - obs[0, 0], 2)}")

# %%
fig, ax = style.figure(size=(7.6, 4.2))
xx = np.array([0, 1])
for pr, col, lab in [(0, style.GREY, "без промокода"), (1, style.C1, "с промокодом")]:
    ys = np.array([obs[pr, 0], obs[pr, 1]])
    err = 1.96 * np.sqrt(np.array([var[pr, 0], var[pr, 1]]))
    ax.errorbar(xx, 100 * ys, yerr=100 * err, color=col, marker="o", capsize=4, lw=2)
    style.label(ax, 1.06, 100 * ys[1], f"{lab}: {style.pct(ys[1], 1)}", ha="left")
    style.label(ax, -0.06, 100 * ys[0], style.pct(ys[0], 1), ha="right")
add_pred = obs[1, 0] + (obs[0, 1] - obs[0, 0])
ax.plot([0, 1], [100 * obs[1, 0], 100 * add_pred], color=style.C1, ls="--", lw=1.3)
style.label(ax, 1.06, 100 * add_pred, f"если бы эффекты складывались: {style.pct(add_pred, 1)}", ha="left", color=style.INK2)
ax.set_xticks([0, 1], ["без пуша", "с пушем"])
ax.set_xlim(-0.35, 2.1)
ax.set_ylim(3.5, 11)
ax.set_ylabel("доля броней за 14 дней, %")
style.title(ax, "Тест 2 × 2: промокод и пуш-напоминание",
            f"новички, по {style.fmt(n_cell, 0)} человек в ячейке; 95%-е интервалы, seed 66")
style.save(fig, IMG / "c6_interaction.png")

# %% [markdown]
# Линии не параллельны: пуш добавляет мало без промокода и заметно больше вместе с ним. На шкале
# разностей взаимодействие положительное; на шкале отношений тоже есть, но меньше по величине.
# Здесь мы вправе говорить о взаимодействии, потому что **оба** воздействия рандомизированы.
# В логах без эксперимента для этого нужна взаимозаменяемость по обоим воздействиям сразу.
#
# ## Задания
#
# 1. Поставьте эффект промокода на шкале логита одинаковым для обоих сегментов (`TAU = 0.35`).
#    Есть ли теперь модификация эффекта сегментом на шкале разностей? А на шкале отношений?
# 2. При какой цене промокода раздавать его «всем» станет выгоднее, чем «только новичкам»?
# 3. Повторите нарезку на 60 ячеек с другим seed. Совпадает ли «лучшая» ячейка? Что это говорит
#    о рекомендации «давать промокод в Самаре в вебе»?
# 4. Измените долю броней в ячейке «оба» так, чтобы на шкале разностей взаимодействия не было.
#    Есть ли тогда взаимодействие на шкале отношений?
