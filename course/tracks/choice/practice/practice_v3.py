"""Практика В3. Сколько приносит модель: рубли против правила, объём, качество, ворота проекта и проверка в бою.

Запуск из корня репозитория: python course/tracks/choice/practice/practice_v3.py
Рисунки сохраняются в course/tracks/choice/images/.
"""

# %% [markdown]
# # В3. Сколько приносит модель
#
# Гость отменил бронь накануне — номер пустует. «Чемодан» может заранее поставить такой номер в лист ожидания:
# если первый гость отменит, его место займёт второй. Но если первый всё-таки приедет, второго придётся переселять.
#
# Сейчас решает правило: «бесплатная отмена и до заезда больше месяца — ставим в лист». Команда хочет модель.
#
# В этой практике мы:
# 1. переведём ответы правила, таблицы и моделей в рубли;
# 2. найдём, при каком числе броней окупается каждая ступень;
# 3. найдём, с какого качества модель вообще начинает приносить деньги;
# 4. сравним три способа вести проекты: всё сразу, всё сразу с выключением слабых и по шагам;
# 5. посчитаем, сколько ждать ответа A/B-теста.
#
# Данные синтетические, цены условные. Настоящая вероятность отмены известна, поэтому виден и потолок.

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
IMG = ROOT / "course" / "tracks" / "choice" / "images"

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import bookings as bk
from lib import style

style.setup()
IMG.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Решение и его цена
#
# Поставили в лист ожидания, и первый гость отменил — заработали 4 000 ₽. Поставили, а он приехал — переселение
# стоит 3 000 ₽. Не поставили — ноль. Значит, ставить выгодно при вероятности отмены выше 3 000 / 7 000 ≈ 43%.

# %%
WIN, LOSE = 4000, 3000
CUT = LOSE / (WIN + LOSE)
old, new = bk.make_bookings(30_000, 1), bk.make_bookings(200_000, 2)
cancel = new.cancel.to_numpy()


def money(act):
    """Рублей на одну бронь в среднем: act — кого ставим в лист ожидания."""
    return float(np.mean(np.where(act, np.where(cancel == 1, WIN, -LOSE), 0)))


def buckets(d):
    return pd.DataFrame({"free": d.free_cancel, "far": pd.cut(d.lead, [-1, 14, 29, 59, 400], labels=False),
                         "meta": (d.channel == "метапоиск").astype(int), "bad": (d.past_cancels > 0).astype(int)})


rates = buckets(old).assign(cancel=old.cancel).groupby(["free", "far", "meta", "bad"]).cancel.mean().rename("p").reset_index()
p_table = buckets(new).merge(rates, how="left", on=["free", "far", "meta", "bad"]).p.to_numpy()


def logit_x(d):
    x = bk.matrix(d)
    x["lead"], x["price"], x["share"] = np.log1p(x["lead"]), np.log(x["price"]), d.past_cancels / np.maximum(d.past_orders, 1)
    return x


p_logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(logit_x(old), old.cancel).predict_proba(logit_x(new))[:, 1]
trees = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
p_boost = trees.fit(bk.matrix(old), old.cancel).predict_proba(bk.matrix(new))[:, 1]
rule = ((new.free_cancel == 1) & (new.lead > 30)).to_numpy()
WAYS = {"правило": rule, "таблица отмен": p_table > CUT, "логистическая регрессия": p_logit > CUT, "бустинг": p_boost > CUT, "потолок": new.p_true.to_numpy() > CUT}
print(f"отменяют {cancel.mean():.1%} броней; ставить выгодно при вероятности выше {CUT:.0%}")
gain = {k: money(v) for k, v in WAYS.items()}
for k, v in WAYS.items():
    print(f"  {k:<26} {gain[k]:6.0f} ₽ на бронь   ставит в лист {np.mean(v):.0%}   к правилу {gain[k] - gain['правило']:+.0f} ₽   расходится с правилом на {np.mean(v != rule):.0%} броней")
print(f"  ставить в лист всех       {money(np.ones(len(new), bool)):6.0f} ₽")
for name, p in [("таблица", p_table), ("регрессия", p_logit), ("бустинг", p_boost), ("потолок", new.p_true)]:
    print(f"  ROC AUC {name:<10} {roc_auc_score(cancel, p):.3f}")
print(f"  ROC AUC правило    {roc_auc_score(cancel, rule):.3f}")

fig, ax = style.figure(size=(8.0, 3.6))
pos = np.arange(5)[::-1]
ax.barh(pos, gain.values(), color=[style.GREY, style.C1, style.C1, style.C1, style.GREY_LIGHT], height=0.58)
for p, v in zip(pos, gain.values()):
    ax.text(v + 4, p, f"{style.fmt(v, 0)} ₽", va="center", color=style.INK)
ax.set_yticks(pos, gain.keys())
ax.set_xlim(0, max(gain.values()) * 1.15)
ax.set_xlabel("₽ на одну бронь в среднем")
ax.grid(axis="y", visible=False)
style.title(ax, "Лист ожидания: сколько приносит каждая ступень", "проверка на 200 000 новых броней; цены условные; «потолок» знает вероятность отмены")
style.save(fig, IMG / "v3_ladder.png")

# %% [markdown]
# ## 2. Объём решает, какая ступень нужна
#
# Правило уже работает и ничего не стоит. Каждая следующая ступень стоит денег на старте и каждый месяц.

# %%
COST = {"таблица отмен": (60_000, 5_000), "логистическая регрессия": (300_000, 30_000), "бустинг": (500_000, 50_000)}   # старт, месяц
flow = np.logspace(1.8, 5, 300)


def net(k, per_month, months=12):
    start, care = COST[k]
    return (gain[k] - gain["правило"]) * per_month * months - start - care * months


for k in COST:
    start, care = COST[k]
    print(f"  {k:<26} окупается за год с {(start + 12 * care) / 12 / (gain[k] - gain['правило']):,.0f} броней в месяц")
lines = np.array([net(k, flow) for k in COST])
best = np.where(lines.max(0) > 0, lines.argmax(0), -1)
names = ["правило", *COST]
fixed = {"правило": 0, **{k: a + 12 * b for k, (a, b) in COST.items()}}                                                 # расходы первого года
turn = [(names[best[i - 1] + 1], names[best[i] + 1]) for i in range(1, len(flow)) if best[i] != best[i - 1]]
switch = [(b, (fixed[b] - fixed[a]) / 12 / (gain[b] - gain[a])) for a, b in turn]                                       # где две прямые пересекаются
print("лучшая ступень меняется:", [(k, round(float(v))) for k, v in switch])
for v in (500, 3000, 50_000):
    print(f"  {v:>6} броней в месяц: " + "; ".join(f"{k} {net(k, v):+,.0f} ₽" for k in COST))
fig, ax = style.figure(size=(8.4, 4.6))
for k, color in zip(COST, (style.C3, style.C2, style.C1)):
    ax.plot(flow, net(k, flow) / 1e6, color=color, lw=2.3)
ax.axhline(0, color=style.INK, lw=1.6, ls="--")
ax.set_xscale("log")
ax.set_xticks([100, 1000, 10_000], ["100", "1 000", "10 000"])
ax.minorticks_off()
ax.set_xlim(70, 12_000)
ax.set_ylim(-1.5, 5)
ax.set_xlabel("броней в месяц")
ax.set_ylabel("выигрыш к правилу за первый год, млн ₽")
ax.text(72, 0.12, "оставить правило", color=style.INK, fontsize=9.5)
ax.legend(list(COST), loc="upper left")
style.title(ax, "Когда окупается следующая ступень", "за вычетом разработки и поддержки первого года; цены условные")
style.save(fig, IMG / "v3_volume.png")

# %% [markdown]
# Выше все ступени учились на 30 000 прошлых броней. У маленького сервиса такого архива нет. Что останется от выигрыша?

# %%
cells, X_new = buckets(new), bk.matrix(new)
for n in (1000, 3000, 6000):
    extra = {"таблица отмен": [], "бустинг": []}
    for s in range(6):
        few = bk.make_bookings(n, 100 + s)
        cell = buckets(few).assign(cancel=few.cancel).groupby(["free", "far", "meta", "bad"]).cancel.mean().rename("p").reset_index()
        extra["таблица отмен"].append(money(cells.merge(cell, how="left", on=["free", "far", "meta", "bad"]).p.to_numpy() > CUT) - gain["правило"])
        extra["бустинг"].append(money(trees.fit(bk.matrix(few), few.cancel).predict_proba(X_new)[:, 1] > CUT) - gain["правило"])
    print(f"  архив {n:>5} броней: к правилу " + ", ".join(f"{k} {np.mean(v):+.0f} ₽ на бронь" for k, v in extra.items()))

# %% [markdown]
# ## 3. С какого качества начинаются деньги
#
# Испортим знание о вероятности шумом разной силы и посмотрим, как связаны ROC AUC и рубли. Вероятность после
# порчи пересчитываем так, чтобы она оставалась честной: 40% значит «отменят 40 из 100».

# %%
from scipy.special import logit

r = np.random.default_rng(3)
z, points = logit(new.p_true.to_numpy()), []
noise = r.normal(size=len(z))
for s in [0, 0.3, 0.6, 1.0, 1.5, 2.2, 3.2, 5, 9, 30]:
    v = z + s * noise
    q = pd.qcut(v, 60, labels=False)
    honest = pd.Series(new.p_true.to_numpy()).groupby(q).mean().to_numpy()[q]
    points.append((roc_auc_score(cancel, v), money(honest > CUT)))
points = np.array(points)[::-1]
for a, b in points:
    print(f"  ROC AUC {a:.3f} → {b:.0f} ₽ на бронь")
match = np.interp(gain["правило"], points[:, 1], points[:, 0])
print(f"столько же, сколько нынешнее правило, приносит модель с ROC AUC {match:.2f}")
fig, ax = style.figure()
ax.plot(points[:, 0], points[:, 1], color=style.C1, lw=2.3, marker="o", ms=5)
ax.axhline(gain["правило"], color=style.GREY, lw=2.2)
ax.text(points[0, 0], gain["правило"] + 5, "нынешнее правило: бесплатная отмена и больше месяца до заезда", color=style.INK, fontsize=9.5)
ax.set_xlabel("качество упорядочивания, ROC AUC")
ax.set_ylabel("₽ на бронь")
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
style.title(ax, "Качество модели и деньги", "одна и та же вероятность, испорченная шумом разной силы, после калибровки")
style.save(fig, IMG / "v3_quality.png")

# %% [markdown]
# ## 4. Проект — это ставка
#
# Тысячи проектов: у каждого неизвестная заранее ценность в месяц. Больше половины не дают ничего. Можно
# сделать всё сразу или идти через ворота — дешёвая проба, прототип на истории, A/B-тест — и закрывать слабые.

# %%
r = np.random.default_rng(4)
P = 20_000
works = r.random(P) < 0.4
value = np.where(works, np.exp(r.normal(np.log(150_000), 0.8, P)), -np.abs(r.normal(0, 40_000, P)))     # ₽ в месяц
BUILD, CARE, LIFE = 1_200_000, 50_000, 18                                                               # всё сразу; поддержка; месяцев жизни
STAGES = [("проба: правило или таблица, неделя", 60_000, 250_000), ("прототип на истории, месяц", 240_000, 130_000), ("внедрение и A/B-тест, два месяца", 900_000, 40_000)]   # цена, ошибка оценки
all_in = -BUILD + (value - CARE) * LIFE
alive, spent = np.ones(P, bool), np.zeros(P)
print(f"из {P} проектов полезны {works.mean():.0%}, окупают всю стоимость {np.mean(all_in > 0):.0%}")
for (name, cost, err), bar in zip(STAGES, (0, 60_000, CARE)):
    spent += alive * cost
    seen = value + r.normal(0, err, P)
    alive &= seen > bar
    print(f"  {name:<38} дальше идут {alive.mean():.0%}, среди них полезных {works[alive].mean():.0%}")
gated = -spent + alive * (value - CARE) * LIFE
stop = -BUILD + np.where(value + r.normal(0, 40_000, P) > CARE, (value - CARE) * LIFE, 0)
for name, res, cash in [("всё сразу, работает до конца", all_in, np.full(P, BUILD)), ("всё сразу, но слабое выключают после A/B", stop, np.full(P, BUILD)), ("через ворота", gated, spent)]:
    print(f"  {name:<42} в среднем {res.mean():+,.0f} ₽ на проект, вложено до запуска {cash.mean():,.0f} ₽, убыточны {np.mean(res < 0):.0%}, на вложенный рубль {res.mean() / cash.mean():+.2f} ₽")
fig, ax = style.figure(size=(8.0, 3.2))
vals = [all_in.mean() / 1e3, stop.mean() / 1e3, gated.mean() / 1e3]
pos = np.arange(3)[::-1]
ax.barh(pos, vals, color=[style.GREY, style.GREY, style.C1], height=0.56)
for p, v in zip(pos, vals):
    ax.text(v + 8 if v > 0 else 8, p, f"{style.fmt(v, 0)} тыс. ₽", va="center", color=style.INK)
ax.axvline(0, color=style.INK, lw=1)
ax.set_yticks(pos, ["всё сразу, работает до конца", "всё сразу, слабое выключают", "через ворота"])
ax.set_xlabel("тыс. ₽ на один начатый проект в среднем, за полтора года")
ax.set_xlim(min(0, min(vals)) * 1.15, max(vals) * 1.3)
ax.grid(axis="y", visible=False)
style.title(ax, "Три способа вести проекты с моделями", "20 000 выдуманных проектов, полезны четыре из десяти")
style.save(fig, IMG / "v3_gates.png")

# %% [markdown]
# ## 5. Сколько ждать ответа теста
#
# Эффект модели — разница с правилом. Но на большинстве броней они решают одинаково, и такие брони только шумят.
# Считаем размер A/B-теста двумя способами: на всех бронях и только там, где решения разошлись.

# %%
def n_per_group(effect, sd, z=1.96 + 0.84):
    return 2 * (z * sd / effect) ** 2


pay = lambda act: np.where(act, np.where(cancel == 1, WIN, -LOSE), 0)
base = pay(rule)
for k in ("таблица отмен", "логистическая регрессия", "бустинг"):
    a, diff = pay(WAYS[k]), WAYS[k] != rule
    everyone = n_per_group(a.mean() - base.mean(), np.sqrt((a.var() + base.var()) / 2))
    apart = n_per_group(a[diff].mean() - base[diff].mean(), np.sqrt((a[diff].var() + base[diff].var()) / 2))
    print(f"  {k:<26} расходятся на {diff.mean():.0%}; выигрыш там {a[diff].mean() - base[diff].mean():.0f} ₽ на бронь; броней в группе: по всем {everyone:,.0f}, трафик под анализ разошедшихся {apart / diff.mean():,.0f}")
    print(f"  {'':<26} такой тест измерит выигрыш с точностью ±{1.96 / 2.8 * (a.mean() - base.mean()):.0f} ₽ на бронь; до заезда у разошедшихся броней: у половины до {np.median(new.lead[diff]):.0f} дней, у трёх четвертей до {np.quantile(new.lead[diff], 0.75):.0f}")
a, diff = pay(WAYS["бустинг"]), WAYS["бустинг"] != WAYS["логистическая регрессия"]
b = pay(WAYS["логистическая регрессия"])
print(f"  бустинг против регрессии: расходятся на {diff.mean():.1%}, выигрыш {a.mean() - b.mean():.0f} ₽ на бронь, нужно броней в группе {n_per_group(a[diff].mean() - b[diff].mean(), np.sqrt((a[diff].var() + b[diff].var()) / 2)) / diff.mean():,.0f}")

# %% [markdown]
# ## Задания
#
# 1. Поменяйте цены: переселение 9 000 ₽ вместо 3 000 ₽ (`LOSE`). Сколько теперь приносит правило и какая ступень нужна при 3 000 броней в месяц?
# 2. Поддержка бустинга подорожала до 150 000 ₽ в месяц. Как сдвинулась граница окупаемости?
# 3. В разделе 4 сделайте полезными восемь проектов из десяти. Ворота всё ещё выгоднее?
# 4. Возьмите свой проект и заполните четыре числа: сколько решений в месяц, на какой доле модель решит иначе, сколько рублей
#    стоит одно изменённое решение, сколько стоит поддержка. Окупается ли он?
