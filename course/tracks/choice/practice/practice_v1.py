"""Практика В1. Нужна ли здесь модель: среднее, медиана, таблица, правило, регрессия, бустинг, сеть.

Запуск из корня репозитория: python course/tracks/choice/practice/practice_v1.py
Рисунки сохраняются в course/tracks/choice/images/.
"""

# %% [markdown]
# # В1. Нужна ли здесь модель
#
# «Чемодан» запустил помощь с визами. Клиент спрашивает: «За сколько дней сделаете?» В команде уже спорят,
# бустинг учить или нейросеть. Выдано сорок виз.
#
# В этой практике мы:
# 1. разберёмся, что показывать, если число одно: среднее или медиану;
# 2. увидим, когда разбивка по странам помогает, а когда вредит;
# 3. пройдём всю лестницу — от одного числа до нейросети — на разном объёме данных;
# 4. измерим, сколько ошибки вообще можно убрать;
# 5. проверим на своих данных, поможет ли собрать ещё;
# 6. сравним правило «давно не покупал» с моделями.
#
# Данные синтетические, сроки придуманы. Настоящий механизм известен, поэтому виден и потолок.

# %%
import sys
import warnings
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import style

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # сеть на двадцати примерах честно жалуется
style.setup()
IMG.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Визы
#
# Срок зависит от страны, сезона (летом очередь длиннее, но не везде), первой визы, размера семьи и полноты
# документов. Поверх — случайный разброс, а несколько заявок из ста застревают надолго. Возраст клиента и номер
# менеджера не влияют ни на что, но в таблице есть: модель об этом не знает.

# %%
COUNTRY = ["Италия", "Франция", "Германия", "Испания", "Греция", "Япония", "Китай", "Индия"]
SHARE = np.array([0.22, 0.18, 0.12, 0.17, 0.11, 0.08, 0.06, 0.06])
BASE = np.array([2.6, 2.9, 3.3, 2.7, 2.3, 3.0, 3.1, 2.8])          # логарифм обычного срока
QUEUE = np.array([0.35, 0.45, 0.10, 0.60, 0.50, 0.10, 0.05, 0.30])   # добавка летом
SPREAD = 0.32


def make_visas(n, seed):
    r = np.random.default_rng(seed)
    c, month = r.choice(8, n, p=SHARE), r.integers(1, 13, n)
    first, docs = (r.random(n) < 0.45).astype(int), (r.random(n) < 0.25).astype(int)
    family = r.choice([1, 2, 3, 4], n, p=[0.35, 0.35, 0.15, 0.15])
    summer = np.isin(month, [5, 6, 7, 8]).astype(int)
    mu = BASE[c] + QUEUE[c] * summer + 0.18 * first + 0.06 * (family - 1) + docs * (0.25 + 0.25 * summer)
    p_stuck = 0.04 + 0.08 * docs
    days = np.exp(mu + r.normal(0, SPREAD, n)) * np.where(r.random(n) < p_stuck, r.uniform(2.5, 5, n), 1)
    return pd.DataFrame({"country": c, "month": month, "first": first, "family": family, "docs": docs,
                         "manager": r.integers(1, 6, n), "age": np.clip(r.normal(38, 11, n), 18, 75).round(),
                         "summer": summer, "days": np.ceil(days), "mu": mu, "p_stuck": p_stuck})


FEATURES = ["country", "month", "first", "family", "docs", "manager", "age"]
test = make_visas(10_000, 999)
y = test.days.to_numpy()


def mae(pred):
    return float(np.mean(np.abs(y - pred)))


def best_possible(d, seed=1):
    """Лучший ответ для средней ошибки в днях — настоящая медиана срока при известных полях заявки."""
    r, k = np.random.default_rng(seed), 20_000
    ordinary, slow, out = np.exp(r.normal(0, SPREAD, k)), np.exp(r.normal(0, SPREAD, k)) * r.uniform(2.5, 5, k), {}
    for p in d.p_stuck.unique():
        m = int(round(k * p))
        out[p] = np.median(np.concatenate([ordinary[m:], slow[:m]]))
    return np.ceil(np.exp(d.mu) * d.p_stuck.map(out)).to_numpy()


LIMIT = mae(best_possible(test))
print(f"10 000 новых заявок: среднее {y.mean():.1f} дня, медиана {np.median(y):.0f}, 95-й процентиль {np.quantile(y, 0.95):.0f}")
print(f"дольше среднего ждут {np.mean(y > y.mean()):.0%} клиентов")

# %% [markdown]
# ## 2. Одно число: среднее или медиана
#
# Два вопроса звучат похоже: «сколько ждать мне?» и «сколько дней работы на тысячу заявок?». Ответы разные.

# %%
grid = np.arange(8, 61)
abs_err, sq_err = np.array([np.mean(np.abs(y - g)) for g in grid]), np.array([np.sqrt(np.mean((y - g) ** 2)) for g in grid])
print(f"наименьшая средняя ошибка в днях — при ответе {grid[abs_err.argmin()]}; наименьшая квадратичная — при {grid[sq_err.argmin()]}")
print(f"ошибка для клиента: показать среднее {mae(y.mean()):.1f} дня, показать медиану {mae(np.median(y)):.1f}")
print(f"на 1 000 заявок нужно {1000 * y.mean():,.0f} дней; по медиане получится {1000 * np.median(y):,.0f} — меньше на {1 - np.median(y) / y.mean():.0%}")

one = np.sort(make_visas(20, 33).days.to_numpy())
bad = np.append(one[:-1], 120)
print(f"20 виз: среднее {one.mean():.1f}, медиана {np.median(one):.1f}, самая долгая {one[-1]:.0f}; самая долгая застряла на 120 дней: среднее {bad.mean():.1f}, медиана {np.median(bad):.1f}")

fig, ax = style.figure()
ax.hist(np.minimum(y, 100), bins=np.arange(4, 104, 4), color=style.C1, edgecolor="white", linewidth=1.0, weights=np.ones(len(y)) / len(y))
top = ax.get_ylim()[1]
ax.set_ylim(0, top * 1.18)
ax.axvline(np.median(y), color=style.INK, lw=1.6)
ax.axvline(y.mean(), color=style.INK, lw=1.6, ls="--")
ax.text(np.median(y) - 1, top * 1.1, f"медиана {np.median(y):.0f}: ждёт\nобычный клиент", ha="right", va="center", color=style.INK, fontsize=9.5)
ax.text(y.mean() + 1, top * 1.1, f"среднее {style.fmt(y.mean(), 0)}: сколько дней работы\nв среднем на заявку", ha="left", va="center", color=style.INK, fontsize=9.5)
ax.set_xlabel("срок, дней (последний столбец — 96 и больше)")
ax.set_yticks(np.arange(0, 0.16, 0.05))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylabel("доля заявок")
style.title(ax, "Срок оформления визы: два разных «обычно»", "10 000 синтетических заявок")
style.save(fig, IMG / "v1_mean_median.png")

# %% [markdown]
# ## 3. Лестница
#
# Семь ступеней, от одного числа до нейросети. Каждую учим на 20, 40, … 30 000 заявок и проверяем на одних
# и тех же 10 000 новых. Модели предсказывают логарифм срока: так одна застрявшая заявка меньше портит всё остальное.


# %%
def dummies(d):
    c = pd.get_dummies(d.country, dtype=float).reindex(columns=range(8), fill_value=0.0)
    m = pd.get_dummies(d.month, dtype=float).reindex(columns=range(1, 13), fill_value=0.0)
    return np.column_stack([c, m, d[["first", "family", "docs", "manager", "age"]].to_numpy(float)])


X_TEST = dummies(test)


def table(d, keys, new):
    """Медиана по ячейкам таблицы; нет ячейки — берём страну, нет страны — общую медиану."""
    by_country = new.country.map(d.groupby("country").days.median()).fillna(d.days.median())
    if keys == ["country"]:
        return by_country.to_numpy()
    cells = d.groupby(keys).days.median().rename("m").reset_index()
    return new[keys].merge(cells, on=keys, how="left").m.fillna(by_country.reset_index(drop=True)).to_numpy()


def line(d, X_new):
    target = np.log(d.days.to_numpy())
    m = Ridge(alpha=1.0).fit(dummies(d), target)
    return np.exp(m.predict(X_new) + np.median(target - m.predict(dummies(d))))


def boosting(d, new):
    m = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.06, max_iter=100 if len(d) < 3000 else 300,
                                      max_leaf_nodes=12, min_samples_leaf=int(np.clip(len(d) // 10, 5, 20)), l2_regularization=1.0, early_stopping=False, random_state=0)
    return np.exp(m.fit(d[FEATURES], np.log(d.days)).predict(new[FEATURES]))


def network(d, X_new, seed):
    target = np.log(d.days.to_numpy())
    m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=0.01, max_iter=200 if len(d) < 1000 else 60,
                                                     early_stopping=len(d) >= 200, random_state=seed)).fit(dummies(d), target)
    return np.exp(m.predict(X_new) + np.median(target - m.predict(dummies(d))))


SIZES = [20, 40, 80, 150, 300, 1000, 3000, 10_000, 30_000]
HEAVY = [0, 16, 12, 10, 8, 4, 3, 2, 1]                     # сколько раз повторяем долгие модели; остальное — по 24
rows = []
for n, heavy in zip(SIZES, HEAVY):
    for s in range(24):
        d = make_visas(n, 1000 * n + s)
        e = {"среднее": mae(d.days.mean()), "медиана": mae(d.days.median()), "по странам": mae(table(d, ["country"], test)),
             "страна × лето × документы": mae(table(d, ["country", "summer", "docs"], test)), "регрессия": mae(line(d, X_TEST))}
        if s < heavy:
            e["бустинг"] = mae(boosting(d, test))
        if n <= 10_000 and s < min(4, max(heavy, 4 * (n == 20))):
            e["нейросеть"] = mae(network(d, X_TEST, s))
        rows.append({"n": n, **e})
ladder = pd.DataFrame(rows)
curve = ladder.groupby("n").mean()
for k in ("бустинг", "нейросеть"):    # их учим реже, поэтому берём разницу с регрессией на тех же архивах и прибавляем к её среднему
    curve[k] = curve["регрессия"] + (ladder[k] - ladder["регрессия"]).groupby(ladder.n).mean()
print(curve.round(1).to_string())
print(f"предел — ошибка того, кто знает механизм: {LIMIT:.1f} дня")
both = ladder.dropna(subset=["бустинг"]).assign(gap=lambda t: t["бустинг"] - t["регрессия"]).groupby("n").gap.agg(["mean", "std", "size"])
print("бустинг минус регрессия на одних и тех же архивах, дней:", {int(n): f"{m:+.2f} ± {1.96 * sd / k ** 0.5:.2f}" for n, m, sd, k in both.itertuples() if k > 2})

# %%
fig, axes = style.figure(1, 2, size=(10.5, 4.7), sharey=True)
names = [("Без обучения: число и таблицы", [("среднее", style.C2), ("по странам", style.C3), ("страна × лето × документы", style.C1)]),
         ("Модели", [("нейросеть", style.C2), ("регрессия", style.C3), ("бустинг", style.C1)])]
for ax, (head, series) in zip(axes, names):
    ax.plot(curve.index, curve["медиана"], color=style.GREY, lw=2.4)
    ax.axhline(LIMIT, color=style.TRUTH, ls="--", lw=1.4)
    for name, color in series:
        ax.plot(curve.index, curve[name], color=color, lw=2.2, marker="o", ms=5)
    ax.set_xscale("log")
    ax.set_xticks([20, 100, 1000, 10_000], ["20", "100", "1 000", "10 000"])
    ax.minorticks_off()
    ax.set_ylim(10, 20)
    ax.set_xlabel("заявок в архиве")
    ax.set_title(head, loc="left", fontsize=11)
axes[0].set_ylabel("средняя ошибка на новых заявках, дней")
for ax, words in zip(axes, [[(14.35, "одна медиана на всех"), (15.95, "среднее"), (13.2, "медиана по странам"), (11.75, "страна × лето × документы")], [(14.35, "одна медиана на всех")]]):
    for level, word in words:
        ax.text(30_000, level, word, ha="right", color=style.INK, fontsize=9.5)
axes[0].text(20, 10.15, "предел: точнее не бывает", color=style.INK, fontsize=9.5)
axes[1].text(420, 15.5, "нейросеть", color=style.INK, fontsize=9.5)
axes[1].text(30_000, 11.45, "регрессия", ha="right", color=style.INK, fontsize=9.5)
axes[1].text(38, 13.3, "бустинг", ha="right", color=style.INK, fontsize=9.5)
fig.suptitle("Ошибка срока в зависимости от числа заявок в архиве", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.save(fig, IMG / "v1_ladder.png")

# %% [markdown]
# ## 4. Сколько вообще можно выиграть
#
# Ошибка одной медианы делится на две части: ту, что убирают сведения о заявке, и ту, что не уберёт никто.

# %%
start = curve["медиана"].iloc[-1]
gain = start - LIMIT
print(f"ошибка одной медианы {start:.1f} дня: можно убрать {gain:.1f}, нельзя — {LIMIT:.1f} ({LIMIT / start:.0%})")
steps = [("медиана по странам", "по странам", 1000), ("страна × лето × документы", "страна × лето × документы", 1000),
         ("регрессия", "регрессия", 1000), ("бустинг", "бустинг", 1000), ("бустинг", "бустинг", 30_000)]
got = [(f"{label}, {style.fmt(n, 0)} заявок", (start - curve.loc[n, col]) / gain) for label, col, n in steps]
for label, g in got:
    print(f"  {label:<42} {g:.0%} возможного выигрыша")
fig, ax = style.figure(size=(8.0, 3.7))
pos = np.arange(len(got))[::-1]
ax.barh(pos, [1] * len(got), color=style.GREY_LIGHT, height=0.56)
ax.barh(pos, [g for _, g in got], color=style.C1, height=0.56)
for p, (_, g) in zip(pos, got):
    ax.text(g - 0.015, p, style.pct(g), ha="right", va="center", color="white", fontweight="bold")
ax.set_yticks(pos, [k for k, _ in got])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("доля выигрыша, который доступен хоть кому-то")
ax.grid(axis="y", visible=False)
style.title(ax, "Какую часть возможного выигрыша берёт каждая ступень", f"0% — одна медиана на всех, 100% — ошибка знающего механизм ({style.fmt(LIMIT, 1)} дня)")
style.save(fig, IMG / "v1_gain.png")

# %% [markdown]
# ## 5. Поможет ли собрать ещё данных
#
# В жизни предел не виден. Зато можно прикинуть наклон: учимся на четверти архива, на половине, на всём
# и смотрим, падает ли ещё ошибка. Считаем на отложенных частях своего же архива.


# %%
def own_curve(d, shares=(0.25, 0.5, 1.0), folds=5, repeats=4, seed=0):
    """Ошибка на отложенных заявках при обучении на части архива. Проверочная часть одна и та же."""
    r, res = np.random.default_rng(seed), {q: {"медиана": [], "регрессия": [], "бустинг": []} for q in shares}
    for _ in range(repeats):
        fold = r.permutation(len(d)) % folds
        for k in range(folds):
            tr, te = d[fold != k], d[fold == k]
            for q in shares:
                part, t = tr.iloc[r.permutation(len(tr))[: int(q * len(tr))]], te.days.to_numpy()
                res[q]["медиана"].append(np.abs(t - part.days.median()).mean())
                res[q]["регрессия"].append(np.abs(t - line(part, dummies(te))).mean())
                res[q]["бустинг"].append(np.abs(t - boosting(part, te)).mean())
    return pd.DataFrame({int(q * len(d) * (1 - 1 / folds)): {m: np.mean(v) for m, v in a.items()} for q, a in res.items()}).T


for size in (300, 6000):
    print(f"архив {size} заявок, обучение на части:")
    print(own_curve(make_visas(size, 77), repeats=3 if size < 1000 else 1).round(1).to_string())

# %% [markdown]
# ## 6. Правило против модели: кто ещё вернётся
#
# Другая задача. По истории покупок надо решить, активен ли клиент: купит ли он в ближайшие полгода. Менеджер
# говорит просто: «не покупал дольше стольких-то недель — ушёл». Модель смотрит на число покупок, паузу,
# стаж и привычный ритм. Каждый клиент покупает со своей частотой и однажды уходит насовсем.


# %%
def make_clients(want, seed, horizon=26):
    r = np.random.default_rng(seed)
    n = int(want * 1.5) + 20                                                 # с запасом: тех, кто ни разу не купил, отбросим
    rate, leave = r.gamma(1.3, 1 / 12, n), r.gamma(0.8, 1 / 55, n)          # покупок в неделю; скорость ухода
    age, life = r.uniform(26, 104, n), r.exponential(1 / leave)
    count, last, future = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        t = r.exponential(1 / rate[i])
        while t < min(life[i], age[i] + horizon):
            if t <= age[i]:
                count[i] += 1
                last[i] = t
            else:
                future[i] += 1
            t += r.exponential(1 / rate[i])
    d = pd.DataFrame({"orders": count, "pause": age - last, "age": age, "rhythm": last / np.maximum(count, 1)})
    d["ratio"], d["back"] = d.pause / np.maximum(d.rhythm, 1), future > 0
    return d[d.orders > 0].head(want).reset_index(drop=True)


CF = ["orders", "pause", "age", "rhythm", "ratio"]
people = make_clients(12_000, 5)
back = people.back.to_numpy()


def best_rule(d):
    weeks = np.arange(2, 100)
    return weeks[np.argmax([np.mean((d.pause <= w) == d.back) for w in weeks])]


rows = []
for n, reps in [(100, 24), (300, 16), (1000, 8), (5000, 4)]:
    for s in range(reps):
        d = make_clients(n, 1000 + n + s)
        w = best_rule(d)
        logit = make_pipeline(StandardScaler(), LogisticRegression()).fit(np.log1p(d[CF]), d.back)
        trees = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.06, max_leaf_nodes=8, min_samples_leaf=int(np.clip(n // 10, 5, 20))).fit(d[CF], d.back)
        rows.append({"n": n, "порог, недель": w, "правило": np.mean((people.pause <= w) == back),
                     "логистическая регрессия": np.mean(logit.predict(np.log1p(people[CF])) == back), "бустинг": np.mean(trees.predict(people[CF]) == back)})
duel = pd.DataFrame(rows).groupby("n").mean()
print(f"вернутся {back.mean():.0%} клиентов; если всем говорить «ушёл», верно {1 - back.mean():.0%}")
print(duel.round(3).to_string())

fig, ax = style.figure()
for name, color in [("правило", style.C2), ("логистическая регрессия", style.C1), ("бустинг", style.C3)]:
    ax.plot(duel.index, duel[name], color=color, lw=2.2, marker="o", ms=6)
ax.set_xscale("log")
ax.set_xticks(duel.index, [style.fmt(v, 0) for v in duel.index])
ax.minorticks_off()
ax.set_ylim(0.73, 0.81)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("клиентов с известной судьбой")
ax.set_ylabel("верных ответов")
ax.text(1000, 0.7925, "логистическая регрессия", ha="center", color=style.INK, fontsize=9.5)
ax.text(5000, 0.7795, "правило «не покупал\nдольше N недель»", ha="right", va="top", color=style.INK, fontsize=9.5)
ax.text(330, 0.7625, "бустинг", color=style.INK, fontsize=9.5)
style.title(ax, "Кто ещё купит: правило из одного числа и две модели", "проверка на 12 000 других клиентов, среднее по повторам; ось начинается с 73%")
style.save(fig, IMG / "v1_rule.png")

# %% [markdown]
# ## 7. То же самое в большом соревновании
#
# Числа опубликованы организаторами M5 (Makridakis и др., 2022): прогноз продаж Walmart, 5 507 команд.

# %%
m5 = [("обошли «завтра как сегодня»", 0.484), ("обошли «как неделю назад»", 0.358), ("обошли лучшее простое сглаживание", 0.075)]
fig, ax = style.figure(size=(8.0, 2.9))
pos = np.arange(3)[::-1]
ax.barh(pos, [v for _, v in m5], color=style.C1, height=0.56)
for p, (_, v) in zip(pos, m5):
    ax.text(v + 0.01, p, style.pct(v, 1), va="center", color=style.INK)
ax.set_yticks(pos, [k for k, _ in m5])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="y", visible=False)
style.title(ax, "Соревнование M5: какая доля команд обошла простой прогноз", "данные из статьи организаторов, не симуляция")
style.save(fig, IMG / "v1_m5.png")

# %% [markdown]
# ## Задания
#
# 1. Сделайте страны одинаковыми (`BASE` — все 2,8, `QUEUE` — все 0,3) и повторите лестницу. С какого объёма
#    таблица по странам теперь обходит одну медиану?
# 2. Увеличьте `SPREAD` до 0,7. Сколько дней теперь можно выиграть и на каком объёме регрессия заметно лучше медианы?
# 3. Замените медиану по странам на медиану, подтянутую к общей: вес страны n / (n + 10). Поможет ли это на 40 и 80 заявках?
# 4. В задаче про клиентов поставьте всем одинаковую частоту покупок: `rate = np.full(n, 1 / 9)`. Кто теперь выигрывает
#    и насколько? Почему?
