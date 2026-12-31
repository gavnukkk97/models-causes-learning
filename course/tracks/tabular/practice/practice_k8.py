"""Практика К8. Прогноз ряда: базовые прогнозы, проверка по времени, тренд, интервал, план смен.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k8.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К8. Прогноз ряда: сколько броней будет через месяц
#
# Поддержка «Чемодана» составляет график смен на четыре недели вперёд. Ей нужно число броней на каждый
# день. В таблице клиентов строки можно перемешать, а здесь нельзя: завтрашний день зависит от вчерашнего,
# и в момент прогноза завтрашнего дня ещё нет.
#
# В этой практике мы:
# 1. создадим ряд, механизм которого знаем: рост, неделя, год, праздники, акции, случайность;
# 2. посчитаем базовые прогнозы, которые не требуют модели;
# 3. проверим их так, как они будут работать: стоя в прошлом и глядя вперёд;
# 4. увидим, как перемешанная кросс-валидация и «вчерашнее значение» завышают качество;
# 5. поймём, почему бустинг не видит роста, и исправим это;
# 6. построим интервал из прошлых ошибок и проверим его, в том числе на переломе;
# 7. выберем, сколько людей ставить в смену, если нехватка дороже простоя.
#
# Данные синтетические.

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
IMG = ROOT / "course" / "tracks" / "tabular" / "images"

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from lib import style

style.setup()
warnings.filterwarnings("ignore", module="statsmodels")

# %% [markdown]
# ## 1. Ряд с известным устройством
#
# Число броней в день — произведение нескольких причин. Праздники и акции известны заранее: календарь
# есть у всех, план акций — у маркетинга. Медленные случайные колебания (погода, новости, конкуренты)
# никто заранее не знает.

# %%
H = 28                                                      # горизонт: четыре недели
WEEK = np.array([0.08, 0.10, 0.06, 0.02, -0.05, -0.15, -0.06])   # понедельник … воскресенье
HOLIDAYS = ["01-01", "01-02", "01-03", "01-04", "01-05", "01-06", "01-07", "01-08", "02-23", "03-08", "05-01", "05-02", "05-09", "06-12", "11-04", "12-31"]


def make_series(seed=8, shock=None):
    """Дневные брони за 2022–2025 годы. shock = (дата, множитель) — внезапный перелом."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"date": pd.date_range("2022-01-01", "2025-12-31")})
    n, t, doy = len(d), np.arange(len(d)), d["date"].dt.day_of_year.to_numpy()
    d["holiday"] = d["date"].dt.strftime("%m-%d").isin(HOLIDAYS).astype(int)
    d["promo"], d["after"] = 0, 0                           # акция — три дня, потом четыре дня затишья
    boost = np.zeros(n)
    for start in range(20, n - 7, 35):
        s = start + r.integers(0, 14)
        d.loc[s:s + 2, "promo"], d.loc[s + 3:s + 6, "after"] = 1, 1
        boost[s:s + 3], boost[s + 3:s + 7] = r.uniform(0.25, 0.45), -0.08
    slow = np.zeros(n)                                      # медленные колебания: сегодня похоже на вчера
    for i in range(1, n):
        slow[i] = 0.75 * slow[i - 1] + r.normal(0, 0.05)
    year = 0.22 * np.cos(2 * np.pi * (doy - 170) / 365.25)
    known = np.log(400) + 0.20 * t / 365.25 + WEEK[d["date"].dt.day_of_week] + year - 0.25 * d["holiday"] + boost
    if shock:
        known = known + np.log(shock[1]) * (d["date"] >= shock[0])
    d["mean"] = np.exp(known)                               # то, что можно было бы предсказать, зная устройство ряда
    d["y"] = r.poisson(np.exp(known + slow))
    return d


data = make_series()
y = data["y"].to_numpy().astype(float)
print(f"дней {len(data)}; в среднем за 2022 год {y[:365].mean():.0f} броней в день, за 2025 — {y[-365:].mean():.0f}; акций {int(data['promo'].sum() / 3)}")
by_dow = data[data["date"].dt.year == 2025].groupby(data["date"].dt.day_of_week)["y"].mean()
print("2025, средние по дням недели:", " ".join(f"{v:.0f}" for v in by_dow))

# %%
fig, axes = style.figure(2, 1, size=(9.6, 6.4))
ax = axes[0]
ax.plot(data["date"], y, color=style.GREY, lw=0.8)
ax.plot(data["date"], data["y"].rolling(28, center=True).mean(), color=style.C1, lw=2.4)
ax.set_ylabel("броней в день")
ax.set_ylim(0)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator())
style.title(ax, "Брони за четыре года", "серый — дни, синий — среднее за 28 дней")
ax = axes[1]
z = data.iloc[-126:-56]
ax.plot(z["date"], z["y"], color=style.INK2, lw=1.4)
for flag, col, lab in [("promo", style.C2, "акция"), ("holiday", style.C3, "праздник")]:
    q = z[z[flag] == 1]
    ax.plot(q["date"], q["y"], "o", color=col, ms=7, label=lab)
sat = z[z["date"].dt.day_of_week == 5]
ax.plot(sat["date"], sat["y"], "o", color=style.C1, ms=6, label="суббота")
ax.set_ylabel("броней в день")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
ax.legend(loc="upper left", ncols=3)
ax.set_ylim(0, z["y"].max() * 1.22)
style.title(ax, "Десять недель крупно", "август — ноябрь 2025")
style.save(fig, IMG / "k8_series.png")

# %% [markdown]
# ## 2. Прогнозы без модели
#
# Любая модель должна обыграть то, что можно посчитать в таблице за минуту. Функция прогноза получает ряд
# только до дня `o` включительно и возвращает 28 чисел.


# %%
def last_value(y, o):
    return np.repeat(y[o], H)


def week_ago(y, o):
    """Как в тот же день последней известной недели."""
    return np.tile(y[o - 6:o + 1], 4)


def four_weeks(y, o):
    """Среднее четырёх последних таких же дней недели."""
    return np.tile(y[o - 27:o + 1].reshape(4, 7).mean(0), 4)


def year_ago(y, o):
    """Год назад в тот же день недели, с поправкой на рост уровня."""
    i = np.arange(o + 1, o + 1 + H) - 364
    return y[i] * y[o - 27:o + 1].mean() / y[o - 364 - 27:o - 364 + 1].mean()


DOW, HOL, PRO, AFT = data["date"].dt.day_of_week.to_numpy(), data["holiday"].to_numpy(), data["promo"].to_numpy(), data["after"].to_numpy()
PLAIN = (HOL + PRO + AFT) == 0                               # обычные дни: без праздников, акций и затишья после них


def typical(y, o):
    """Обычный понедельник, вторник, … — среднее четырёх последних обычных таких же дней."""
    i = np.arange(o - 69, o + 1)
    i = i[PLAIN[i]]
    return np.array([y[i[DOW[i] == w][-4:]].mean() for w in range(7)])


def with_calendar(y, o):
    """Обычный такой же день, умноженный на средний эффект праздника, акции или затишья в прошлом."""
    f = typical(y, o)[DOW[o + 1:o + 1 + H]]
    for flag in (HOL, PRO, AFT):
        days = [d for d in range(100, o + 1) if flag[d]]
        f = f * np.where(flag[o + 1:o + 1 + H], np.exp(np.mean([np.log(y[d] / typical(y, d - 1)[DOW[d]]) for d in days])), 1)
    return f


def smoothing(y, o):
    """Экспоненциальное сглаживание: уровень, затухающий тренд, неделя. Учится на последних двух годах."""
    m = ExponentialSmoothing(np.log(y[max(0, o - 729):o + 1]), trend="add", damped_trend=True, seasonal="add", seasonal_periods=7, initialization_method="estimated")
    return np.exp(m.fit().forecast(H))


# %% [markdown]
# ## 3. Проверка: встать в прошлое и посмотреть вперёд
#
# Берём 24 даты за последний год. На каждой забываем всё, что было позже, строим прогноз на 28 дней и
# сравниваем с фактом. Ошибка — WAPE: сумма промахов, делённая на сумму факта.

# %%
ORIGINS = [len(y) - 1 - H - 14 * k for k in range(24)][::-1]
wape = lambda fact, fc: np.abs(fact - fc).sum() / fact.sum()


def backtest(f, y=y, origins=ORIGINS):
    """Таблица «дата прогноза × день горизонта»."""
    return np.array([f(y, o) for o in origins])


FACT = np.array([y[o + 1:o + 1 + H] for o in ORIGINS])
forecasts = {"последнее значение": last_value, "неделю назад": week_ago, "четыре недели": four_weeks, "год назад с поправкой": year_ago, "сглаживание": smoothing, "четыре недели и календарь": with_calendar}
P = {k: backtest(f) for k, f in forecasts.items()}
ORACLE = np.array([data["mean"].to_numpy()[o + 1:o + 1 + H] for o in ORIGINS])
print(f"даты прогноза: {data['date'][ORIGINS[0]].date()} … {data['date'][ORIGINS[-1]].date()}")
for k, v in P.items():
    print(f"{k:<24} WAPE {wape(FACT, v):.3f}; неделя 1 {wape(FACT[:, :7], v[:, :7]):.3f}, неделя 4 {wape(FACT[:, 21:], v[:, 21:]):.3f}")
print(f"{'устройство ряда известно':<24} WAPE {wape(FACT, ORACLE):.3f}")

# %% [markdown]
# ## 4. Бустинг: строка — пара «дата прогноза, день горизонта»
#
# Признаки — только то, что известно в день прогноза: недавние уровни, прошлый год и календарь будущего
# дня (день недели, праздник, акция). Обучаем двумя способами: на самих бронях и на их отношении к
# обычному такому же дню.

# %%
ANGLE = 2 * np.pi * data["date"].dt.day_of_year.to_numpy() / 365.25


def rows(y, o):
    """28 строк признаков для прогноза, сделанного в день o. Внутри — ничего позже дня o, кроме календаря."""
    h = np.arange(1, H + 1)
    i = o + h
    base = typical(y, o)
    level = base.mean()
    old = y[i - 364] / y[o - 364 - 27:o - 364 + 1].mean()                      # что было год назад относительно тогдашнего уровня
    recent = y[o - 6:o + 1].mean() / y[o - 27:o + 1].mean()                    # разгоняемся или тормозим
    X = np.column_stack([h, DOW[i], HOL[i], PRO[i], AFT[i], np.sin(ANGLE[i]), np.cos(ANGLE[i]), np.full(H, recent), old, base[DOW[i]]])
    return X, base[DOW[i]]


def training(y, o, step=3):
    """Прошлые даты прогноза, у которых все 28 дней уже известны."""
    X, base, t = zip(*[(*rows(y, p), y[p + 1:p + 1 + H]) for p in range(o - H, 392, -step)])
    return np.vstack(X), np.concatenate(base), np.concatenate(t)


tree = lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=40, random_state=0)


def boost_raw(y, o):
    X, _, t = training(y, o)
    return tree().fit(X, t).predict(rows(y, o)[0])


def boost_ratio(y, o):
    X, base, t = training(y, o)
    Xn, bn = rows(y, o)
    return np.exp(tree().fit(X[:, :-1], np.log(t / base)).predict(Xn[:, :-1])) * bn


for k, f in {"бустинг на бронях": boost_raw, "бустинг на отношении": boost_ratio}.items():
    P[k] = backtest(f)
    v = P[k]
    print(f"{k:<24} WAPE {wape(FACT, v):.3f}; неделя 1 {wape(FACT[:, :7], v[:, :7]):.3f}, неделя 4 {wape(FACT[:, 21:], v[:, 21:]):.3f}; смещение {(v.sum() / FACT.sum() - 1):+.3f}")

# %% [markdown]
# Бустинг лучше таблицы в среднем. А случайно ли? Сравниваем по датам прогноза, на одних и тех же днях.
# Даты идут через две недели, а прогноз — на четыре, поэтому для интервала берём каждую вторую.

# %%
by_date = np.array([wape(a, b) - wape(a, c) for a, b, c in zip(FACT, P["четыре недели и календарь"], P["бустинг на отношении"])])
print(f"бустинг точнее таблицы с календарём на {np.sum(by_date > 0)} датах из {len(by_date)}")
for n, v in [("чётные даты", by_date[::2]), ("нечётные даты", by_date[1::2])]:
    print(f"   {n}: в среднем на {100 * v.mean():.1f} ± {100 * 2.2 * v.std(ddof=1) / np.sqrt(len(v)):.1f} п. п. (95% интервал, 12 непересекающихся окон)")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.6), width_ratios=[1, 1.15])
ax = axes[0]
for k in range(6):
    o = 60 + 14 * k
    ax.plot([0, o], [k, k], color=style.GREY, lw=7, solid_capstyle="butt")
    ax.plot([o + 1.5, o + H], [k, k], color=style.C1, lw=7, solid_capstyle="butt")
ax.set_yticks(range(6), [f"проверка {k + 1}" for k in range(6)])
ax.set_ylim(5.6, -0.6)
ax.set_xticks([])
ax.set_xlabel("время →")
ax.grid(visible=False)
style.title(ax, "Проверка вперёд по времени", "серый — что знаем, синий — 28 дней, которые прогнозируем")
ax = axes[1]
order = ["последнее значение", "сглаживание", "год назад с поправкой", "неделю назад", "четыре недели", "четыре недели и календарь", "бустинг на бронях", "бустинг на отношении"]
w = [wape(FACT, P[k]) for k in order]
ax.barh(range(len(order)), w, height=0.62, color=[style.GREY] * 6 + [style.C2, style.C1])
for i, v in enumerate(w):
    style.label(ax, v + 0.003, i, style.pct(v, 1))
ax.axvline(wape(FACT, ORACLE), color=style.TRUTH, ls="--", lw=1.4)
ax.set_yticks(range(len(order)), order)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlim(0, max(w) * 1.15)
ax.grid(axis="y", visible=False)
ax.set_xlabel("WAPE на 24 датах прогноза")
style.title(ax, "Ошибка прогноза на 28 дней", "пунктир — устройство ряда известно")
style.save(fig, IMG / "k8_backtest.png")

# %% [markdown]
# ## 5. Две утечки, которые бывают только во времени
#
# Первая: перемешать дни. Проверяемый день окружён известными соседями, и модель просто проводит линию
# между ними. Вторая: дать признаку «вчера» настоящее вчерашнее значение, хотя для прогноза на 20 дней
# вперёд вчерашний день ещё не наступил.

# %%
t = np.arange(len(y))
DAY = np.column_stack([t, DOW, HOL, PRO, AFT, np.sin(ANGLE), np.cos(ANGLE)])
start = 393
mixed = np.zeros(len(y))
for tr, te in KFold(5, shuffle=True, random_state=0).split(DAY):
    mixed[te] = tree().fit(DAY[tr], y[tr]).predict(DAY[te])
print(f"таблица дней, перемешанная кросс-валидация: WAPE {wape(y[start:], mixed[start:]):.3f}")
ahead = np.array([tree().fit(DAY[:o + 1], y[:o + 1]).predict(DAY[o + 1:o + 1 + H]) for o in ORIGINS])
print(f"та же модель, проверка вперёд: WAPE {wape(FACT, ahead):.3f}, смещение {ahead.sum() / FACT.sum() - 1:+.3f}")

LAG = np.column_stack([DOW, HOL, PRO, AFT, np.sin(ANGLE), np.cos(ANGLE), np.r_[np.nan, y[:-1]], np.r_[[np.nan] * 7, y[:-7]]])
one, chain = [], []
for o in ORIGINS:
    m = tree().fit(LAG[7:o + 1], np.log(y[7:o + 1]))
    one.append(np.exp(m.predict(LAG[o + 1:o + 1 + H])))                          # «вчера» взято из будущего
    known = list(y[:o + 1])
    for i in range(o + 1, o + 1 + H):                                             # честно: вместо «вчера» — собственный прогноз
        known.append(np.exp(m.predict(np.r_[LAG[i, :6], known[i - 1], known[i - 7]][None])[0]))
    chain.append(known[o + 1:])
one, chain = np.array(one), np.array(chain)
print(f"признак «вчера» из будущего: WAPE {wape(FACT, one):.3f}; по цепочке из собственных прогнозов: {wape(FACT, chain):.3f}, неделя 4 {wape(FACT[:, 21:], chain[:, 21:]):.3f}")

# %% [markdown]
# ## 6. Почему дерево не видит роста
#
# Прогноз дерева — среднее по листу, то есть среднее уже виденных значений. Выше прошлого максимума оно
# не поднимется. Ставим модели на июнь 2025 года и смотрим.

# %%
o = int(np.where(data["date"] == "2025-05-18")[0][0])
raw, ratio, fact = boost_raw(y, o), boost_ratio(y, o), y[o + 1:o + 1 + H]
X0, _, t0 = training(y, o)
print(f"прогноз от 18.05.2025: факт в среднем {fact.mean():.0f}, бустинг на бронях {raw.mean():.0f}, на отношении {ratio.mean():.0f}; максимум прогноза {raw.max():.0f}, максимум факта {fact.max():.0f}")
summer = [k for k, q in enumerate(ORIGINS) if data["date"][q].month in (4, 5, 6)]
for k in ("бустинг на бронях", "бустинг на отношении"):
    print(f"{k}: смещение на датах апрель — июнь {P[k][summer].sum() / FACT[summer].sum() - 1:+.3f}, на остальных {np.delete(P[k], summer, 0).sum() / np.delete(FACT, summer, 0).sum() - 1:+.3f}")

fig, ax = style.figure(size=(9.6, 4.4))
back = 56
ax.plot(data["date"][o - back + 1:o + 1], y[o - back + 1:o + 1], color=style.GREY, lw=1.6)
ax.plot(data["date"][o + 1:o + 1 + H], fact, color=style.TRUTH, ls="--", lw=1.6, label="факт")
ax.plot(data["date"][o + 1:o + 1 + H], raw, color=style.C2, label="бустинг на бронях")
ax.plot(data["date"][o + 1:o + 1 + H], ratio, color=style.C1, label="бустинг на отношении")
ax.axvline(data["date"][o], color=style.GREY, lw=1)
ax.set_ylabel("броней в день")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
ax.legend(loc="upper left")
style.title(ax, "Прогноз от 18 мая 2025 года", "серый — последние восемь недель, которые модель знает")
style.save(fig, IMG / "k8_trend.png")

# %% [markdown]
# ## 7. Интервал из прошлых ошибок
#
# Прогноз без интервала нельзя превратить в решение. Самый простой честный интервал: взять ошибки
# прошлых проверок и посмотреть, на сколько процентов факт отклонялся. Последние 12 дат — проверка, а
# ошибки берём с дат до них: сначала с 11, потом с 38.

# %%
best = P["бустинг на отношении"]
err = np.log(FACT / best)
new = slice(12, 24)
EARLY = [ORIGINS[0] - 14 * k for k in range(28, 1, -1)]                          # ещё 27 дат, конец 2023 и 2024 год
early = np.log(np.array([y[q + 1:q + 1 + H] for q in EARLY]) / backtest(boost_ratio, y, EARLY))
pools = {"11 дат": err[:11], "38 дат": np.vstack([early, err[:11]])}          # только прогнозы, чьи 28 дней уже прошли


def band(e, level=0.9):
    """Границы множителя по неделям горизонта."""
    q = [(1 - level) / 2, (1 + level) / 2]
    return np.repeat([np.quantile(e[:, 7 * k:7 * k + 7], q) for k in range(4)], 7, axis=0).T


for name, e in pools.items():
    lo, hi = band(e)
    inside = (err[new] >= lo) & (err[new] <= hi)
    print(f"ошибки с {name}: множители по неделям", "; ".join(f"{np.exp(lo[7 * k]):.2f}–{np.exp(hi[7 * k]):.2f}" for k in range(4)), f"; накрыто {inside.mean():.3f}, по датам прогноза от {inside.mean(1).min():.2f} до {inside.mean(1).max():.2f}")
seen = []
for k in range(28):                                                              # любые 11 дат подряд из этих 38: везёт не всем
    lo_, hi_ = band(pools["38 дат"][k:k + 11])
    seen.append(((err[new] >= lo_) & (err[new] <= hi_)).mean())
print(f"любые 11 дат подряд из 38: накрытие от {min(seen):.3f} до {max(seen):.3f}, в среднем {np.mean(seen):.3f}")
month = best.sum(1) / FACT.sum(1) - 1
day = np.abs(np.exp(-err) - 1)
print(f"ошибка дня: СКО {np.exp(err).std():.3f}; ошибка суммы за 28 дней: СКО {month.std():.3f}; если бы дни ошибались независимо — {np.exp(err).std() / np.sqrt(H):.3f}")

# перелом: с 1 сентября спрос падает на 30% — модель об этом не знает
ds = make_series(shock=("2025-09-01", 0.7))
ys = ds["y"].to_numpy().astype(float)
SO = list(range(int(np.where(ds["date"] == "2025-08-31")[0][0]) - 14, len(ys) - H, 14))
Fs, Ps = np.array([ys[q + 1:q + 1 + H] for q in SO]), backtest(boost_ratio, ys, SO)
es = np.log(Fs / Ps)
cov = ((es >= lo) & (es <= hi)).mean(1)
for q, c, w1, b in zip(SO, cov, Ps, Fs):
    print(f"перелом: прогноз от {ds['date'][q].date()}: накрыто {c:.2f}, WAPE {wape(b, w1):.3f}")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.4))
o = ORIGINS[15]
ax = axes[0]
d28 = data["date"][o + 1:o + 1 + H]
ax.plot(data["date"][o - 27:o + 1], y[o - 27:o + 1], color=style.GREY, lw=1.6)
ax.fill_between(d28, best[15] * np.exp(lo), best[15] * np.exp(hi), color=style.C1, alpha=0.18, lw=0)
ax.plot(d28, best[15], color=style.C1)
ax.plot(d28, FACT[15], "o", color=style.TRUTH, ms=4)
ax.set_ylabel("броней в день")
ax.set_ylim(0)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=14))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
style.title(ax, f"Прогноз от {data['date'][o]:%d.%m.%Y}", "полоса — 90% интервал, точки — факт")
ax = axes[1]
ax.bar(range(len(SO)), cov, width=0.62, color=[style.GREY] + [style.C2] * (len(SO) - 1))
for i, c in enumerate(cov):
    style.label(ax, i, c + 0.03, f"{c:.0%}", ha="center")
ax.axhline(0.9, color=style.TRUTH, ls="--", lw=1.4)
ax.set_xticks(range(len(SO)), [f"{ds['date'][q]:%d.%m}" for q in SO])
ax.set_ylim(0, 1.08)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("дата прогноза")
ax.set_ylabel("доля дней внутри интервала")
ax.grid(axis="x", visible=False)
style.title(ax, "Интервал после падения спроса на 30%", "перелом 1 сентября; пунктир — обещанные 90%")
style.save(fig, IMG / "k8_interval.png")

# %% [markdown]
# ## 8. Сколько людей ставить: прогноз и цена ошибки
#
# Один оператор ведёт обращения по 25 броням в день. Лишняя смена стоит 4 000 ₽. Нехватка человека —
# 12 000 ₽: переработка и потерянные клиенты. Ошибки стоят по-разному, поэтому планировать по середине
# прогноза невыгодно. Ошибки берём с 27 дат до 2025 года, проверяем план на 24 датах 2025-го.

# %%
OVER, UNDER, LOAD = 4000, 12000, 25


def cost(plan, fact):
    gap = plan - fact / LOAD
    return (OVER * np.maximum(gap, 0) + UNDER * np.maximum(-gap, 0)).mean()


QS = np.linspace(0.05, 0.98, 32)
qcost = [cost(best * np.exp(np.quantile(early, q)) / LOAD, FACT) for q in QS]
star = UNDER / (UNDER + OVER)
plans = {"как неделю назад": P["неделю назад"] / LOAD, "по прогнозу": best / LOAD, f"по квантилю {star:.0%}": best * np.exp(np.quantile(early, star)) / LOAD}
table, table_err = P["четыре недели и календарь"], np.log(np.array([y[q + 1:q + 1 + H] for q in EARLY]) / backtest(with_calendar, y, EARLY))
plans["по таблице с календарём"] = table / LOAD
plans[f"по таблице, квантиль {star:.0%}"] = table * np.exp(np.quantile(table_err, star)) / LOAD
for k, v in plans.items():
    print(f"план {k}: {cost(v, FACT):.0f} ₽ в день, смен в среднем {v.mean():.1f}")
print(f"самый дешёвый квантиль на проверке: {QS[int(np.argmin(qcost))]:.2f}, цена {min(qcost):.0f} ₽; прогноз как есть — это квантиль {np.mean(early < 0):.2f} прошлых ошибок; квантиль 75% прошлых ошибок — множитель {np.exp(np.quantile(early, star)):.3f}")

fig, ax = style.figure(size=(8.2, 4.2))
ax.plot(QS, qcost, color=style.C1)
ax.axvline(star, color=style.TRUTH, ls="--", lw=1.4)
style.label(ax, star - 0.012, max(qcost) * 0.93, "12 000 / (12 000 + 4 000)", ha="right")
asis = np.mean(early < 0)                                                        # какому квантилю отвечает прогноз без поправки
ax.plot([asis], [cost(best / LOAD, FACT)], "o", color=style.C2, ms=9)
style.label(ax, asis, cost(best / LOAD, FACT) - max(qcost) * 0.075, "прогноз как есть", ha="center")
ax.set_ylim(0)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
ax.set_xlabel("какой квантиль прогноза берём в план")
ax.set_ylabel("потери, ₽ в день")
style.title(ax, "Цена плана смен", "24 прогноза по 28 дней; лишняя смена 4 000 ₽, нехватка 12 000 ₽")
style.save(fig, IMG / "k8_money.png")

# %% [markdown]
# ## 9. Чем мерить ошибку
#
# MAPE — средний процент ошибки по дням. Он любит заниженные прогнозы: ошибиться вниз можно максимум на
# 100%, а вверх — на сколько угодно. На маленьких числах это заметно сильнее. Возьмём отель, где в день
# в среднем четыре брони.

# %%
r = np.random.default_rng(9)
small = 1 + r.poisson(r.gamma(1.5, 2.0, 20_000))
grid = np.arange(0.5, 12.01, 0.25)
for name, f in {"MAPE": lambda c: np.mean(np.abs(small - c) / small), "MAE": lambda c: np.mean(np.abs(small - c)), "RMSE": lambda c: np.sqrt(np.mean((small - c) ** 2))}.items():
    c = grid[int(np.argmin([f(c) for c in grid]))]
    print(f"маленький отель: среднее {small.mean():.2f}, медиана {np.median(small):.0f}; лучший постоянный прогноз по {name}: {c:.2f} — это {c / small.mean() - 1:+.0%} к среднему")

# %% [markdown]
# ## Задания
#
# 1. Уберите из признаков акции (`PRO`, `AFT`). Насколько вырастет WAPE в дни акций и в остальные дни?
#    Что это говорит о разговоре с маркетингом?
# 2. Возьмите среднее двух прогнозов: бустинга на отношении и «четырёх недель и календаря». Оно лучше каждого?
# 3. Сделайте цены равными: лишняя смена 8 000 ₽, нехватка 8 000 ₽. Какой квантиль теперь выгоден?
# 4. Перестраивайте интервал после перелома: берите ошибки только последних трёх проверок. За сколько
#    недель накрытие вернётся к 90%?
