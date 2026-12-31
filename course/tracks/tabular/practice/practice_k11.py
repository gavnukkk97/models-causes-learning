"""Практика К11. Когда модель не знает: ансамбль, новизна, конформный интервал, человек и дрейф.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k11.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К11. Когда модель не знает
#
# Модель отмен «Чемодана» выдаёт вероятность на любую бронь: и на обычную, и на такую, каких она никогда
# не видела. По самому числу разницу не заметить.
#
# В этой практике мы:
# 1. разделим незнание на два: случай неоднозначен — и модель такого не видела;
# 2. посмотрим, что модели отвечают за краем своих данных;
# 3. построим обещание с гарантией — конформный интервал — и найдём, где гарантия кончается;
# 4. решим, какие брони отдать человеку, по цене ошибки;
# 5. будем следить за моделью после запуска и увидим, какой график поднимает ложную тревогу.
#
# Данные синтетические, настоящая вероятность отмены известна.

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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import bookings as bk
from lib import style

style.setup()

# %% [markdown]
# ## 1. Два вида незнания
#
# Учим десять одинаковых моделей на разных случайных выборках одного архива (бутстрап) и смотрим, насколько
# они спорят. Для каждой брони разброс исхода раскладывается ровно на две части:
#
# p̄·(1 − p̄) = средняя неоднозначность p·(1 − p) + разногласие моделей (дисперсия p между ними).

# %%
def boost(X, y, seed=0):
    return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_leaf_nodes=8, min_samples_leaf=20, random_state=seed).fit(np.asarray(X), y)


def ensemble(X, y, B=10, seed=0):
    r = np.random.default_rng(seed)
    X, y = np.asarray(X), np.asarray(y)
    return [boost(X[i], y[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(B))]


ask = lambda models, X: np.array([m.predict_proba(np.asarray(X))[:, 1] for m in models])
test = bk.make_bookings(4000, seed=99)
Xt = bk.matrix(test)
floor = np.mean(test.p_true * (1 - test.p_true))
print(f"отменяют {test.cancel.mean():.3f}; неустранимая неоднозначность: средняя p(1 − p) по настоящим вероятностям {floor:.4f}")
rows = []
for n in (300, 1000, 3000, 10_000, 30_000):
    d = bk.make_bookings(n, seed=1)
    P = ask(ensemble(bk.matrix(d), d.cancel), Xt)
    m = P.mean(0)
    rows.append((n, np.mean(P * (1 - P)), np.mean(P.var(0)), np.mean((m - test.p_true) ** 2)))
    print(f"броней {n:>6}: неоднозначность {rows[-1][1]:.4f}, разногласие {rows[-1][2]:.4f}, средняя ошибка вероятности ±{100 * np.sqrt(rows[-1][3]):.1f} п. п., модели расходятся на ±{100 * np.sqrt(rows[-1][2]):.1f} п. п.")

# %% [markdown]
# ## 2. За краем данных
#
# «Чемодан» запускал отели с ограничением: бронировать можно было не дальше чем за 30 дней. На этих бронях
# и учили модель. Теперь ограничение сняли. Возьмём одну обычную бронь с бесплатной отменой и будем менять
# только глубину.

# %%
big = bk.make_bookings(60_000, seed=2)
near = big[big.lead <= 30].iloc[:12_000]
Xn = bk.matrix(near)
one = pd.DataFrame({"lead": np.arange(1, 181), "nights": 3, "price": 6500, "guests": 2, "past_orders": 1, "past_cancels": 0, "free_cancel": 1, "hour": 14, "weekday": 3, "channel": "прямой", "platform": "iOS"})
true_line = bk.logistic(bk.cancel_logit(one))
r = np.random.default_rng(3)
logit = [make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(np.asarray(Xn)[i], np.asarray(near.cancel)[i]) for i in (r.integers(0, len(near), len(near)) for _ in range(10))]
trees = ensemble(Xn, near.cancel)
L, T = ask(logit, bk.matrix(one)), ask(trees, bk.matrix(one))
for x in (15, 30, 60, 120, 180):
    i = x - 1
    print(f"за {x:>3} дней: правда {true_line[i]:.2f}; логистическая регрессия {L[:, i].mean():.2f} (разногласие ±{L[:, i].std():.2f}); бустинг {T[:, i].mean():.2f} (±{T[:, i].std():.2f})")

fig, ax = style.figure(size=(8.8, 4.3))
ax.axvspan(1, 30, color=style.GREY, alpha=0.16, lw=0)
ax.axhline(0, color=style.GREY, lw=0.6)
for P, c, n in [(L, style.C2, "логистическая регрессия, 10 моделей"), (T, style.C1, "бустинг, 10 моделей")]:
    ax.fill_between(one.lead, P.min(0), P.max(0), color=c, alpha=0.25, lw=0)
    ax.plot(one.lead, P.mean(0), color=c, label=n)
ax.plot(one.lead, true_line, color=style.TRUTH, ls="--", lw=1.5, label="настоящая вероятность")
style.label(ax, 3, 0.93, "на этом\nучились", va="top")
ax.set_ylim(-0.02, 1)
ax.set_xlim(1, 180)
ax.set_xlabel("за сколько дней до заезда бронируют")
ax.set_ylabel("вероятность отмены")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend(loc="upper left", bbox_to_anchor=(0.17, 1.0))
style.title(ax, "Одна и та же бронь при разной глубине", "полоса — от самой низкой до самой высокой из десяти моделей")
style.save(fig, IMG / "k11_edge.png")

# %% [markdown]
# Полоса регрессии за краем расширяется, у бустинга застывают и прогноз, и разногласие. Поэтому нужен
# отдельный вопрос, который не зависит от модели: «есть ли в архиве похожие брони?» Меряем расстояние до
# десятого ближайшего соседа. Порог для каждого признака тревоги ставим так, чтобы на обычных бронях он
# срабатывал в 1% случаев.

# %%
sc = StandardScaler().fit(Xn)
nn = NearestNeighbors(n_neighbors=10).fit(sc.transform(Xn)[:8000])
far_from = lambda X: nn.kneighbors(sc.transform(X))[0][:, -1]
usual = far_from(bk.matrix(near.iloc[8000:]))
limit = np.quantile(usual, 0.99)
fresh = bk.make_bookings(20_000, seed=5)
nov = far_from(bk.matrix(fresh))
quiet = near.iloc[8000:]
argue = {n: (ask(ms, bk.matrix(fresh)).std(0), np.quantile(ask(ms, bk.matrix(quiet)).std(0), 0.99)) for n, ms in [("регрессии", logit), ("бустинга", trees)]}
for a, b in [(0, 30), (31, 45), (46, 60), (61, 90), (91, 240)]:
    q = ((fresh.lead >= a) & (fresh.lead <= b)).to_numpy()
    print(f"глубина {a}–{b}: флаг «таких не видел» у {np.mean(nov[q] > limit):.2f}; " + "; ".join(f"по разногласию {n} — у {np.mean(s[q] > lim):.2f}" for n, (s, lim) in argue.items()))

# %% [markdown]
# ## 3. Обещание с гарантией
#
# Другая задача. Отель подтверждает бронь не сразу, и на экране хочется написать: «Ответим до 14:20».
# Обещание можно нарушить не чаще чем в 10% случаев. Небольшие отели отвечают дольше и непредсказуемее.

# %%
def make_replies(n, seed, slow=1.0):
    """Заявки в отели: признаки и время ответа в минутах."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"night": r.random(n) < 0.3, "small": r.random(n) < 0.35, "stars": r.integers(2, 6, n), "nights": 1 + r.poisson(2.5, n), "load": r.uniform(0, 1, n)}).astype(float)
    mu = 2.6 + 0.8 * d.night + 0.5 * d.small - 0.08 * d.stars + 0.6 * d.load
    sd = 0.30 + 0.55 * d.small
    return d, np.exp(mu + sd * r.normal(size=n)).to_numpy() * slow


def upper(X, y, q=0.9, seed=0):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=150, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=5, random_state=seed).fit(X, y)


def shift(y, promise, a=0.1):
    """Сколько прибавить к обещанию: квантиль превышений на отложенных заявках, с поправкой на их число."""
    n = len(y)
    return np.sort(y - promise)[min(n, int(np.ceil((n + 1) * (1 - a)))) - 1]


Xq, yq = make_replies(20_000, 50)
raw, cal, lens = [], [], []
for s in range(40):                                                              # сорок запусков: 400 заявок на обучение, 400 на проверку
    A, ya = make_replies(400, 100 + s)
    B, yb = make_replies(400, 200 + s)
    m = upper(A, ya)
    p, add = m.predict(Xq), shift(yb, m.predict(B))
    raw.append(np.mean(yq > p)); cal.append(np.mean(yq > p + add)); lens.append(add)
print(f"нарушенных обещаний: квантильная модель как есть {np.mean(raw):.3f} (от {min(raw):.3f} до {max(raw):.3f}); с конформной поправкой {np.mean(cal):.3f} (от {min(cal):.3f} до {max(cal):.3f}); прибавили в среднем {np.mean(lens):.0f} мин")

# %% [markdown]
# Та же поправка чинит и плохую модель: пусть «модель» — одно среднее время для всех. Здесь данных больше:
# 4 000 заявок на обучение, 2 000 на поправку. Двадцать запусков, в таблице среднее.

# %%
small = Xq.small.to_numpy() == 1
WAYS = ["среднее для всех + поправка", "среднее + поправка по типу отеля", "модель + поправка", "модель + поправка по типу отеля"]
broken = np.zeros((20, 4, 4))                                                    # запуск, способ: все, сети, небольшие, обещание
for s in range(20):
    A, ya = make_replies(4000, 500 + s)
    B, yb = make_replies(2000, 600 + s)
    smallB, m = B.small.to_numpy() == 1, upper(A, ya)
    mB, mq = m.predict(B), m.predict(Xq)
    flatB, flatq = np.full(len(yb), ya.mean()), np.full(len(yq), ya.mean())
    by_type = lambda pB: np.where(small, shift(yb[smallB], pB[smallB]), shift(yb[~smallB], pB[~smallB]))
    for j, p in enumerate([flatq + shift(yb, flatB), flatq + by_type(flatB), mq + shift(yb, mB), mq + by_type(mB)]):
        late = yq > p
        broken[s, j] = late.mean(), late[~small].mean(), late[small].mean(), p.mean()
G = broken.mean(0)
for n, g in zip(WAYS, G):
    print(f"{n:<34} нарушено {g[0]:.3f}: сети {g[1]:.3f}, небольшие {g[2]:.3f}; среднее обещание {g[3]:.0f} мин")

# %% [markdown]
# Гарантия держится, пока будущее похоже на отложенные заявки. С сотого дня отели перешли на новую систему
# и стали отвечать в полтора раза дольше. Поправку можно пересчитывать по последним заявкам.

# %%
DAYS, PER, WIN = 200, 60, 10
A, ya = make_replies(4000, 7)
B, yb = make_replies(2000, 8)
m = upper(A, ya)
one_add = shift(yb, m.predict(B))
r = np.random.default_rng(11)
fixed, moving = np.zeros(DAYS), np.zeros(DAYS)
pastY, pastP = list(yb[:WIN * PER]), list(m.predict(B)[:WIN * PER])
for t in range(DAYS):
    X, y = make_replies(PER, 1000 + t, slow=1.5 if t >= 100 else 1.0)
    p = m.predict(X)
    fixed[t] = np.mean(y > p + one_add)
    moving[t] = np.mean(y > p + shift(np.array(pastY[-WIN * PER:]), np.array(pastP[-WIN * PER:])))
    pastY += list(y); pastP += list(p)
for n, v in [("поправка раз и навсегда", fixed), ("по последним десяти дням", moving)]:
    print(f"{n:<26} до перемены нарушено {v[:100].mean():.3f}; дни 101–110 {v[100:110].mean():.3f}; дни 121–200 {v[120:].mean():.3f}")
roll = lambda v: pd.Series(v).rolling(7).mean()
fig, axes = style.figure(1, 2, size=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
ax = axes[0]
names = ["среднее\n+ поправка", "модель\n+ поправка", "модель + поправка\nпо типу отеля"]
for j, way in enumerate([0, 2, 3]):
    for k, (c, n) in enumerate([(style.C1, "сети"), (style.C2, "небольшие отели")]):
        v = G[way, 1 + k]
        ax.bar(j + (k - 0.5) * 0.36, v, 0.34, color=c, label=n if j == 0 else None)
        style.label(ax, j + (k - 0.5) * 0.36, v / 2 if v > 0.05 else v + 0.006, style.pct(v, 0), ha="center", va="center" if v > 0.05 else "bottom", color="#ffffff" if v > 0.05 else style.INK)
ax.axhline(0.1, color=style.TRUTH, ls="--", lw=1.3)
ax.set_xticks(range(3), names)
ax.set_ylim(0, 0.34)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
style.title(ax, "Нарушенные обещания", "среднее 20 запусков; пунктир — допустимые 10%")
ax = axes[1]
ax.plot(np.arange(1, DAYS + 1), roll(fixed), color=style.C2, label="поправка раз и навсегда")
ax.plot(np.arange(1, DAYS + 1), roll(moving), color=style.C1, label="по последним 10 дням")
ax.axhline(0.1, color=style.TRUTH, ls="--", lw=1.3)
ax.axvline(100.5, color=style.GREY, lw=1.2)
style.label(ax, 98, 0.40, "отели стали\nотвечать дольше", ha="right", va="top")
ax.set_ylim(0, 0.62)
ax.set_xlabel("день")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend(loc="upper left")
style.title(ax, "Нарушенные обещания по дням", "среднее за 7 дней, 60 заявок в день")
style.save(fig, IMG / "k11_promise.png")

# %% [markdown]
# ## 4. Кого отдать человеку
#
# По вероятности отмены решаем, перепродать ли номер заранее. Перепродали, а гость приехал — переселяем за
# 6 000 ₽. Не перепродали, а он отменил — теряем 4 000 ₽. Оператор звонит гостю, пока не дозвонится: это
# 700 ₽ за бронь, ответ пока считаем точным. Модель здесь училась на бронях любой глубины.
#
# Правило: звоним, если ожидаемая цена лучшего решения модели больше цены звонка.

# %%
BUSY, EMPTY, CALL = 6000, 4000, 700
train = bk.make_bookings(20_000, seed=12)
model = boost(bk.matrix(train), train.cancel)
new = bk.make_bookings(50_000, seed=13)
p = model.predict_proba(np.asarray(bk.matrix(new)))[:, 1]
y = new.cancel.to_numpy()


def cost(p, y, call):
    """Средняя цена на бронь: звонок либо решение модели «перепродать, если дешевле»."""
    sell = p * EMPTY > (1 - p) * BUSY
    return np.where(call, CALL, np.where(sell, (1 - y) * BUSY, y * EMPTY))


risk = np.minimum(p * EMPTY, (1 - p) * BUSY)
print(f"звонок окупается при вероятности от {CALL / EMPTY:.3f} до {1 - CALL / BUSY:.3f}; модель сама перепродаёт при p > {BUSY / (BUSY + EMPTY):.2f}")
share = np.mean(risk > CALL)
half = np.argsort(np.abs(p - 0.5))[:int(share * len(p))]
near_half = np.zeros(len(p), bool); near_half[half] = True
rnd = np.random.default_rng(1).random(len(p)) < share
for n, c in [("всё решает модель", np.zeros(len(p), bool)), ("звоним всем", np.ones(len(p), bool)), ("звоним по цене ошибки", risk > CALL), ("столько же — ближе к 50%", near_half), ("столько же — наугад", rnd)]:
    print(f"{n:<26} звонков {np.mean(c):.2f}, цена брони {cost(p, y, c).mean():.0f} ₽")
print(f"зоны: ниже {CALL / EMPTY:.1%} — {np.mean(p < CALL / EMPTY):.1%} броней, выше {1 - CALL / BUSY:.1%} — {np.sum(p > 1 - CALL / BUSY)} из {len(p)}; если модели вовсе запретить перепродавать, цена {np.where(p > CALL / EMPTY, CALL, y * EMPTY).mean():.0f} ₽")
order = np.argsort(-risk)
grid = np.linspace(0, 1, 101)
def curve(order):
    out = []
    for g in grid:
        c = np.zeros(len(p), bool); c[order[:int(g * len(p))]] = True
        out.append(cost(p, y, c).mean())
    return np.array(out)
C_risk, C_half, C_rnd = curve(order), curve(np.argsort(np.abs(p - 0.5))), curve(np.random.default_rng(2).permutation(len(p)))
print(f"если операторы успевают 10% броней: по цене ошибки {C_risk[10]:.0f} ₽, ближе к 50% {C_half[10]:.0f} ₽, наугад {C_rnd[10]:.0f} ₽; минимум {C_risk.min():.0f} ₽ при {grid[C_risk.argmin()]:.0%}")

# %% [markdown]
# При этих ценах «ближе к 50%» выбирает почти те же брони. Поменяем цены: переселение 1 000 ₽, пустой
# номер по-прежнему 4 000 ₽. И второй вопрос: что, если оператор иногда ошибается?

# %%
def by_price(busy, empty, call):
    risk = np.minimum(p * empty, (1 - p) * busy)
    alone = np.where(p * empty > (1 - p) * busy, (1 - y) * busy, y * empty)
    ask_him, close = risk > call, np.zeros(len(p), bool)
    close[np.argsort(np.abs(p - 0.5))[:ask_him.sum()]] = True
    return ask_him.mean(), alone.mean(), np.where(ask_him, call, alone).mean(), np.where(close, call, alone).mean()


share1, alone1, rule1, close1 = by_price(1000, 4000, CALL)
print(f"переселение 1 000 ₽: полоса от {CALL / 4000:.1%} до {1 - CALL / 1000:.1%}, звонков {share1:.0%}; по цене ошибки {rule1:.0f} ₽, столько же ближе к 50% {close1:.0f} ₽, без звонков {alone1:.0f} ₽")
for e in (0.0, 0.05, 0.10):
    slip = e * (y * EMPTY + (1 - y) * BUSY)                                      # ошибся: отменяющему оставили номер, едущему продали чужой
    print(f"оператор ошибается в {e:.0%} случаев: звоним всем {np.mean(CALL + slip):.0f} ₽, по правилу {np.where(risk > CALL, CALL + slip, cost(p, y, np.zeros(len(p), bool))).mean():.0f} ₽")

# %%
fig, ax = style.figure(size=(8.4, 4.2))
ax.plot(grid, C_rnd, color=style.GREY, label="наугад")
ax.plot(grid, C_risk, color=style.C1, label="где ошибка дороже всего")
i = int(C_risk.argmin())
ax.plot([grid[i]], [C_risk[i]], "o", color=style.C1, ms=8)
style.label(ax, grid[i], C_risk[i] - 14, f"минимум: {C_risk[i]:.0f} ₽ при {grid[i]:.0%}", ha="center", va="top")
ax.axhline(CALL, color=style.TRUTH, ls="--", lw=1.2)
style.label(ax, 0.47, CALL + 6, "позвонить всем", va="bottom")
ax.set_xlabel("доля броней, которую проверяет человек")
ax.set_ylabel("цена на одну бронь, ₽")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(400)
ax.legend(loc="upper right")
style.title(ax, "Сколько стоит бронь при разной доле звонков", "звонок 700 ₽, переселение 6 000 ₽, пустой номер 4 000 ₽")
style.save(fig, IMG / "k11_human.png")

# %% [markdown]
# Теперь то же для моделей, которые учились только на близких поездках (раздел 2). Добавим второе правило:
# звоним, если таких броней не было в архиве, — что бы модель ни говорила.

# %%
Xf, yo = bk.matrix(fresh), fresh.cancel.to_numpy()
deep, flag = (fresh.lead > 45).to_numpy(), nov > limit
for who, models in [("логистическая регрессия", logit), ("бустинг", trees)]:
    po = ask(models, Xf).mean(0)
    ro = np.minimum(po * EMPTY, (1 - po) * BUSY)
    print(f"{who}, глубже 45 дней: ждёт отмен {po[deep].mean():.2f}, на деле {yo[deep].mean():.2f}; сама перепродала бы {np.mean((po[deep] > 0.6) & (ro[deep] <= CALL)):.2f} дальних броней")
    for n, c in [("только по цене ошибки", ro > CALL), ("и если таких не видели", (ro > CALL) | flag)]:
        e = cost(po, yo, c)
        print(f"   {n:<24} близкие {e[~deep].mean():.0f} ₽, дальние {e[deep].mean():.0f} ₽, все {e.mean():.0f} ₽; звонков {c.mean():.2f}")

# Ответы по дальним броням можно вернуть в обучение. Сколько их нужно, чтобы бустинг ожил за краем?

# %%
later = big[big.lead > 30]
for k in (200, 2000):
    more = pd.concat([near, later.iloc[:k]])
    T2 = ask(ensemble(bk.matrix(more), more.cancel), bk.matrix(one))
    print(f"добавили {k} дальних броней: " + "; ".join(f"за {x} дней {T2[:, x - 1].mean():.2f} (±{T2[:, x - 1].std():.2f}), правда {true_line[x - 1]:.2f}" for x in (60, 120, 180)))

# %% [markdown]
# ## 5. После запуска
#
# Каждую неделю 1 500 новых броней. Следим за двумя вещами: похожи ли входы на обучающие (PSI) и сходятся
# ли отмены с прогнозом. С девятой по тринадцатую неделю шла реклама в iOS. На восемнадцатой конкурент снизил цены, и
# брони с бесплатной отменой стали отменять чаще.

# %%
def psi(a, b, bins=10):
    """Индекс сдвига распределения: 0 — то же самое, больше 0,2 обычно считают тревогой."""
    e = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(e) < 4:                                                               # мало разных значений — сравниваем доли
        v = np.unique(a); fa, fb = np.array([np.mean(a == x) for x in v]), np.array([np.mean(b == x) for x in v])
    else:
        e[0], e[-1] = -np.inf, np.inf
        fa, fb = np.histogram(a, e)[0] / len(a), np.histogram(b, e)[0] / len(b)
    fa, fb = np.maximum(fa, 1e-4), np.maximum(fb, 1e-4)
    return float(np.sum((fb - fa) * np.log(fb / fa)))


WEEKS, r = 26, np.random.default_rng(21)
ref = bk.matrix(train)
log = []
for w in range(1, WEEKS + 1):
    d = bk.make_bookings(1500, seed=300 + w)
    came = r.random(len(d)) < 0.6
    if 9 <= w <= 13:                                                             # реклама: больше iOS
        d.loc[came, "platform"] = "iOS"
    lg = bk.cancel_logit(d)
    if w >= 18:                                                                  # конкурент снизил цены
        lg = lg + 0.8 * d["free_cancel"].to_numpy()
    y_w = r.random(len(d)) < bk.logistic(lg)
    X = bk.matrix(d)
    p_w = model.predict_proba(np.asarray(X))[:, 1]
    s = {c: psi(ref[c].to_numpy(), X[c].to_numpy()) for c in X}
    se = np.sqrt(np.sum(p_w * (1 - p_w))) / p_w.sum()
    log.append({"неделя": w, "psi": max(s.values()), "кто": max(s, key=s.get), "psi_p": psi(model.predict_proba(np.asarray(ref))[:, 1], p_w), "ratio": y_w.sum() / p_w.sum(), "se": se, "факт": y_w.mean(), "ждали": p_w.mean()})
log = pd.DataFrame(log)
for a, b, n in [(1, 8, "спокойно"), (9, 13, "реклама в iOS"), (14, 17, "снова спокойно"), (18, 26, "конкурент")]:
    q = log[(log["неделя"] >= a) & (log["неделя"] <= b)]
    print(f"недели {a}–{b} ({n}): худший PSI признака {q.psi.mean():.2f} ({q['кто'].mode()[0]}), PSI прогноза {q.psi_p.mean():.3f}, отмен {q["факт"].mean():.3f}, ждали {q["ждали"].mean():.3f}, отношение {q.ratio.mean():.2f}")
hit = log[(np.abs(log.ratio - 1) > 3 * log.se)]["неделя"].tolist()
print("недели, где отмены вышли за три стандартные ошибки:", hit)
print(f"исход известен к заезду: через неделю — у {np.mean(train.lead <= 7):.0%} броней, через четыре — у {np.mean(train.lead <= 28):.0%}, через двенадцать — у {np.mean(train.lead <= 84):.0%}")
fig, axes = style.figure(2, 1, size=(8.8, 5.6), sharex=True)
ax = axes[0]
ax.plot(log["неделя"], log.psi, "o-", color=style.C3, ms=5)
ax.axhline(0.2, color=style.GREY, ls="--", lw=1.2)
style.label(ax, 1, 0.215, "привычный порог тревоги", va="bottom")
ax.set_ylim(-0.02, 0.75)
style.title(ax, "Сдвиг входов: самый большой PSI среди признаков")
ax = axes[1]
ax.fill_between(log["неделя"], 1 - 3 * log.se, 1 + 3 * log.se, color=style.GREY, alpha=0.25, lw=0)
ax.plot(log["неделя"], log.ratio, "o-", color=style.C1, ms=5)
ax.axhline(1, color=style.TRUTH, ls="--", lw=1.2)
ax.set_ylim(0.6, 1.8)
ax.set_xlabel("неделя брони")
style.title(ax, "Отмен на деле на одну ожидаемую", "серое — обычный разброс, три стандартные ошибки")
for ax in axes:
    for x in (8.5, 13.5, 17.5):
        ax.axvline(x, color=style.GREY, lw=1.2)
style.label(axes[0], 8.7, 0.72, "реклама в iOS", va="top")
style.label(axes[0], 17.7, 0.72, "конкурент снизил цены", va="top")
style.save(fig, IMG / "k11_drift.png")

# %% [markdown]
# ## Задания
#
# 1. В разделе 2 добавьте в обучение всего 200 броней глубже 30 дней. Что станет с прогнозом и с
#    разногласием моделей?
# 2. Обещайте время ответа с уровнем 99% вместо 90%. На сколько вырастет обещание? Хватит ли 400
#    отложенных заявок? А пятидесяти?
# 3. Поднимите цену звонка до 1 500 ₽. Какие брони останутся у человека?
# 4. В разделе 5 пусть реклама приведёт не iOS, а метапоиск. Что покажет PSI и нужно ли переучивать модель?
