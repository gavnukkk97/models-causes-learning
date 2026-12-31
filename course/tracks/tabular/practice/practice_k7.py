"""Практика К7. Насколько верить цифре качества: интервалы, сравнение моделей, утечки проверки.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k7.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К7. Насколько верить цифре качества
#
# «ROC AUC новой модели 0,82 против 0,80 у старой — выкатываем». Сколько в этой разнице модели, а сколько
# везения? Показатель качества — такая же оценка по выборке, как средний чек: у него есть разброс,
# интервал и способы его испортить.
#
# В этой практике мы:
# 1. увидим, как прыгает показатель качества на тестах разного размера;
# 2. построим интервал бутстрепом и проверим, что он не врёт;
# 3. сравним две модели на одних и тех же бронях;
# 4. разберём, откуда берётся разброс: тест, обучающие данные или случайность алгоритма;
# 5. поймаем три утечки в самой проверке: отбор признаков, строки одного клиента, выбор лучшей из многих;
# 6. пересчитаем точность для другой доли отмен.
#
# Данные синтетические, механизм — в `course/lib/bookings.py`. Настоящее качество модели измеряем на
# 400 000 новых броней: в жизни такой роскоши нет, а здесь это почти точный ответ.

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
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import style
from lib.bookings import make_bookings, matrix
from lib.world import logistic

style.setup()

# %% [markdown]
# ## 1. Две модели и их настоящее качество

# %%
train, world = make_bookings(4000, seed=1), make_bookings(400_000, seed=777)
X, y = matrix(train).to_numpy(), train["cancel"].to_numpy()
Xw, yw = matrix(world).to_numpy(), world["cancel"].to_numpy()


def boosting(seed=0):
    return GradientBoostingClassifier(n_estimators=191, learning_rate=0.05, max_depth=2, min_samples_leaf=20, subsample=0.5, random_state=seed)


def auc(t, s):
    """ROC AUC через ранги — то же, что в sklearn, но быстрее. s — прогнозы или таблица: строка — модель."""
    k, r = t.sum(), rankdata(s, axis=-1)
    return (r[..., t == 1].sum(-1) - k * (k + 1) / 2) / (k * (len(t) - k))


predict = lambda m, A: m.predict_proba(A)[:, 1]
pw = predict(boosting().fit(X, y), Xw)
qw = predict(make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y), Xw)
CUT = 0.238                                       # порог окупаемости звонка из К3
TRUE = {"boost": auc(yw, pw), "log": auc(yw, qw)}
hit = lambda t, s: np.mean((s >= 0.5) == t)       # доля верных ответов при пороге 50%
prec = lambda t, s: t[s >= CUT].mean()            # точность при пороге окупаемости
print(f"на 400 000 броней: ROC AUC бустинга {TRUE['boost']:.4f}, регрессии {TRUE['log']:.4f}; доля верных {hit(yw, pw):.4f}, точность {prec(yw, pw):.4f}; отмен {yw.mean():.4f}")

test = make_bookings(20_000, seed=999)
s999 = predict(boosting().fit(X, y), matrix(test).to_numpy())
print(f"тест из К2 и К3, 20 000 броней: {auc(test['cancel'].to_numpy(), s999):.4f}")

# %% [markdown]
# ## 2. Тот же экзамен, другие билеты
#
# Возьмём одну и ту же обученную модель и проверим её на 2 000 разных тестовых выборок каждого размера.

# %%
r = np.random.default_rng(0)
SIZES = [100, 300, 1000, 3000, 20_000]
draws = {}
for n in SIZES:
    idx = [r.integers(0, len(yw), n) for _ in range(2000 if n <= 3000 else 400)]
    draws[n] = {"ROC AUC": np.array([auc(yw[i], pw[i]) for i in idx]), "доля верных": np.array([hit(yw[i], pw[i]) for i in idx]), "точность": np.array([prec(yw[i], pw[i]) for i in idx])}
    line = "; ".join(f"{k}: 95% от {np.quantile(v, 0.025):.3f} до {np.quantile(v, 0.975):.3f}" for k, v in draws[n].items())
    print(f"n = {n:>6}, отмен ≈ {n * yw.mean():5.0f}: {line}; ± у доли верных по формуле {1.96 * np.sqrt(hit(yw, pw) * (1 - hit(yw, pw)) / n):.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10.8, 4.4))
for ax, key, true, col in [(axes[0], "ROC AUC", TRUE["boost"], style.C1), (axes[1], "точность", prec(yw, pw), style.C3)]:
    for row, n in enumerate(SIZES):
        v = draws[n][key]
        show = r.choice(v, 200, replace=False)
        ax.plot(show, row + r.uniform(-0.22, 0.22, 200), "o", color=col, ms=3, alpha=0.25)
        lo, hi = np.quantile(v, [0.025, 0.975])
        ax.plot([lo, hi], [row, row], color=style.INK, lw=2)
        ax.plot([lo, lo, np.nan, hi, hi], [row - 0.13, row + 0.13, np.nan, row - 0.13, row + 0.13], color=style.INK, lw=2)
    ax.axvline(true, color=style.TRUTH, ls="--", lw=1.2)
    ax.set_yticks(range(len(SIZES)), [style.fmt(n, 0) for n in SIZES])
    ax.set_ylim(len(SIZES) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_ylabel("броней в тесте")
axes[0].xaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].set_xlabel("ROC AUC")
axes[1].set_xlabel("доля отмен среди тех, кому позвонили")
style.title(axes[0], "ROC AUC одной и той же модели", "точка — тестовая выборка, отрезок — 95% выборок")
style.title(axes[1], "Точность при пороге 23,8%", f"пунктир — качество на {style.fmt(len(yw), 0)} броней")
style.save(fig, IMG / "k7_testsize.png")

# %% [markdown]
# ## 3. Интервал из одной выборки: бутстреп
#
# В жизни тест один. Имитируем повторение экзамена: много раз берём из теста столько же строк с
# возвращением и каждый раз считаем показатель. Середина 95% этих значений — интервал.


# %%
def boot(n, reps, r):
    """Таблица reps × n: сколько раз каждая строка теста попала в повторную выборку."""
    i = r.integers(0, n, (reps, n)) + n * np.arange(reps)[:, None]
    return np.bincount(i.ravel(), minlength=reps * n).reshape(reps, n).astype(np.float32)


def auc_boot(t, s, W):
    """ROC AUC для каждой повторной выборки сразу: для каждой отмены — сколько неотмен ниже неё."""
    level = np.unique(s, return_inverse=True)[1]                          # строки с одинаковым прогнозом — один уровень
    low = np.argsort(level[t == 0], kind="stable")
    pos, neg = W[:, t == 1], W[:, t == 0][:, low]
    ladder = np.pad(neg.cumsum(1, dtype=np.float64), ((0, 0), (1, 0)))    # сколько неотмен среди k самых низких
    below = np.searchsorted(level[t == 0][low], level[t == 1], side="left")
    upto = np.searchsorted(level[t == 0][low], level[t == 1], side="right")
    return ((ladder[:, below] + ladder[:, upto]) / 2 * pos).sum(1) / (pos.sum(1) * ladder[:, -1])


ci = lambda v: tuple(np.quantile(v, [0.025, 0.975]))


r = np.random.default_rng(1)
one = r.integers(0, len(yw), 1000)
t1, p1, q1 = yw[one], pw[one], qw[one]
W = boot(1000, 2000, r)
right, call = (p1 >= 0.5) == t1, p1 >= CUT
B = {"ROC AUC бустинга": auc_boot(t1, p1, W), "доля верных": (W * right).mean(1), "точность": (W * call * t1).sum(1) / (W * call).sum(1)}
points = {"ROC AUC бустинга": auc(t1, p1), "доля верных": hit(t1, p1), "точность": prec(t1, p1)}
for k, v in B.items():
    print(f"тест из 1 000 броней, {k}: {points[k]:.3f}, бутстреп-интервал от {ci(v)[0]:.3f} до {ci(v)[1]:.3f}")
v = auc_boot(test["cancel"].to_numpy(), s999, boot(20_000, 400, r))
print(f"тест из К2 и К3: интервал от {ci(v)[0]:.4f} до {ci(v)[1]:.4f}")

for n in (100, 300, 1000):
    cover = []
    for _ in range(400):
        i = r.integers(0, len(yw), n)
        lo, hi = ci(auc_boot(yw[i], pw[i], boot(n, 300, r)))
        cover.append(lo <= TRUE["boost"] <= hi)
    print(f"n = {n}: бутстреп-интервал ROC AUC накрыл настоящее значение в {np.mean(cover):.3f} из 400 тестов")

# %% [markdown]
# ## 4. Две модели на одних и тех же бронях
#
# Интервалы двух моделей могут пересекаться, а разница — быть надёжной: обе модели сдают один и тот же
# экзамен, и трудный билет труден обеим. Поэтому сравниваем не интервалы, а разницу — парой, на одних бронях.

# %%
r = np.random.default_rng(2)
W = boot(1000, 2000, r)                                       # одни и те же повторные выборки для обеих моделей
pair = np.column_stack([auc_boot(t1, p1, W), auc_boot(t1, q1, W)])
diff = pair[:, 0] - pair[:, 1]
print(f"один тест, 1 000 броней: бустинг {auc(t1, p1):.3f} [{ci(pair[:, 0])[0]:.3f}; {ci(pair[:, 0])[1]:.3f}], регрессия {auc(t1, q1):.3f} [{ci(pair[:, 1])[0]:.3f}; {ci(pair[:, 1])[1]:.3f}]")
print(f"разница {auc(t1, p1) - auc(t1, q1):.3f} [{ci(diff)[0]:.3f}; {ci(diff)[1]:.3f}]; настоящая {TRUE['boost'] - TRUE['log']:.3f}; корреляция показателей при бутстрепе {np.corrcoef(pair.T)[0, 1]:.2f}")
found, overlap = {}, {}
for n in (300, 1000, 3000):
    f, o = [], []
    for _ in range(300):
        i, W = r.integers(0, len(yw), n), boot(n, 200, r)
        a, b = auc_boot(yw[i], pw[i], W), auc_boot(yw[i], qw[i], W)
        f.append(ci(a - b)[0] > 0)
        o.append(ci(a)[0] > ci(b)[1])
    found[n], overlap[n] = np.mean(f), np.mean(o)
    print(f"n = {n}: разница найдена парным сравнением в {found[n]:.2f} тестов, интервалы не пересеклись в {overlap[n]:.2f}")

# %%
fig, axes = style.figure(1, 2, size=(10.8, 3.6), width_ratios=[1.35, 1])
ax = axes[0]
for row, (name, v, x, col) in enumerate([("бустинг", pair[:, 0], auc(t1, p1), style.C1), ("регрессия", pair[:, 1], auc(t1, q1), style.C2)]):
    ax.plot(ci(v), [row, row], color=col, lw=4, solid_capstyle="round")
    ax.plot([x], [row], "o", color=style.INK, ms=8)
    style.label(ax, x, row - 0.22, style.fmt(x, 3), ha="center")
ax.set_yticks([0, 1], ["бустинг", "регрессия"])
ax.set_ylim(1.5, -0.6)
ax.set_xlabel("ROC AUC")
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.grid(axis="y", visible=False)
style.title(ax, "Каждая модель отдельно", "тест из 1 000 броней, 95% бутстреп-интервал")
ax = axes[1]
x = auc(t1, p1) - auc(t1, q1)
ax.plot(ci(diff), [0, 0], color=style.C3, lw=4, solid_capstyle="round")
ax.plot([x], [0], "o", color=style.INK, ms=8)
style.label(ax, x, -0.22, "+" + style.fmt(x, 3), ha="center")
ax.axvline(0, color=style.GREY, lw=1.2)
ax.set_yticks([0], ["бустинг минус\nрегрессия"])
ax.set_ylim(1, -1)
ax.set_xlabel("разница ROC AUC")
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.grid(axis="y", visible=False)
style.title(ax, "Разница на тех же бронях", "парный бутстреп")
style.save(fig, IMG / "k7_pair.png")

# %% [markdown]
# ## 5. Откуда берётся разброс
#
# «ROC AUC нашей модели» меняется по трём причинам: другой тест, другие обучающие данные, другая
# случайность внутри алгоритма. Меняем по одной, остальное держим.

# %%
r = np.random.default_rng(3)
big = r.choice(len(yw), 40_000, replace=False)
Xb, yb = Xw[big], yw[big]
R = 30
data_side, seed_side = [], []
for s in range(R):
    d = make_bookings(1000, seed=2000 + s)
    data_side.append(auc(yb, predict(boosting(0).fit(matrix(d).to_numpy(), d["cancel"].to_numpy()), Xb)))
small = make_bookings(1000, seed=2000)
Xs, ys = matrix(small).to_numpy(), small["cancel"].to_numpy()
fixed = boosting(0).fit(Xs, ys)
for s in range(R):
    seed_side.append(auc(yb, predict(boosting(s).fit(Xs, ys), Xb)))
pf = predict(fixed, Xw)
test_side = [auc(yw[i], pf[i]) for i in (r.integers(0, len(yw), 1000) for _ in range(R))]
parts = {"другой тест\n(1 000 броней)": test_side, "другие обучающие\nданные (1 000 броней)": data_side, "другой seed\nалгоритма": seed_side}
for k, v in parts.items():
    print(f"{k.replace(chr(10), ' ')}: среднее {np.mean(v):.3f}, стандартное отклонение {np.std(v, ddof=1):.4f}, от {min(v):.3f} до {max(v):.3f}")

fig, ax = style.figure(size=(8.6, 3.8))
for row, ((k, v), col) in enumerate(zip(parts.items(), [style.C1, style.C2, style.C3])):
    ax.plot(v, row + r.uniform(-0.2, 0.2, R), "o", color=col, ms=6, alpha=0.6)
ax.set_yticks(range(3), list(parts))
ax.set_ylim(2.5, -0.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("ROC AUC")
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
style.title(ax, "Что меняет цифру качества", "каждая точка — новая проверка, меняется только одно; по 30 повторов")
style.save(fig, IMG / "k7_sources.png")

# %% [markdown]
# Частая ошибка — повторить кросс-валидацию много раз и поделить разброс на корень из числа прогонов.
# Интервал сожмётся до нуля, но данные-то одни и те же.

# %%
r = np.random.default_rng(4)
fast = lambda: make_pipeline(StandardScaler(), LogisticRegression())


def cv_auc(A, t, seed, model=fast, k=5, groups=None):
    split = GroupKFold(k).split(A, t, groups) if groups is not None else KFold(k, shuffle=True, random_state=seed).split(A)
    return np.array([auc(t[te], predict(model().fit(A[tr], t[tr]), A[te])) for tr, te in split])


runs = []
for s in range(100):
    d = make_bookings(500, seed=5000 + s)
    A, t = matrix(d).to_numpy(), d["cancel"].to_numpy()
    runs.append((np.array([cv_auc(A, t, 100 * s + k) for k in range(10)]), auc(yb[:20_000], predict(fast().fit(A, t), Xb[:20_000]))))
for repeats in (1, 3, 10):
    mean = np.array([v[:repeats].mean() for v, _ in runs])
    half = np.array([1.96 * v[:repeats].std(ddof=1) / np.sqrt(5 * repeats) for v, _ in runs])
    truth = np.array([q for _, q in runs])
    print(f"5 фолдов × {repeats} повторов: «интервал» ±{half.mean():.4f}, накрыл настоящее качество в {np.mean(np.abs(mean - truth) <= half):.2f} случаев; настоящая ошибка (СКО) {np.std(mean - truth):.4f}")

# %% [markdown]
# ## 6. Утечка первая: признаки отобрали до проверки
#
# 200 клиентов, 2 000 признаков — чистый случайный шум, исход — монетка. Предсказать нельзя ничего. Но если
# сначала отобрать 20 признаков, сильнее всего связанных с исходом, а потом сделать кросс-валидацию…


# %%
def best_columns(A, t, k=20):
    c = np.abs((A - A.mean(0)).T @ (t - t.mean())) / (A.std(0) + 1e-12)
    return np.argsort(-c)[:k]


r = np.random.default_rng(5)
before, inside = [], []
for s in range(60):
    A, t = r.normal(size=(200, 2000)), r.integers(0, 2, 200)
    before.append(cv_auc(A[:, best_columns(A, t)], t, s).mean())
    scores = []
    for tr, te in KFold(5, shuffle=True, random_state=s).split(A):
        cols = best_columns(A[tr], t[tr])
        scores.append(auc(t[te], predict(fast().fit(A[tr][:, cols], t[tr]), A[te][:, cols])))
    inside.append(np.mean(scores))
print(f"шум: отбор до проверки — ROC AUC {np.mean(before):.3f} (от {min(before):.3f} до {max(before):.3f}); отбор внутри каждого фолда — {np.mean(inside):.3f}")

# %% [markdown]
# ## 7. Утечка вторая: один клиент по обе стороны
#
# У клиента несколько броней, и у каждого своя склонность отменять. В данных есть приметы клиента —
# обычная цена, город, размер экрана. Они ничего не говорят об отмене, но узнать по ним клиента можно.


# %%
def make_clients(n_clients, seed):
    r = np.random.default_rng(seed)
    k = 1 + r.poisson(5, n_clients)
    who = np.repeat(np.arange(n_clients), k)
    n = len(who)
    marks = r.normal(size=(n_clients, 4))[who] + r.normal(0, 0.05, (n, 4))      # приметы: почти постоянны у клиента
    lean = r.normal(0, 1.5, n_clients)[who]                                      # склонность отменять, в данных её нет
    lead = r.normal(size=n)                                                      # глубина брони, стандартизованная
    t = (r.random(n) < logistic(-1.2 + 0.7 * lead + lean)).astype(int)
    return np.column_stack([lead, marks]), t, who


forest = lambda: RandomForestClassifier(150, min_samples_leaf=3, random_state=0, n_jobs=4)
A, t, who = make_clients(600, 6)
A2, t2, _ = make_clients(3000, 7)
rows_cv, client_cv = cv_auc(A, t, 0, forest).mean(), cv_auc(A, t, 0, forest, groups=who).mean()
fresh = auc(t2, predict(forest().fit(A, t), A2))
only_lead = auc(t2, A2[:, 0])
print(f"{len(t)} броней у {who.max() + 1} клиентов: случайные фолды {rows_cv:.3f}, фолды по клиентам {client_cv:.3f}, новые клиенты {fresh:.3f}; одна глубина брони без модели {only_lead:.3f}")

# %% [markdown]
# ## 8. Утечка третья: выбрали лучшую из многих
#
# Перебираем настройки и берём ту, что лучше на валидации. Её цифра на валидации завышена: выбрали
# в том числе самую везучую. Чтобы видеть чистый эффект, возьмём варианты одинаково хорошие.

# %%
r = np.random.default_rng(8)
K = 200
noise = r.normal(0, 0.55, (K, 40_000))                    # каждый вариант — бустинг с собственным шумом в прогнозе
idx40 = r.integers(0, len(yw), 40_000)
z = np.log(pw[idx40] / (1 - pw[idx40]))
variants = z + noise
tv = yw[idx40]
real = auc(tv, variants)
print(f"{K} вариантов: настоящее качество от {real.min():.3f} до {real.max():.3f}, среднее {real.mean():.3f}")
TRY = [1, 3, 10, 30, 100, 200]
curve = {}
for n in (300, 1000):
    seen, got = {k: [] for k in TRY}, {k: [] for k in TRY}
    for _ in range(150):
        i = r.choice(40_000, n, replace=False)
        s = auc(tv[i], variants[:, i])
        perm = r.permutation(K)
        for k in TRY:
            w = perm[:k][s[perm[:k]].argmax()]
            seen[k].append(s[w]); got[k].append(real[w])
    curve[n] = ([np.mean(seen[k]) for k in TRY], [np.mean(got[k]) for k in TRY])
    print(f"валидация {n}: " + "; ".join(f"из {k}: видим {a:.3f}, на деле {b:.3f}" for k, a, b in zip(TRY, *curve[n])))

# %%
fig, axes = style.figure(1, 2, size=(11, 4.4), width_ratios=[1.15, 1])
ax = axes[0]
items = [("шум, признаки отобраны\nдо проверки", np.mean(before), style.C2), ("шум, отбор внутри фолдов", np.mean(inside), style.C1), None,
         ("клиенты перемешаны\nмежду фолдами", rows_cv, style.C2), ("клиент целиком\nв одном фолде", client_cv, style.C1), ("новые клиенты (истина)", fresh, style.GREY)]
ticks = [(i, it[0]) for i, it in enumerate(items) if it]
for i, it in enumerate(items):
    if it:
        ax.plot([0.5, it[1]], [i, i], color=it[2], lw=5, solid_capstyle="butt")
        ax.plot([it[1]], [i], "o", color=it[2], ms=11)
        style.label(ax, it[1] + 0.022, i, style.fmt(it[1], 2 if i < 2 else 3))
ax.axvline(0.5, color=style.TRUTH, ls="--", lw=1.2)
ax.set_yticks([i for i, _ in ticks], [k for _, k in ticks])
ax.set_ylim(len(items) - 0.5, -0.5)
ax.set_xlim(0.45, 0.95)
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 1))
ax.set_xlabel("ROC AUC")
ax.grid(axis="y", visible=False)
style.title(ax, "Две утечки в проверке", "оранжевый — с утечкой, пунктир — угадывание")
ax = axes[1]
for n, col in [(300, style.C2), (1000, style.C1)]:
    ax.plot(TRY, curve[n][0], "o-", color=col, label=f"видим на валидации из {style.fmt(n, 0)}")
ax.plot(TRY, curve[1000][1], color=style.TRUTH, ls="--", lw=1.4, label="на новых бронях")
ax.set_xscale("log")
ax.set_xticks(TRY, [str(k) for k in TRY])
ax.minorticks_off()
ax.set_xlabel("из скольких вариантов выбрали лучший")
ax.set_ylabel("ROC AUC победителя")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.legend(loc="upper left")
ax.set_ylim(0.765, 0.835)
style.title(ax, "Победитель среди равных", "варианты одинаково хороши, 150 валидаций")
style.save(fig, IMG / "k7_leaks.png")

# %% [markdown]
# ## 9. Точность зависит от доли отмен
#
# Полнота и доля ложных тревог — свойства модели и порога. Точность — ещё и свойство потока: где отмен
# меньше, там та же модель чаще зовёт зря. Считаем через шансы, как в уроке Б1.

# %%
call = pw >= CUT
recall, alarm = call[yw == 1].mean(), call[yw == 0].mean()
print(f"полнота {recall:.3f}, ложные тревоги {alarm:.3f}, отношение правдоподобия {recall / alarm:.2f}")
r = np.random.default_rng(9)
for base in (0.5, yw.mean(), 0.05, 0.01):
    odds = base / (1 - base) * recall / alarm
    a, b = np.where(yw == 1)[0], np.where(yw == 0)[0]
    n1 = int(min(len(a), base / (1 - base) * len(b)))
    i = np.concatenate([r.choice(a, n1, replace=False), r.choice(b, int(n1 * (1 - base) / base), replace=False)])   # отбираем поток с нужной долей
    print(f"доля отмен {base:.3f}: точность по формуле {odds / (1 + odds):.3f}, проверка отбором {yw[i][pw[i] >= CUT].mean():.3f}")

# %% [markdown]
# ## Задания
#
# 1. Сколько броней нужно в тесте, чтобы 95% интервал ROC AUC был не шире ±0,02? А ±0,01? Проверьте
#    прикидку «вчетверо больше данных — вдвое уже».
# 2. Обзвон принёс деньги: посчитайте прибыль на 1 000 броней из К3 для теста из 1 000 броней и постройте
#    бутстреп-интервал. Что шире относительно своего значения — интервал ROC AUC или прибыли?
# 3. В `make_clients` сделайте приметы бесполезными (`r.normal(size=(n, 4))` вместо примет клиента).
#    Исчезла ли разница между случайными фолдами и фолдами по клиентам?
# 4. Постройте по 3 000 новых клиентов из раздела 7 бутстреп-интервалы двумя способами: выбирая с
#    возвращением строки и выбирая клиентов вместе со всеми их бронями. Сравните ширину для доли отмен
#    и для ROC AUC. Где разница больше и почему?
