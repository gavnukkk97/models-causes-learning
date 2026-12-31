"""Практика К3. От вероятности к решению: матрица ошибок, порог по деньгам, ROC, калибровка.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k3.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К3. От вероятности к решению
#
# Модель из К2 выдаёт каждой брони вероятность отмены. Но «Чемодану» нужна не вероятность, а
# решение: каким клиентам позвонить до срока бесплатной отмены и предложить помощь — сменить
# даты, отель, условия. Звонок стоит денег, спасает не всегда, а брони приносят разную комиссию.
#
# В этой практике мы:
# 1. превратим вероятности в решения и посчитаем матрицу ошибок;
# 2. построим ROC и кривую «полнота — точность» и увидим, что они прячут;
# 3. найдём порог по деньгам — формулой и перебором;
# 4. учтём, что брони стоят по-разному, а операторов мало;
# 5. проверим калибровку и увидим, во сколько обходится её отсутствие;
# 6. вспомним, что деньги приносит эффект звонка, а не риск отмены.
#
# Данные синтетические, механизм — в `course/lib/bookings.py`. Экономика звонка тоже выдумана.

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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import style
from lib.bookings import make_bookings, matrix
from lib.world import logit

style.setup()

CALL = 150        # ₽: звонок оператора вместе с дозвоном
SAVE = 0.20       # какую долю собиравшихся отменить удаётся удержать звонком
FEE = 0.12        # комиссия «Чемодана» от стоимости проживания

# %% [markdown]
# ## 1. Модель и новые брони
#
# Берём бустинг из К2: деревья глубины 2, 191 дерево, шаг 0,05. Комиссия брони — 12% от цены за ночь
# × число ночей.

# %%
train, new = make_bookings(4000, seed=1), make_bookings(20_000, seed=999)
X, y = matrix(train), train["cancel"].to_numpy()
Xn, yn, pn = matrix(new), new["cancel"].to_numpy(), new["p_true"].to_numpy()
fee = FEE * (new["price"] * new["nights"]).to_numpy()
FEE_MEAN = FEE * (train["price"] * train["nights"]).mean()


def boosting(trees=191, rate=0.05, depth=2):
    return GradientBoostingClassifier(n_estimators=trees, learning_rate=rate, max_depth=depth, min_samples_leaf=20, subsample=0.5, random_state=0)


p = boosting().fit(X, y).predict_proba(Xn)[:, 1]
p_log = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y).predict_proba(Xn)[:, 1]
print(f"новых броней {len(new)}, отмен {yn.mean():.3f}; средняя комиссия {FEE_MEAN:.0f} ₽ (медиана {np.median(fee):.0f} ₽)")
print(f"прогноз бустинга: от {p.min():.3f} до {p.max():.3f}, выше 50% — у {np.mean(p > 0.5):.3f} броней")

# %% [markdown]
# ## 2. Матрица ошибок: четыре исхода вместо одного числа
#
# Выбираем порог: звоним, если вероятность не ниже порога. Каждая бронь попадает в одну из четырёх клеток.


# %%
def confusion(p, t, cut):
    call = p >= cut
    tp, fp = int(np.sum(call & (t == 1))), int(np.sum(call & (t == 0)))
    fn, tn = int(np.sum(~call & (t == 1))), int(np.sum(~call & (t == 0)))
    return {"порог": cut, "звоним, отменил бы": tp, "звоним зря": fp, "не звоним, отменил": fn, "не звоним, не отменил": tn,
            "доля верных": (tp + tn) / len(t), "полнота": tp / (tp + fn), "точность": tp / max(tp + fp, 1), "ложные тревоги": fp / (fp + tn),
            "F1": 2 * tp / (2 * tp + fp + fn)}


STAR = CALL / (SAVE * FEE_MEAN)
print(f"порог окупаемости: {CALL} / ({SAVE} × {FEE_MEAN:.0f}) = {STAR:.3f}")
print(pd.DataFrame([confusion(p, yn, c) for c in (0.1, STAR, 0.35, 0.5, 0.7)]).round(3).T.to_string())
print(f"«никто не отменит»: доля верных {1 - yn.mean():.3f}")

# %%
fig, axes = style.figure(2, 1, size=(8.6, 5.2), sharex=True)
bins = np.arange(0, 1.001, 0.025)
for ax, mask, name, col in [(axes[0], yn == 1, "Брони, которые отменили", style.C2), (axes[1], yn == 0, "Брони, которые не отменили", style.C1)]:
    h, _ = np.histogram(p[mask], bins)
    mid = (bins[1:] + bins[:-1]) / 2
    ax.bar(mid, h, width=0.0225, color=[col if m >= STAR else style.GREY for m in mid])
    for cut, txt in [(STAR, f"порог {style.pct(STAR)}"), (0.5, "порог 50%")]:
        ax.axvline(cut, color=style.TRUTH, ls="--", lw=1.2)
        style.label(ax, cut + 0.008, ax.get_ylim()[1] * 0.92, txt)
    ax.set_ylabel("броней")
    ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
    style.title(ax, name, f"{style.fmt(mask.sum(), 0)} из 20 000; цветом — кому позвоним при пороге {style.pct(STAR)}")
axes[1].set_xlabel("вероятность отмены по модели")
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
style.save(fig, IMG / "k3_hist.png")

# %% [markdown]
# ## 3. ROC и «полнота — точность»: все пороги сразу
#
# ROC показывает для каждого порога полноту и долю ложных тревог. Площадь под ней (ROC AUC) — это
# вероятность, что случайная отменённая бронь получит балл выше, чем случайная неотменённая.

# %%
r = np.random.default_rng(0)
a, b = r.choice(p[yn == 1], 400_000), r.choice(p[yn == 0], 400_000)
print(f"AUC бустинга: по площади {roc_auc_score(yn, p):.3f}, по случайным парам {np.mean(a > b) + 0.5 * np.mean(a == b):.3f}; регрессия {roc_auc_score(yn, p_log):.3f}")
print(f"AUC после возведения вероятностей в квадрат: {roc_auc_score(yn, p**2):.3f}")

# Редкое событие: оставим только каждую десятую отмену. Модель та же, порядок броней тот же.
rare = (yn == 0) | (r.random(len(yn)) < 0.1)
print(f"редкие отмены: доля {yn[rare].mean():.3f}, AUC {roc_auc_score(yn[rare], p[rare]):.3f}")


def precision_at(t, s, recall):
    pr, rc, _ = precision_recall_curve(t, s)
    return pr[np.where(rc >= recall)[0][-1]]


for rec in (0.3, 0.6):
    print(f"точность при полноте {rec}: обычные отмены {precision_at(yn, p, rec):.3f}, редкие {precision_at(yn[rare], p[rare], rec):.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 4.7))
ax = axes[0]
ax.plot([0, 1], [0, 1], color=style.GREY, lw=1.2, ls=":")
f0, t0, th = roc_curve(yn, p)
f1, t1, _ = roc_curve(yn, p_log)
ax.plot(f0, t0, color=style.C1, label="бустинг")
ax.plot(f1, t1, color=style.C2, label="логистическая регрессия", lw=1.5)
for cut in (STAR, 0.5):
    c = confusion(p, yn, cut)
    ax.plot([c["ложные тревоги"]], [c["полнота"]], "o", color=style.INK, ms=6)
    style.label(ax, c["ложные тревоги"] + 0.03, c["полнота"] - 0.035, f"порог {style.pct(cut)}")
ax.legend(loc="lower right")
ax.set_xlabel("доля ложных тревог")
ax.set_ylabel("полнота")
style.title(ax, "ROC-кривая", "каждая точка — свой порог")
ax = axes[1]
for mask, name, col in [(np.ones(len(yn), bool), f"отмен {style.pct(yn.mean())}", style.C1), (rare, f"отмен {style.pct(yn[rare].mean(), 1)}", style.C3)]:
    pr, rc, _ = precision_recall_curve(yn[mask], p[mask])
    keep = rc > 0.02
    ax.plot(rc[keep], pr[keep], color=col, label=name)
ax.set_ylim(0, 1)
ax.legend(loc="upper right")
ax.set_xlabel("полнота")
ax.set_ylabel("точность")
style.title(ax, "Полнота и точность", "одна и та же модель, ROC AUC почти одинаковый")
for ax in axes:
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
style.save(fig, IMG / "k3_roc.png")

# %% [markdown]
# ## 4. Порог по деньгам
#
# Звонок по брони с вероятностью отмены p приносит в среднем p · 0,2 · комиссия − 150 ₽. Он окупается,
# если p > 150 / (0,2 · комиссия). Проверим формулу перебором: посчитаем прибыль на новых бронях для
# всех порогов. Пока считаем, что каждая бронь приносит среднюю комиссию.


# %%
def profit(call, value, t=yn, cost=CALL):
    """Прибыль звонков в пересчёте на 1 000 броней, ₽."""
    return float(np.sum(call * (t * SAVE * value - cost)) / len(t) * 1000)


cuts = np.arange(0.02, 0.901, 0.01)
flat = np.full(len(yn), FEE_MEAN)
money = {name: np.array([profit(s >= c, flat) for c in cuts]) for name, s in [("бустинг", p), ("логистическая регрессия", p_log), ("истинная вероятность", pn)]}
for name, m in money.items():
    print(f"{name}: лучший порог перебором {cuts[m.argmax()]:.2f}, прибыль {m.max():.0f} ₽ на 1 000 броней")
f1_cut = cuts[np.argmax([confusion(p, yn, c)["F1"] for c in cuts])]
policies = {"никому": np.zeros(len(yn)), "всем": np.ones(len(yn)), "порог 50%": p >= 0.5, f"порог по F1 ({f1_cut:.2f})": p >= f1_cut,
            f"порог окупаемости ({STAR:.3f})": p >= STAR, "то же по регрессии": p_log >= STAR, "то же по истинной вероятности": pn >= STAR}
for name, call in policies.items():
    print(f"{name:<34} звонков {np.mean(call):.3f}, прибыль {profit(call, flat):8.0f} ₽ на 1 000 броней")

print("порог по F1 не знает о цене ошибок:")
for cost in (50, 150, 400):
    c = cost / (SAVE * FEE_MEAN)
    print(f"  звонок {cost} ₽: порог окупаемости {c:.3f} → {profit(p >= c, flat, cost=cost):7.0f} ₽; порог по F1 {f1_cut:.2f} → {profit(p >= f1_cut, flat, cost=cost):7.0f} ₽ на 1 000 броней")

# %%
fig, ax = style.figure(size=(8.6, 4.5))
ax.axhline(0, color=style.GREY, lw=1)
ax.plot(cuts, money["истинная вероятность"] / 1000, color=style.TRUTH, ls="--", lw=1.4, label="истинная вероятность (потолок)")
ax.plot(cuts, money["бустинг"] / 1000, color=style.C1, label="бустинг")
ax.plot(cuts, money["логистическая регрессия"] / 1000, color=style.C2, label="логистическая регрессия")
ax.axvline(STAR, color=style.INK2, lw=1, ls=":")
style.label(ax, STAR + 0.008, -9, f"порог окупаемости {style.pct(STAR, 1)}")
ax.set_xlim(0, 0.9)
ax.set_ylim(-16, 53)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("порог: звоним, если вероятность отмены не ниже")
ax.set_ylabel("прибыль на 1 000 броней, тыс. ₽")
ax.legend(loc="upper right")
style.title(ax, "Прибыль от звонков и порог", "20 000 новых броней, комиссия у всех одинаковая")
style.save(fig, IMG / "k3_money.png")

# %% [markdown]
# ## 5. Брони стоят по-разному, а операторов мало
#
# На самом деле комиссия у броней своя. Тогда и порог у каждой свой: звоним, если
# p · 0,2 · комиссия > 150. А если звонков хватает только на 1 000 броней из 20 000, берём верх
# списка, отсортированного по ожидаемой прибыли, а не по вероятности.

# %%
gain = p * SAVE * fee - CALL
rules = {"общий порог окупаемости": p >= STAR, "свой порог у каждой брони": gain > 0}
for name, call in rules.items():
    print(f"{name:<30} звонков {np.mean(call):.3f}, прибыль {profit(call, fee):8.0f} ₽ на 1 000 броней")
K = 1000
for name, s in [("случайные", r.random(len(yn))), ("по вероятности отмены", p), ("по комиссии", fee), ("по ожидаемой прибыли", gain)]:
    call = np.zeros(len(yn), bool)
    call[np.argsort(-s)[:K]] = True
    print(f"1 000 звонков, {name:<24} отмен среди них {yn[call].mean():.3f}, средняя комиссия {fee[call].mean():6.0f} ₽, прибыль {np.sum(yn[call] * SAVE * fee[call] - CALL):9.0f} ₽")

# %% [markdown]
# ## 6. Калибровка: формула порога верит вероятностям
#
# Порог 0,23 имеет смысл, только если из броней с прогнозом 23% отменяют и правда 23%. Частый приём
# «выровнять классы» (class_weight="balanced") ломает это: модель учится на мире, где отменяют половину.
# Порядок броней почти не меняется, а вероятности — сильно. То же бывает с переобученной моделью.

# %%
later = make_bookings(3000, seed=2)           # брони следующего месяца — для калибровки
Xc, yc = matrix(later), later["cancel"].to_numpy()
w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
fits = {
    "бустинг": boosting().fit(X, y),
    "выровненные классы": boosting().fit(X, y, sample_weight=w),
    "переобученный": boosting(trees=1500, rate=0.2, depth=3).fit(X, y),
}


def reliability(p, t, k=10):
    q = np.quantile(p, np.linspace(0, 1, k + 1))
    g = np.clip(np.searchsorted(q, p, side="right") - 1, 0, k - 1)
    return np.array([p[g == i].mean() for i in range(k)]), np.array([t[g == i].mean() for i in range(k)])


def platt(score_c, t_c, score):
    """Калибровка Платта: логистическая регрессия исхода на логит прогноза."""
    z = lambda s: logit(np.clip(s, 1e-4, 1 - 1e-4)).reshape(-1, 1)
    m = LogisticRegression().fit(z(score_c), t_c)      # один признак и 3 000 броней: штраф по умолчанию незаметен
    return m.predict_proba(z(score))[:, 1], m.intercept_[0], m.coef_[0, 0]


table, curves = [], {}
for name, m in fits.items():
    s = m.predict_proba(Xn)[:, 1]
    fixed, b0, b1 = platt(m.predict_proba(Xc)[:, 1], yc, s)
    for label, q in [(name, s), (name + " + калибровка", fixed)]:
        table.append((label, roc_auc_score(yn, q), np.mean((q - yn) ** 2), q.mean(), np.mean(q >= STAR), profit(q >= STAR, flat)))
        curves[label] = reliability(q, yn)
    print(f"{name}: калибровка: сдвиг {b0:.2f}, наклон {b1:.2f}")
print(pd.DataFrame(table, columns=["модель", "AUC", "ошибка", "средний прогноз", "звоним", "прибыль на 1 000"]).round(4).to_string(index=False))
print(f"доля отмен на новых {yn.mean():.4f}")
for name in fits:
    print(name, "обещано → случилось:", " ".join(f"{a:.2f}→{b:.2f}" for a, b in zip(*curves[name])))

# %% [markdown]
# Калибровку часто сворачивают в одно число — ECE: средний по группам разрыв «обещано − случилось», с весом
# по числу броней. Проверим его на прогнозе, который откалиброван идеально: на настоящих вероятностях.

# %%
def ece(p, t, k=10):
    q = np.quantile(p, np.linspace(0, 1, k + 1))
    g = np.clip(np.searchsorted(q, p, side="right") - 1, 0, k - 1)
    return sum(abs(p[g == i].mean() - t[g == i].mean()) * np.mean(g == i) for i in range(k) if np.any(g == i))


for name, m in fits.items():
    s = m.predict_proba(Xn)[:, 1]
    print(f"ECE: {name} {ece(s, yn):.3f}, после калибровки {ece(platt(m.predict_proba(Xc)[:, 1], yc, s)[0], yn):.3f}")
ideal = new["p_true"].to_numpy()
rr = np.random.default_rng(31)
for size in (300, 1000, 3000, 20_000):
    vals = {k: np.mean([ece(ideal[i], rr.random(size) < ideal[i], k) for i in (rr.integers(0, len(ideal), size) for _ in range(200))]) for k in (10, 50)}
    print(f"идеальный прогноз, броней {size}: ECE в среднем {vals[10]:.3f} при 10 группах и {vals[50]:.3f} при 50")

# %%
fig, axes = style.figure(1, 3, size=(11, 4.0), sharey=True)
for ax, name in zip(axes, fits):
    ax.plot([0, 1], [0, 1], color=style.TRUTH, ls="--", lw=1.2)
    ax.plot(*curves[name], "o-", color=style.C2, ms=5, label="как есть")
    ax.plot(*curves[name + " + калибровка"], "o-", color=style.C1, ms=5, label="после калибровки")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("обещанная вероятность")
    auc = next(t[1] for t in table if t[0] == name)
    style.title(ax, name[0].upper() + name[1:], f"ROC AUC {style.fmt(auc, 3)}")
axes[0].set_ylabel("доля отмен на деле")
axes[0].legend(loc="upper left")
style.save(fig, IMG / "k3_calib.png")

# %% [markdown]
# ## 7. Деньги приносит эффект, а не риск
#
# До сих пор мы считали, что звонок спасает 20% отмен у всех. Сделаем мир правдоподобнее: клиенты из
# метапоиска с бесплатной отменой бронируют про запас сразу несколько отелей, и уговаривать их почти
# бесполезно (спасаем 3% отмен), а остальных удаётся удержать чаще (30%). Модель риска об этом не
# знает. Узнать можно только из эксперимента: в пилоте на 40 000 броней звоним случайной половине.

# %%
spare = lambda d: ((d["channel"] == "метапоиск") & (d["free_cancel"] == 1)).to_numpy()
true_save = lambda d: np.where(spare(d), 0.03, 0.30)
g_new = spare(new)
s_new = true_save(new)
print(f"«про запас»: {g_new.mean():.3f} броней, {yn[g_new].sum() / yn.sum():.3f} отмен; доля отмен {yn[g_new].mean():.3f} против {yn[~g_new].mean():.3f}; спасаемых в среднем {np.sum(yn * s_new) / yn.sum():.3f}")



def run_pilot(n, seed):
    """Пилот: случайной половине звоним. Возвращает для группы: отмены без звонка, эффект, 1,96·SE."""
    d = make_bookings(n, seed=seed)
    r = np.random.default_rng(seed)
    g, called = spare(d), r.random(n) < 0.5
    cancel = d["cancel"].to_numpy() == 1
    result = cancel & ~(called & (r.random(n) < true_save(d)))      # спасённые брони не отменены
    out = {}
    for name, m in [("все", np.ones(n, bool)), ("про запас", g), ("остальные", ~g)]:
        c1, c0 = result[m & called], result[m & ~called]
        out[name] = (c0.mean(), c0.mean() - c1.mean(), 1.96 * np.sqrt(c1.var() / len(c1) + c0.var() / len(c0)))
    return out


def gap(res):
    (_, d1, h1), (_, d2, h2) = res["про запас"], res["остальные"]
    return d2 - d1, np.hypot(h1, h2)


effect = run_pilot(40_000, seed=8)
est = {k: max(d / base, 0) for k, (base, d, _) in effect.items()}
for name, (base, d, h) in effect.items():
    print(f"пилот, {name:<10} отмен без звонка {base:.3f}; звонок спасает {100 * d:.1f} ± {100 * h:.1f} п.п., это {d / base:.2f} отмен")
print("истина: ", {n: round(100 * float(np.mean((pn * s_new)[g_new == (n == "про запас")])), 1) for n in ("про запас", "остальные")}, "п.п.")
print(f"разница эффектов: {100 * gap(effect)[0]:.1f} ± {100 * gap(effect)[1]:.1f} п.п.")
for n, reps in [(4000, 100), (16_000, 100), (40_000, 50)]:
    seen = [np.divide(*gap(run_pilot(n, 1000 + i))) > 1 for i in range(reps)]
    print(f"пилот на {n} броней находит разницу эффектов в {np.mean(seen):.2f} случаев")
s_hat = np.where(g_new, est["про запас"], est["остальные"])


def real_profit(call):
    return np.sum(call * (yn * s_new * fee - CALL)) / len(yn) * 1000


rules = {
    "никому": np.zeros(len(yn), bool),
    "по риску: считаем, что спасаем 20% у всех": p * SAVE * fee > CALL,
    "по риску и эффекту из пилота": p * s_hat * fee > CALL,
    "знаем всё (потолок)": pn * s_new * fee > CALL,
}
for name, call in rules.items():
    print(f"{name:<44} звонков {call.mean():.3f}, из них «про запас» {g_new[call].mean() if call.any() else 0:.3f}, прибыль {real_profit(call):8.0f} ₽ на 1 000 броней")
for name, score in [("по риску", p), ("по ожидаемой прибыли без пилота", p * SAVE * fee), ("по ожидаемой прибыли с пилотом", p * s_hat * fee)]:
    top = np.argsort(-score)[:K]
    print(f"1 000 звонков {name:<34} «про запас» {g_new[top].mean():.3f}, прибыль {np.sum(yn[top] * s_new[top] * fee[top] - CALL):9.0f} ₽")

# %%
fig, axes = style.figure(1, 2, size=(9.6, 4.0))
names = ["про запас", "остальные"]
ax = axes[0]
ax.bar(names, [effect[n][0] for n in names], width=0.5, color=[style.C2, style.C1])
for i, n in enumerate(names):
    style.label(ax, i, effect[n][0] + 0.015, style.pct(effect[n][0], 1), ha="center")
ax.set_ylim(0, 0.5)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
style.title(ax, "Риск: доля отмен без звонка", "пилот, 40 000 броней")
ax = axes[1]
ax.axhline(0, color=style.GREY, lw=1)
for i, (n, col) in enumerate(zip(names, [style.C2, style.C1])):
    ax.errorbar([i], [100 * effect[n][1]], yerr=[100 * effect[n][2]], fmt="o", color=col, ms=9, capsize=5, lw=2)
    style.label(ax, i + 0.1, 100 * effect[n][1], f"{style.fmt(100 * effect[n][1], 1)} п.п.")
    ax.plot([i - 0.12, i + 0.06], [100 * np.mean((pn * s_new)[g_new == (n == "про запас")])] * 2, color=style.TRUTH, ls="--", lw=1.4)
ax.set_xticks([0, 1], names)
ax.set_xlim(-0.5, 1.6)
ax.set_ylabel("п.п.")
style.title(ax, "Эффект: на сколько меньше отмен", "отрезок — 95%, тёмный штрих — истина")
for ax in axes:
    ax.grid(axis="x", visible=False)
style.save(fig, IMG / "k3_effect.png")

# %% [markdown]
# ## Задания
#
# 1. Операторы научились спасать 30% отмен вместо 20%. Пересчитайте порог формулой и перебором. Скольким
#    теперь стоит звонить и насколько выросла прибыль?
# 2. Каждый лишний звонок раздражает: у 2% тех, кто не собирался отменять, он сам вызывает отмену. Допишите
#    это в `profit` и найдите новый лучший порог. Выведите формулу порога для этого случая.
# 3. Обучите модель на выборке, где отмен искусственно половина (выбросьте лишние неотменённые брони),
#    и поправьте вероятности: умножьте шансы на (доля отмен в жизни / доля неотмен в жизни). Совпало ли
#    с калибровкой Платта?
# 4. Пусть у клиентов «про запас» звонок спасает не 3%, а 15% отмен (`true_save`) — вдвое меньше, чем у
#    остальных. Как часто пилот на 40 000 броней находит разницу эффектов в п.п.? Почему? Кому теперь звонить?
