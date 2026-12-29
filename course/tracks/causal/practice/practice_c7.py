"""Практика П7. g-формула, IPW и маргинальные структурные модели.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c7.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П7. g-формула, IPW и MSM
#
# В «Чемодане» есть кэшбэк 5% баллами за отели. Подключить его может любой пользователь,
# но подключают в основном активные: им чаще показывали баннер, и они чаще заходят в профиль.
# Руководство спрашивает: **что будет с повторными бронированиями, если подключить кэшбэк всем?**
#
# A/B-теста не было. Есть логи: кто подключил, сегмент, активность, число прошлых поездок,
# платформа, город — и была ли повторная бронь за 90 дней.
#
# В этой практике мы:
# 1. увидим, почему стратификация «руками» перестаёт работать, когда ковариат много;
# 2. оценим эффект параметрической g-формулой (стандартизация через модель исхода);
# 3. оценим его IP-взвешиванием через логистическую модель пропенсити и маргинальной структурной моделью;
# 4. сравним методы на одних данных — с верными и упрощёнными моделями — и добавим
#    дважды робастную оценку;
# 5. по желанию — g-оценивание.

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

from lib import style
from lib.world import logistic, make_users

style.setup()


def fit_logit(X, y, w=None, iters=50):
    """Логистическая регрессия методом Ньютона (IRLS); w — веса наблюдений (для MSM)."""
    w = np.ones(len(y)) if w is None else w
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = logistic(X @ b)
        step = np.linalg.solve(X.T @ (X * (w * p * (1 - p))[:, None]), X.T @ (w * (y - p)))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def pp(x, d=2):
    return style.fmt(100 * x, d)


# %% [markdown]
# ## 1. Мир «Чемодана» и истинный эффект
#
# Механизм данных (в симуляции мы его знаем, аналитик — нет):
#
# - `act` — активность за прошлый месяц (стандартизованная), `reg` — постоянный клиент,
#   `trips` — число поездок за прошлый год. Всё это есть в логах;
# - **кэшбэк подключают** чаще активные, постоянные и много путешествующие; кроме того, всем
#   с активностью выше 1 показывали баннер — это скачок вероятности подключения;
# - **повторная бронь за 90 дней** растёт с активностью, но не бесконечно: у самых активных
#   выходит на плато (квадратичный член). Кэшбэк сдвигает логит брони на 0,5 у новичков
#   и на 0,2 у постоянных;
# - платформа и город ни на что не влияют, но аналитик этого не знает.

# %%
N = 50_000
users = make_users(N, seed=7)
r = np.random.default_rng(76)                       # свой seed: поток make_users(seed=7) не повторяем
reg = (users["segment"] == "постоянный").to_numpy().astype(float)
act = users["activity"].to_numpy()
trips = np.minimum(r.poisson(np.exp(-0.3 + 0.6 * reg + 0.3 * act)), 8).astype(float)

ps_true = logistic(-1.6 + 0.7 * act + 0.3 * reg + 0.1 * trips + 1.5 * (act > 1))
A = (r.random(N) < ps_true).astype(float)
tau = np.where(reg == 1, 0.2, 0.5)
lin_y = -1.6 + 0.5 * reg + 0.2 * trips + 0.9 * act - 0.35 * act ** 2
p0_true, p1_true = logistic(lin_y), logistic(lin_y + tau)
Y = (r.random(N) < np.where(A == 1, p1_true, p0_true)).astype(float)

TRUE = {"EY0": p0_true.mean(), "EY1": p1_true.mean()}
TRUE["ATE"] = TRUE["EY1"] - TRUE["EY0"]
print(f"Пользователей {N}; кэшбэк подключили {style.pct(A.mean(), 1)}; повторная бронь у {style.pct(Y.mean(), 1)}")
print(f"Вероятность подключения: от {style.pct(ps_true.min(), 1)} до {style.pct(ps_true.max(), 1)}")
print(f"ИСТИНА: если кэшбэк никому — {style.pct(TRUE['EY0'], 1)}, если всем — {style.pct(TRUE['EY1'], 1)}, "
      f"эффект {pp(TRUE['ATE'])} п.п.")
for s, nm in [(0, "новички"), (1, "постоянные")]:
    m = reg == s
    print(f"   истинный эффект, {nm}: {pp((p1_true[m] - p0_true[m]).mean())} п.п.")
naive = Y[A == 1].mean() - Y[A == 0].mean()
print(f"Наивное сравнение подключивших и не подключивших: {pp(naive)} п.п.")

# %% [markdown]
# Наивная разница огромна: кэшбэк подключают активные, а они бронируют чаще и без кэшбэка.
#
# ## 2. Почему нужны модели: проклятие размерности
#
# В П2 мы стандартизовали по слоям «руками»: в каждом слое сравнивали подключивших и не
# подключивших. Аналитик не знает, какие ковариаты важны, и добавляет все. Посмотрим, сколько
# слоёв получается и сколько людей оказывается в слоях, где одной из групп почти нет.

# %%
plat = users["platform"].to_numpy()
city = users["city"].to_numpy()
trips_b = np.minimum(trips, 3).astype(int)                         # 0, 1, 2, 3+
act_dec = pd.qcut(act, 10, labels=False)
layers = [("сегмент", reg.astype(int).astype(str)),
          ("+ платформа", plat), ("+ город", city),
          ("+ поездки 0/1/2/3+", trips_b.astype(str)), ("+ активность, 10 групп", act_dec.astype(str))]
key = np.array([""] * N, dtype=object)
cells_rows = []
for name, col in layers:
    key = key + "|" + col.astype(str)
    df = pd.DataFrame({"k": key, "a": A})
    g = df.groupby("k")["a"].agg(["sum", "count"])
    g["untr"] = g["count"] - g["sum"]
    thin = (g["sum"] < 5) | (g["untr"] < 5)
    share_thin = g.loc[thin, "count"].sum() / N
    cells_rows.append((name, len(g), share_thin))
    print(f"{name:<24} слоёв {len(g):>5}; в слоях, где в одной из групп меньше 5 человек: {style.pct(share_thin, 1)} пользователей")

# %%
fig, ax = style.figure(size=(8.4, 4))
xs = np.arange(len(cells_rows))
shares = [c[2] for c in cells_rows]
ax.bar(xs, [100 * s for s in shares], color=style.C1, width=0.6)
for x, (name, ncell, sh) in zip(xs, cells_rows):
    style.label(ax, x, 100 * sh + 1.5, f"{style.pct(sh, 0)}\n{ncell} слоёв", ha="center", va="bottom")
ax.set_xticks(xs, [c[0] for c in cells_rows], rotation=0, fontsize=8.8)
ax.set_ylim(0, 100)
ax.set_ylabel("пользователей в «тонких» слоях, %")
style.title(ax, "Стратификация «руками»: сколько людей в слоях, где сравнивать не с кем",
            f"«тонкий» слой — меньше 5 человек в одной из групп; n = {style.fmt(N, 0)}")
style.save(fig, IMG / "c7_cells.png")

# %% [markdown]
# С каждой новой ковариатой слоёв всё больше, а людей в слое всё меньше. В «тонком» слое оценка
# эффекта — шум, а в пустом её нет вовсе. Модель решает эту проблему ценой допущения: она
# «одалживает» информацию у соседних слоёв, предполагая, что исход или вероятность воздействия
# меняются с ковариатами плавно и в заданной форме. Если форма задана неверно — получим смещение.
#
# ## 3. Параметрическая g-формула
#
# Шаги:
# 1. обучаем модель исхода P(Y = 1 | A, L) на всех данных;
# 2. каждому пользователю предсказываем исход дважды: «как если бы подключил» (A = 1) и
#    «как если бы не подключил» (A = 0);
# 3. усредняем предсказания по всем — это оценки E[Y^{a=1}] и E[Y^{a=0}] для нашей аудитории.
#
# Модель исхода аналитик строит «как следует»: проверил, что связь с активностью нелинейная,
# и что эффект кэшбэка у сегментов разный (взаимодействие A × сегмент).

# %%
one, zero = np.ones(N), np.zeros(N)


def X_out_full(a, reg, trips, act):
    """Модель исхода «как следует»: квадрат активности и взаимодействие кэшбэк × сегмент."""
    return np.column_stack([np.ones(len(a)), a, reg, trips, act, act ** 2, a * reg])


def X_out_simple(a, reg, trips, act):
    """Упрощённая модель исхода: всё линейно, без взаимодействия."""
    return np.column_stack([np.ones(len(a)), a, reg, trips, act])


def X_ps_full(reg, trips, act):
    """Модель пропенсити «как следует»: со скачком у активности выше 1 (баннер)."""
    return np.column_stack([np.ones(len(reg)), act, reg, trips, (act > 1).astype(float)])


def X_ps_simple(reg, trips, act):
    """Упрощённая модель пропенсити: про баннер аналитик не знает."""
    return np.column_stack([np.ones(len(reg)), act, reg, trips])


def gformula(Xf, A, Y, reg, trips, act):
    b = fit_logit(Xf(A, reg, trips, act), Y)
    n = len(A)
    m1 = logistic(Xf(np.ones(n), reg, trips, act) @ b)
    m0 = logistic(Xf(np.zeros(n), reg, trips, act) @ b)
    return m1, m0


m1, m0 = gformula(X_out_full, A, Y, reg, trips, act)
print(f"g-формула: если кэшбэк никому — {style.pct(m0.mean(), 1)}, если всем — {style.pct(m1.mean(), 1)}, "
      f"эффект {pp(m1.mean() - m0.mean())} п.п. (истина {pp(TRUE['ATE'])})")
print(f"Сейчас (как есть): {style.pct(Y.mean(), 1)}; прирост «всем против как сейчас»: {pp(m1.mean() - Y.mean())} п.п.")

# %% [markdown]
# Обратите внимание на два контраста. «Всем против никому» — средний причинный эффект.
# «Всем против как сейчас» — эффект политики относительно текущего положения: часть аудитории
# кэшбэк уже подключила, поэтому прирост меньше.
#
# ## 4. IP-взвешивание и маргинальная структурная модель
#
# Шаги:
# 1. обучаем модель пропенсити P(A = 1 | L) — логистическую регрессию;
# 2. каждому даём вес 1 / P(своё фактическое A | L). Подключившие с низкой пропенсити и
#    не подключившие с высокой «размножаются» — во взвешенной псевдопопуляции подключение
#    не зависит от L;
# 3. стабилизированные веса: в числителе P(A) вместо 1 — средний вес около 1, разброс меньше;
# 4. маргинальная структурная модель (MSM) — модель для потенциальных исходов,
#    logit P(Y^a = 1) = β0 + β1·a, оцениваем взвешенной логистической регрессией Y на A.

# %%
def ipw_weights(Xp, A, reg, trips, act, stabilized=True):
    e = logistic(Xp(reg, trips, act) @ fit_logit(Xp(reg, trips, act), A))
    num = np.where(A == 1, A.mean(), 1 - A.mean()) if stabilized else 1.0
    return num / np.where(A == 1, e, 1 - e), e


sw, e_full = ipw_weights(X_ps_full, A, reg, trips, act)
w_raw, _ = ipw_weights(X_ps_full, A, reg, trips, act, stabilized=False)
ess = sw.sum() ** 2 / (sw ** 2).sum()
print(f"Нестабилизированные веса: среднее {style.fmt(w_raw.mean())}, максимум {style.fmt(w_raw.max(), 1)}")
print(f"Стабилизированные веса: среднее {style.fmt(sw.mean())}, максимум {style.fmt(sw.max(), 1)}, "
      f"эффективный размер выборки {style.fmt(ess, 0)} из {style.fmt(N, 0)}")

# Проверка баланса: средняя активность у подключивших и не подключивших до и после взвешивания
for lab, w in [("до взвешивания", np.ones(N)), ("после взвешивания", sw)]:
    print(f"Средняя активность {lab}: подключившие {style.fmt(np.average(act[A == 1], weights=w[A == 1]))}, "
          f"не подключившие {style.fmt(np.average(act[A == 0], weights=w[A == 0]))}")

b_msm = fit_logit(np.column_stack([one, A]), Y, w=sw)
ey1_msm, ey0_msm = logistic(b_msm[0] + b_msm[1]), logistic(b_msm[0])
print(f"MSM: если никому — {style.pct(ey0_msm, 1)}, если всем — {style.pct(ey1_msm, 1)}, эффект {pp(ey1_msm - ey0_msm)} п.п.")

# MSM с модификатором: logit P(Y^a = 1 | V) = β0 + β1·a + β2·V + β3·a·V, V — сегмент.
# В числителе стабилизированного веса теперь P(A | V): модификатор должен быть и там, и в модели.
pa_v = np.where(reg == 1, A[reg == 1].mean(), A[reg == 0].mean())
sw_v = np.where(A == 1, pa_v, 1 - pa_v) / np.where(A == 1, e_full, 1 - e_full)
b_v = fit_logit(np.column_stack([one, A, reg, A * reg]), Y, w=sw_v)
for s, nm in [(0, "новички"), (1, "постоянные")]:
    eff = logistic(b_v[0] + b_v[1] + (b_v[2] + b_v[3]) * s) - logistic(b_v[0] + b_v[2] * s)
    m = reg == s
    print(f"MSM с модификатором, {nm}: {pp(eff)} п.п. (истина {pp((p1_true[m] - p0_true[m]).mean())})")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 3.9))
ax = axes[0]
bins = np.linspace(0, 1, 41)
ax.hist(e_full[A == 0], bins=bins, color=style.GREY, alpha=0.9, label="не подключили")
ax.hist(e_full[A == 1], bins=bins, color=style.C1, alpha=0.7, label="подключили")
ax.set_xlabel("оценённая пропенсити P(подключит | L)")
ax.set_ylabel("пользователей")
ax.legend(loc="upper right")
ax.set_title("Перекрытие пропенсити", fontsize=11)
ax = axes[1]
lb = np.linspace(np.log10(0.1), np.log10(max(w_raw.max(), 60)), 45)
ax.hist(np.log10(w_raw), bins=lb, color=style.GREY, alpha=0.9, label="1 / P(A | L)")
ax.hist(np.log10(sw), bins=lb, color=style.C1, alpha=0.7, label="стабилизированные")
ax.set_xticks([-1, 0, 1, np.log10(50)], ["0,1", "1", "10", "50"])
ax.set_xlabel("вес (логарифмическая шкала)")
ax.legend(loc="upper right")
ax.set_title("IP-веса", fontsize=11)
fig.suptitle("Пропенсити подключения кэшбэка и IP-веса", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"Модель пропенсити «как следует» (со скачком у баннера). Синтетические данные: n = {style.fmt(N, 0)}, seed 7 и 76.")
style.save(fig, IMG / "c7_weights.png")

# %% [markdown]
# Пропенсити покрывает почти весь отрезок от 0 до 1, и у подключивших, и у не подключивших:
# позитивность в выборке есть. Но у части людей вероятность «своего» воздействия мала, и их веса
# велики. Стабилизация не меняет оценку эффекта в модели без ковариат, но делает веса компактнее
# (среднее около 1) и честнее показывает, сколько наблюдений реально работает.
#
# ## 5. Сравнение методов на одних данных и бутстрап
#
# Теперь сравним всё вместе. Кроме моделей «как следует» возьмём упрощённые — какими их часто
# строят на практике: модель исхода линейна по активности и без взаимодействия; модель пропенсити
# не знает о баннере. И добавим **дважды робастную** оценку (AIPW): она объединяет обе модели
# и остаётся несмещённой, если верна хотя бы одна из них.
#
# Интервалы — бутстрап: 200 раз берём пользователей с возвращением и повторяем **все шаги**,
# включая обучение моделей.

# %%
def aipw(m1, m0, e, A, Y):
    return np.mean(m1 - m0 + A * (Y - m1) / e - (1 - A) * (Y - m0) / (1 - e))


def ipw_hajek(e, A, Y):
    w = np.where(A == 1, 1 / e, 1 / (1 - e))
    return np.average(Y[A == 1], weights=w[A == 1]) - np.average(Y[A == 0], weights=w[A == 0])


def all_estimates(idx):
    a, y, rg, tr, ac = A[idx], Y[idx], reg[idx], trips[idx], act[idx]
    m1f, m0f = gformula(X_out_full, a, y, rg, tr, ac)
    m1s, m0s = gformula(X_out_simple, a, y, rg, tr, ac)
    ef = logistic(X_ps_full(rg, tr, ac) @ fit_logit(X_ps_full(rg, tr, ac), a))
    es = logistic(X_ps_simple(rg, tr, ac) @ fit_logit(X_ps_simple(rg, tr, ac), a))
    return {
        "наивное сравнение": y[a == 1].mean() - y[a == 0].mean(),
        "g-формула, модель как следует": (m1f - m0f).mean(),
        "g-формула, упрощённая модель": (m1s - m0s).mean(),
        "IPW, пропенсити как следует": ipw_hajek(ef, a, y),
        "IPW, упрощённая пропенсити": ipw_hajek(es, a, y),
        "AIPW: исход упрощён, пропенсити верна": aipw(m1s, m0s, ef, a, y),
        "AIPW: исход верен, пропенсити упрощена": aipw(m1f, m0f, es, a, y),
        "AIPW: обе модели упрощены": aipw(m1s, m0s, es, a, y),
        "_EY1": m1f.mean(), "_EY0": m0f.mean(),
        "_EY1_new": m1f[rg == 0].mean(), "_EY0_new": m0f[rg == 0].mean(),
        "_EY1_reg": m1f[rg == 1].mean(), "_EY0_reg": m0f[rg == 1].mean(),
        "_now": y.mean(), "_now_new": y[rg == 0].mean(), "_now_reg": y[rg == 1].mean(),
    }


point = all_estimates(np.arange(N))
B = 200
rb = np.random.default_rng(7)
boot = pd.DataFrame([all_estimates(rb.integers(0, N, N)) for _ in range(B)])
ci = boot.quantile([0.025, 0.975])
methods = [k for k in point if not k.startswith("_")]
print(f"\nМетод                                      оценка, п.п.  95%-й бутстрап-интервал   (истина {pp(TRUE['ATE'])})")
for k in methods:
    print(f"{k:<42} {pp(point[k]):>7}       [{pp(ci.loc[0.025, k])}; {pp(ci.loc[0.975, k])}]")

# %%
fig, ax = style.figure(size=(11, 4.8))
for i, k in enumerate(methods):
    lo, hi = 100 * ci.loc[0.025, k], 100 * ci.loc[0.975, k]
    if k.startswith("наив"):
        col = style.GREY
    elif "упрощ" in k and not k.startswith("AIPW: ис") or "обе" in k:
        col = style.C2
    else:
        col = style.C1
    ax.plot([lo, hi], [i, i], color=col, lw=2.5)
    ax.plot(100 * point[k], i, "o", color=col, markersize=7)
    style.label(ax, max(hi, 100 * TRUE["ATE"]) + 0.4, i, pp(point[k], 1), ha="left")
ax.axvline(100 * TRUE["ATE"], color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, 100 * TRUE["ATE"] + 0.2, -0.75, f"истина {pp(TRUE['ATE'], 1)} п.п.", color=style.INK2, ha="left")
ax.set_yticks(range(len(methods)), methods)
ax.set_ylim(len(methods) - 0.4, -1.0)
ax.set_xlim(-2, 24)
ax.set_xlabel("эффект кэшбэка на повторную бронь за 90 дней, п.п.")
style.title(ax, "Один вопрос, восемь оценок",
            "синий — верная модель (в AIPW — хотя бы одна), оранжевый — упрощённые; 95%-е бутстрап-интервалы")
style.note(fig, f"Синтетические данные: n = {style.fmt(N, 0)}, seed 7 и 76. Истина известна только в симуляции.")
style.save(fig, IMG / "c7_compare.png")

# %% [markdown]
# Верная модель исхода → g-формула попадает в истину; верная модель пропенсити → IPW попадает.
# Упрощённые модели дают разные ответы, причём каждая ошибается по-своему: g-формула — из-за
# неверной экстраполяции исхода на «чужую» группу, IPW — из-за неучтённого скачка в подключении.
# Расхождение g-формулы и IPW на одних данных — полезный сигнал: хотя бы одна модель неверна.
# AIPW достаточно, чтобы верной была одна из двух.
#
# ## 6. Ответ руководству: «что будет, если дать кэшбэк всем»

# %%
groups = [("все", ""), ("новички", "_new"), ("постоянные", "_reg")]
print("\nДоля повторных броней за 90 дней (g-формула, 95%-й бутстрап-интервал):")
for nm, suf in groups:
    parts = []
    for lab, k in [("сейчас", "_now"), ("никому", "_EY0"), ("всем", "_EY1")]:
        parts.append(f"{lab} {style.pct(point[k + suf], 1)} [{style.pct(ci.loc[0.025, k + suf], 1)}; {style.pct(ci.loc[0.975, k + suf], 1)}]")
    print(f"  {nm:<11} " + "; ".join(parts))

fig, ax = style.figure(size=(8.6, 4))
width = 0.26
for j, (lab, k, col) in enumerate([("никому", "_EY0", style.GREY), ("сейчас", "_now", style.C3), ("всем", "_EY1", style.C1)]):
    for i, (nm, suf) in enumerate(groups):
        v = point[k + suf]
        lo, hi = ci.loc[0.025, k + suf], ci.loc[0.975, k + suf]
        x = i + (j - 1) * width
        ax.bar(x, 100 * v, width=width * 0.92, color=col)
        ax.plot([x, x], [100 * lo, 100 * hi], color=style.INK, lw=1)
        style.label(ax, x, 100 * hi + 0.6, style.fmt(100 * v, 1), ha="center", va="bottom", fontsize=8.5)
        if i == 0:
            style.label(ax, x, 1.2, lab, ha="center", va="bottom", fontsize=8.5,
                        color="white" if col != style.GREY else style.INK)
ax.set_xticks(range(3), [g[0] for g in groups])
ax.set_ylabel("повторная бронь за 90 дней, %")
ax.set_ylim(0, 45)
style.title(ax, "Повторные брони: кэшбэк никому, как сейчас и всем",
            "g-формула с моделью «как следует»; 95%-е бутстрап-интервалы")
style.note(fig, "«Сейчас» — наблюдаемая доля при текущих подключениях. Синтетические данные.")
style.save(fig, IMG / "c7_policy.png")

# %% [markdown]
# ## 7. По желанию: g-оценивание
#
# Третий g-метод. Вместо модели исхода или пропенсити для всех ковариат он строит модель
# только для **эффекта**: Y^a − Y^0 = ψ·a (структурная вложенная модель). Идея: если вычесть
# из исхода эффект кэшбэка, H(ψ) = Y − ψ·A, то при правильном ψ остаток не должен помогать
# предсказывать подключение при известных L. Для такой простой модели ψ находится в явном виде:
#
# ψ = Σ (A − e(L))·Y / Σ (A − e(L))·A, где e(L) — пропенсити.

# %%
psi = np.sum((A - e_full) * Y) / np.sum((A - e_full) * A)
print(f"g-оценивание (постоянный эффект на шкале разностей): ψ = {pp(psi)} п.п. (истина ATE {pp(TRUE['ATE'])})")
# С модификатором: Y^a − Y^0 = a·(ψ0 + ψ1·постоянный) — система из двух уравнений
Z = np.column_stack([one, reg])
M = (Z * (A - e_full)[:, None]).T @ (Z * A[:, None])
psi_v = np.linalg.solve(M, (Z * (A - e_full)[:, None]).T @ Y)
print(f"g-оценивание с модификатором: новички {pp(psi_v[0])} п.п., постоянные {pp(psi_v[0] + psi_v[1])} п.п.")

# %% [markdown]
# Эффект в нашем мире разный у разных людей: на шкале разностей он зависит и от сегмента,
# и от активности. Простая модель ψ·a предполагает один эффект на всех, поэтому ψ — не средний
# эффект, а эффект, усреднённый с бо́льшим весом там, где подключение наименее предсказуемо.
# Модель с сегментом тоже неполна: внутри сегмента эффект меняется с активностью. Мораль та же,
# что для g-формулы и IPW: g-оценивание корректно, пока верна его модель — здесь модель эффекта.
# Сильная сторона метода — воздействия во времени (П10).
#
# ## Задания
#
# 1. Уберите квадрат активности из истинной модели исхода (`- 0.35 * act ** 2`). Что стало с
#    оценкой упрощённой g-формулы и почему?
# 2. Усильте скачок у баннера (`1.5 * (act > 1)` → `3.0 * (act > 1)`). Как изменились максимальные
#    веса, эффективный размер выборки и ширина интервала IPW?
# 3. Оцените эффект политики «кэшбэк только новичкам» относительно текущего положения.
# 4. Сделайте бутстрап на 50 повторов и сравните интервалы с 200 повторами. Хватает ли 50?
