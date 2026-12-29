"""Практика Б9. Ошибки измерения, пропуски, цензурирование.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b9.py
Рисунки сохраняются в course/tracks/bayes/images/. PyMC нужен в разделах 1 и 3.
"""

# %% [markdown]
# # Б9. Ошибки измерения, пропуски, цензурирование
#
# Общая идея урока: данные — не сама величина, а результат процесса наблюдения. Если этот
# процесс шумит, теряет строки или обрывает наблюдение, его надо включить в модель.
# 1. NPS отелей по маленьким опросам: ошибка измерения в предикторе и в исходе;
# 2. пропуски в опросе: MCAR, MAR, MNAR и смещение наивной оценки;
# 3. пропуски в предикторе: восстановление внутри модели вместо удаления строк;
# 4. время до повторной покупки у когорт, которые ещё «не дозрели»: цензурирование.

# %%
import sys
import time
import warnings
from pathlib import Path


def find_root() -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parents[4]
    here = Path.cwd()
    return next((p for p in [here, *here.parents] if (p / "course" / "lib").is_dir()), here)


ROOT = find_root()
sys.path.insert(0, str(ROOT / "course"))
IMG = ROOT / "course" / "tracks" / "bayes" / "images"

import numpy as np
import pymc as pm
from scipy import optimize, special, stats

from lib import style
from lib.bayes import quap
from lib.world import logistic

style.setup()
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
T0 = time.time()
SAMPLE = dict(draws=1000, tune=1000, chains=2, cores=1, progressbar=False)


def ci(x, prob=0.89):
    a = (1 - prob) / 2
    return np.quantile(x, [a, 1 - a])


def post(idata, name):
    v = idata.posterior[name].values
    return v.reshape(-1, *v.shape[2:])


def ols(x, y, w=None):
    """Коэффициенты и стандартные ошибки линейной регрессии y ~ 1 + x (с весами w)."""
    X = np.column_stack([np.ones(len(y)), x])
    w = np.ones(len(y)) if w is None else w
    XtW = X.T * w
    coef = np.linalg.solve(XtW @ X, XtW @ y)
    res = y - X @ coef
    s2 = np.sum(w * res ** 2) / (len(y) - X.shape[1])
    return coef, np.sqrt(np.diag(s2 * np.linalg.inv(XtW @ X)))


# %% [markdown]
# ## 1. Ошибка измерения: NPS отелей по маленьким опросам
#
# У 100 отелей «Чемодан» знает долю повторных броней гостей (точно — из заказов) и NPS из
# опроса после поездки. Опрошенных у отеля от 3 до 300: NPS маленького отеля — шумная оценка
# истинного. Около 30% отелей прошли ремонт, он поднимает истинный NPS на 12 пунктов.
# Истинный NPS повышает долю повторных броней: +0,08 п.п. на пункт NPS.
#
# Два вопроса: (а) насколько повторные брони растут с NPS — NPS здесь предиктор с ошибкой;
# (б) насколько ремонт поднимает NPS — NPS здесь исход с ошибкой.

# %%
PASSIVE = 0.25
B_TRUE, C_TRUE = 0.08, 12.0


def simulate_hotels(seed, H=100):
    r = np.random.default_rng(seed)
    renov = (r.uniform(size=H) < 0.3).astype(float)
    T = np.clip(25 + C_TRUE * renov + r.normal(0, 14, H), -50, 70)          # истинный NPS
    n = np.clip(np.round(np.exp(r.normal(3.1, 0.9, H))), 3, 300).astype(int)
    p_pro, p_det = (1 - PASSIVE + T / 100) / 2, (1 - PASSIVE - T / 100) / 2
    cnt = np.array([r.multinomial(k, [a, PASSIVE, b]) for k, a, b in zip(n, p_pro, p_det)])
    nps = 100 * (cnt[:, 0] - cnt[:, 2]) / n                                  # NPS опроса
    sm = (cnt + 1) / (n[:, None] + 3)                                        # сглаженные доли
    se = 100 * np.sqrt((sm[:, 0] + sm[:, 2] - (sm[:, 0] - sm[:, 2]) ** 2) / n)
    rep = 10 + B_TRUE * (T - 30) + r.normal(0, 1.5, H)                       # повторные брони, %
    return renov, T, n, nps, se, rep


renov, T_true, n_resp, nps, se, rep = simulate_hotels(14)
H = len(nps)
print(f"Опрошенных на отель: медиана {np.median(n_resp):.0f}, от {n_resp.min()} до {n_resp.max()}; "
      f"стандартная ошибка NPS: от {se.min():.1f} до {se.max():.1f} пунктов")
rel = 1 - np.mean(se ** 2) / np.var(nps)
print(f"Разброс NPS опроса между отелями: sd {nps.std():.1f}; доля «настоящего» разброса ≈ {rel:.2f}")

# Наивно: регрессия на NPS опроса как на точную величину
(c_naive, s_naive) = ols(nps, rep)
big = n_resp >= 50
(c_big, s_big) = ols(nps[big], rep[big])
(c_rn, s_rn) = ols(renov, nps)

with pm.Model() as m_me:
    a_T = pm.Normal("a_T", 25, 20)
    c = pm.Normal("c", 0, 20)                                   # эффект ремонта на истинный NPS
    sd_T = pm.HalfNormal("sd_T", 30)
    zT = pm.Normal("zT", 0, 1, shape=H)
    T_lat = pm.Deterministic("T", a_T + c * renov + sd_T * zT)  # истинный NPS — неизвестный параметр
    pm.Normal("nps", T_lat, se, observed=nps)                   # опрос = истина + шум известной величины
    a = pm.Normal("a", 10, 5)
    b = pm.Normal("b", 0, 0.2)
    s = pm.HalfNormal("s", 3)
    pm.Normal("rep", a + b * (T_lat - 30), s, observed=rep)
    id_me = pm.sample(**SAMPLE, random_seed=14)
b_s, c_s = post(id_me, "b"), post(id_me, "c")
T_hat = post(id_me, "T").mean(axis=0)
print(f"Дивергенций: {int(id_me.sample_stats['diverging'].values.sum())}")

Z = 1.598
print("\n(а) +1 пункт NPS → повторные брони, п.п. (истина 0,08):")
print(f"  наивно, NPS опроса как точный        {c_naive[1]:.3f}  [{c_naive[1] - Z * s_naive[1]:.3f}; {c_naive[1] + Z * s_naive[1]:.3f}]")
print(f"  только отели с ≥ 50 опрошенными ({big.sum():2d}) {c_big[1]:.3f}  [{c_big[1] - Z * s_big[1]:.3f}; {c_big[1] + Z * s_big[1]:.3f}]")
print(f"  модель с ошибкой измерения           {b_s.mean():.3f}  [{ci(b_s)[0]:.3f}; {ci(b_s)[1]:.3f}]")
print(f"  Наивная оценка занижена в {b_s.mean() / c_naive[1]:.1f} раза относительно модели")
print("(б) ремонт → NPS, пунктов (истина 12):")
print(f"  наивно, все отели с равным весом     {c_rn[1]:.1f}  [{c_rn[1] - Z * s_rn[1]:.1f}; {c_rn[1] + Z * s_rn[1]:.1f}]")
print(f"  модель с ошибкой измерения           {c_s.mean():.1f}  [{ci(c_s)[0]:.1f}; {ci(c_s)[1]:.1f}]")

# Повторим симуляцию 300 раз: что происходит в среднем
reps = []
for sd in range(1000, 1300):
    rv, _, _, ns, sv, rp = simulate_hotels(sd)
    cn, _ = ols(ns, rp)
    ce, _ = ols(rv, ns)
    resid_var = np.var(ns - ce[0] - ce[1] * rv) - np.mean(sv ** 2)          # разброс истинного NPS
    cw, _ = ols(rv, ns, w=1 / (max(resid_var, 1.0) + sv ** 2))              # веса по точности опроса
    reps.append([cn[1], ce[1], cw[1]])
reps = np.array(reps)
print(f"\n300 повторов симуляции: наивный наклон в среднем {reps[:, 0].mean():.3f} (истина 0,08); "
      f"эффект ремонта: без весов {reps[:, 1].mean():.1f} ± {reps[:, 1].std():.1f}, "
      f"с весами по точности {reps[:, 2].mean():.1f} ± {reps[:, 2].std():.1f}")

# %%
fig, axes = style.figure(1, 2, size=(11.5, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axes[0]
ax.errorbar(nps, rep, xerr=se, fmt="none", ecolor=style.GREY_LIGHT, elinewidth=0.8, zorder=1)
ax.scatter(nps, rep, s=10 + 40 * np.sqrt(n_resp / n_resp.max()), facecolor="white", edgecolor=style.INK2, lw=0.8, zorder=2)
ax.scatter(T_hat, rep, s=12, color=style.C1, zorder=3)
xs = np.linspace(-60, 90, 2)
ax.plot(xs, c_naive[0] + c_naive[1] * xs, color=style.C2, lw=2)
ax.plot(xs, post(id_me, "a").mean() + b_s.mean() * (xs - 30), color=style.C1, lw=2)
ax.plot(xs, 10 + B_TRUE * (xs - 30), color=style.TRUTH, ls=":", lw=1.4)
ax.set_xlim(-60, 90)
style.label(ax, -57, rep.max(), "белые — NPS опроса (усы ±1 ст. ошибка),\nсиние — оценка истинного NPS моделью;\nоранжевая прямая — наивная,\nсиняя — модель, пунктир — истина", va="top")
ax.set_xlabel("NPS отеля, пунктов")
ax.set_ylabel("доля повторных броней, %")
style.title(ax, "Шум в предикторе уплощает прямую", f"{H} отелей; размер точки — число опрошенных")

ax = axes[1]
rows = [("наивно", c_naive[1], c_naive[1] - Z * s_naive[1], c_naive[1] + Z * s_naive[1], style.C2),
        (f"только ≥ 50 опрошенных", c_big[1], c_big[1] - Z * s_big[1], c_big[1] + Z * s_big[1], style.GREY),
        ("модель с ошибкой\nизмерения", b_s.mean(), *ci(b_s), style.C1)]
for i, (name, m, lo, hi, col) in enumerate(rows):
    yy = len(rows) - 1 - i
    ax.plot([lo, hi], [yy, yy], color=col, lw=5, solid_capstyle="butt")
    ax.scatter(m, yy, color="white", edgecolor=col, s=50, lw=2, zorder=3)
    style.label(ax, hi + 0.004, yy, style.fmt(m, 3))
ax.axvline(B_TRUE, color=style.TRUTH, ls=":", lw=1.4)
ax.set_yticks(range(len(rows)), [r_[0] for r_ in rows][::-1])
ax.set_xlim(0, 0.16)
ax.set_xlabel("+1 пункт NPS → повторные брони, п.п.")
style.title(ax, "Оценки наклона, 89%-е интервалы", "пунктир — истина 0,08")
style.note(fig, "Данные синтетические; истинный NPS отелей известен только в симуляции.")
style.save(fig, IMG / "b9_measurement.png")

# %% [markdown]
# Шум в предикторе не просто расширяет интервал — он *занижает* наклон: часть разброса
# NPS опроса — шум, который с повторными бронями не связан. Отбросить маленькие отели
# помогает отчасти, но выбрасывает данные. Модель считает истинный NPS неизвестным
# параметром, а опрос — его зашумлённым измерением с известной ошибкой.
#
# ## 2. Пропуски: MCAR, MAR, MNAR
#
# После поездки «Чемодан» просит оценить её от 0 до 10. Отвечает около 30%. Мы хотим знать
# среднюю оценку всех путешественников. Число поездок за год известно для всех. Три
# механизма пропуска:
# - MCAR — отвечают случайные 30%;
# - MAR — чаще отвечают те, кто ездит часто (а они в среднем довольнее): пропуск зависит
#   от того, что мы видим;
# - MNAR — чаще отвечают довольные: пропуск зависит от самой оценки, которой мы не видим.

# %%
r = np.random.default_rng(19)
N2 = 20_000
trips = 1 + r.poisson(1.5, N2)
sat = np.clip(6.8 + 0.35 * (trips - 2.5) + r.normal(0, 1.6, N2), 0, 10)
TRUTH_SAT = sat.mean()
RESP = 0.30


def response_prob(mech, a):
    if mech == "MCAR":
        return np.full(N2, logistic(a))
    if mech == "MAR":
        return logistic(a + 0.7 * (trips - 2.5))
    return logistic(a + 0.6 * (sat - 6.8))


strata = np.minimum(trips, 6)
pop_share = np.array([np.mean(strata == k) for k in range(1, 7)])
MECH = ["MCAR", "MAR", "MNAR"]
res2 = {}
print(f"Истинная средняя оценка всех путешественников: {TRUTH_SAT:.2f}")
print("механизм  ответили  наивно  с поправкой на поездки")
for mech in MECH:
    a0 = optimize.brentq(lambda a: response_prob(mech, a).mean() - RESP, -10, 10)
    resp = r.uniform(size=N2) < response_prob(mech, a0)
    naive = sat[resp].mean()
    by_k = np.array([sat[resp & (strata == k)].mean() for k in range(1, 7)])
    corrected = np.sum(pop_share * by_k)                           # перевзвешивание по числу поездок
    res2[mech] = (resp, naive, corrected)
    print(f"{mech:<8}  {resp.mean():8.1%}  {naive:6.2f}  {corrected:6.2f}   "
          f"(смещение {naive - TRUTH_SAT:+.2f} и {corrected - TRUTH_SAT:+.2f})")

resp_mnar, _, corr_mnar = res2["MNAR"]
share_non = 1 - resp_mnar.mean()
delta_need = (TRUTH_SAT - corr_mnar) / share_non
print(f"MNAR: чтобы прийти к истине, нужно допустить, что неответившие в среднем на "
      f"{-delta_need:.2f} балла ниже ответивших с тем же числом поездок")
for d in [0.0, -0.25, -0.5, -0.75]:
    print(f"  допущение δ = {d:+.2f} → оценка {corr_mnar + share_non * d:.2f}")

# %%
fig, axes = style.figure(1, 2, size=(11.5, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
cols = {"MCAR": style.C3, "MAR": style.C1, "MNAR": style.C2}
edges = np.quantile(sat, np.linspace(0, 1, 11))
mid = 0.5 * (edges[1:] + edges[:-1])
ax = axes[0]
for mech in MECH:
    resp = res2[mech][0]
    rate = [resp[(sat >= lo) & (sat <= hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    ax.plot(mid, rate, "o-", color=cols[mech], lw=2, ms=4)
    style.label(ax, mid[-1] + 0.15, rate[-1], mech, va="center")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlim(mid[0] - 0.5, mid[-1] + 1.3)
ax.set_xlabel("истинная оценка поездки (среднее по децилю)")
ax.set_ylabel("доля ответивших")
style.title(ax, "Кто отвечает на опрос", "MAR связан с оценкой через число поездок")

ax = axes[1]
for i, mech in enumerate(MECH):
    _, naive, corrected = res2[mech]
    yy = len(MECH) - 1 - i
    ax.scatter(naive, yy, s=70, facecolor="white", edgecolor=cols[mech], lw=2, zorder=3)
    ax.scatter(corrected, yy, s=70, color=cols[mech], zorder=3)
    ax.annotate("", xy=(corrected, yy), xytext=(naive, yy), arrowprops=dict(arrowstyle="->", color=style.GREY))
ax.axvline(TRUTH_SAT, color=style.TRUTH, ls=":", lw=1.4)
ax.set_yticks(range(len(MECH)), MECH[::-1])
ax.set_ylim(-0.6, 2.9)
style.label(ax, TRUTH_SAT + 0.01, 2.55, "истина", va="center")
ax.set_xlabel("средняя оценка поездки")
style.title(ax, "Наивно → с поправкой на поездки", "пустой кружок — среднее ответивших")
style.note(fig, f"Данные синтетические: {N2:,} поездок, отвечает около 30%.".replace(",", " ", 1))
style.save(fig, IMG / "b9_missing.png")

# %% [markdown]
# При MCAR среднее ответивших несмещённое — просто данных меньше. При MAR оно смещено, но
# смещение снимается поправкой на то, от чего зависит ответ (здесь — перевзвешиванием по
# числу поездок). При MNAR поправка на наблюдаемое помогает лишь частично: остаток смещения
# данными не устраняется, нужно явное допущение и анализ чувствительности.
#
# ## 3. Пропуски в предикторе: восстановление внутри модели
#
# Связь возраста клиента и трат на отели за год. Траты известны всем, возраст — только тем,
# кто заполнил профиль. Профиль чаще пропускают клиенты с маленькими тратами (новички).
# Пропуск зависит от наблюдаемых трат — это MAR.

# %%
r = np.random.default_rng(31)
N3 = 500
SLOPE_TRUE = 0.6
age = r.normal(36, 9, N3)
spend = 40 + SLOPE_TRUE * (age - 36) + r.normal(0, 9, N3)                # тыс. ₽ в год
miss = r.uniform(size=N3) < logistic(-0.5 - 0.15 * (spend - 40))
print(f"Возраст не заполнен у {miss.sum()} из {N3} ({miss.mean():.0%})")

(c_cc, s_cc) = ols(age[~miss], spend[~miss])                              # удалить строки
age_mi = np.where(miss, age[~miss].mean(), age)
(c_mi, s_mi) = ols(age_mi, spend)                                         # заполнить средним

order = np.argsort(miss, kind="stable")                                   # сначала заполненные
age_o, spend_o, n_obs3 = age[order], spend[order], int((~miss).sum())
with pm.Model() as m_imp:
    mu_age = pm.Normal("mu_age", 35, 10)
    sd_age = pm.HalfNormal("sd_age", 15)
    pm.Normal("age_obs", mu_age, sd_age, observed=age_o[:n_obs3])
    age_mis = pm.Normal("age_mis", mu_age, sd_age, shape=N3 - n_obs3)    # пропуски — параметры
    age_all = pm.math.concatenate([age_o[:n_obs3], age_mis])
    a3 = pm.Normal("a", 40, 10)
    b3 = pm.Normal("b", 0, 1)
    s3 = pm.HalfNormal("s", 15)
    pm.Normal("spend", a3 + b3 * (age_all - 36), s3, observed=spend_o)
    id_imp = pm.sample(**SAMPLE, random_seed=31)
b3_s, mu_s = post(id_imp, "b"), post(id_imp, "mu_age")
print(f"Дивергенций: {int(id_imp.sample_stats['diverging'].values.sum())}")
print("\n+1 год возраста → траты, тыс. ₽ (истина 0,6); средний возраст клиентов (истина по выборке "
      f"{age.mean():.1f}):")
print(f"  удалить строки с пропуском   {c_cc[1]:.2f}  [{c_cc[1] - Z * s_cc[1]:.2f}; {c_cc[1] + Z * s_cc[1]:.2f}]   "
      f"возраст {age[~miss].mean():.1f}")
print(f"  заполнить средним            {c_mi[1]:.2f}  [{c_mi[1] - Z * s_mi[1]:.2f}; {c_mi[1] + Z * s_mi[1]:.2f}]   "
      f"возраст {age_mi.mean():.1f}")
print(f"  восстановить внутри модели   {b3_s.mean():.2f}  [{ci(b3_s)[0]:.2f}; {ci(b3_s)[1]:.2f}]   "
      f"возраст {mu_s.mean():.1f} [{ci(mu_s)[0]:.1f}; {ci(mu_s)[1]:.1f}]")
(c_full, s_full) = ols(age, spend)
print(f"  если бы возраст знали у всех {c_full[1]:.2f}  [{c_full[1] - Z * s_full[1]:.2f}; {c_full[1] + Z * s_full[1]:.2f}]")

# %%
fig, axes = style.figure(1, 2, size=(11.5, 4.3), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
age_mis_draw = post(id_imp, "age_mis")[0]                                # одна выборка из апостериора
ax.scatter(age[~miss], spend[~miss], s=10, color=style.GREY, zorder=1)
ax.scatter(age_mis_draw, spend_o[n_obs3:], s=14, facecolor="white", edgecolor=style.C2, lw=0.9, zorder=2)
xs = np.linspace(10, 62, 2)
ax.plot(xs, c_cc[0] + c_cc[1] * xs, color=style.GREY, lw=1.8, ls="--")
ax.plot(xs, post(id_imp, "a").mean() + b3_s.mean() * (xs - 36), color=style.C1, lw=2)
ax.plot(xs, 40 + SLOPE_TRUE * (xs - 36), color=style.TRUTH, ls=":", lw=1.4)
style.label(ax, 70, 1, "серые — возраст известен,\nоранжевые — одна выборка восстановленного;\nсиняя прямая — модель,\nсерый пунктир — без строк с пропуском", ha="right", va="bottom")
ax.set_xlabel("возраст, лет")
ax.set_ylabel("траты на отели за год, тыс. ₽")
style.title(ax, "Пропуски чаще у тех, кто мало тратит", f"{N3} клиентов, возраст не заполнен у {miss.mean():.0%}")

ax = axes[1]
rows = [("удалить строки", c_cc[1], c_cc[1] - Z * s_cc[1], c_cc[1] + Z * s_cc[1], style.GREY),
        ("заполнить средним", c_mi[1], c_mi[1] - Z * s_mi[1], c_mi[1] + Z * s_mi[1], style.GREY),
        ("восстановить\nвнутри модели", b3_s.mean(), *ci(b3_s), style.C1)]
for i, (name, m, lo, hi, col) in enumerate(rows):
    yy = len(rows) - 1 - i
    ax.plot([lo, hi], [yy, yy], color=col, lw=5, solid_capstyle="butt")
    ax.scatter(m, yy, color="white", edgecolor=col, s=50, lw=2, zorder=3)
    style.label(ax, hi + 0.015, yy, style.fmt(m, 2))
ax.axvline(SLOPE_TRUE, color=style.TRUTH, ls=":", lw=1.4)
ax.set_yticks(range(len(rows)), [r_[0] for r_ in rows][::-1])
ax.set_xlim(0.2, 0.95)
ax.set_xlabel("+1 год возраста → траты, тыс. ₽")
style.title(ax, "Оценки наклона, 89%-е интервалы", "пунктир — истина 0,6")
style.note(fig, "Данные синтетические: пропуск возраста зависит от трат (MAR).")
style.save(fig, IMG / "b9_impute.png")

# %% [markdown]
# Удаляя строки, мы отбираем клиентов по тратам, то есть по исходу, — и наклон уплощается.
# Заполнение средним даёт тот же наклон, но с притворно узким интервалом: будто данных
# больше. Модель восстанавливает каждый пропущенный возраст как параметр: его подсказывают
# и распределение возраста, и траты клиента. Строки не теряются, отбор по исходу исчезает.
#
# ## 4. Цензурирование: время до повторной покупки
#
# Первые покупки — последние 330 дней. Для каждого клиента знаем, вернулся ли он к сегодняшнему
# дню и когда. У тех, кто пришёл месяц назад, вторая покупка просто ещё не успела случиться:
# это **цензурированное** наблюдение — известно только, что время до повтора больше,
# чем прошло.

# %%
r = np.random.default_rng(39)
N4 = 3000
K_TRUE, SCALE_TRUE = 0.8, 200.0                                  # Вейбулл: форма и масштаб, дни
follow = r.uniform(0, 330, N4)                                   # дней от первой покупки до сегодня
t_true = SCALE_TRUE * r.weibull(K_TRUE, N4)
event = t_true <= follow
t_obs = np.minimum(t_true, follow)
cohort = ((330 - follow) // 30).astype(int)                      # 0 — самая старая когорта


def weib_cdf(t, k, lam):
    return 1 - np.exp(-(t / lam) ** k)


def true_mean():
    return SCALE_TRUE * special.gamma(1 + 1 / K_TRUE)


print(f"Клиентов: {N4}; уже вернулись: {event.sum()} ({event.mean():.1%}); цензурированы: {(~event).sum()}")
print(f"Истина: медиана {SCALE_TRUE * np.log(2) ** (1 / K_TRUE):.0f} дн., вернутся за 180 дней "
      f"{weib_cdf(180, K_TRUE, SCALE_TRUE):.1%}, за 365 дней {weib_cdf(365, K_TRUE, SCALE_TRUE):.1%}")

# Наивные ответы
print(f"Наивно: среднее время до повтора у вернувшихся {t_obs[event].mean():.0f} дн. (истинное среднее {true_mean():.0f})")
print(f"Наивно: доля вернувшихся среди всех {event.mean():.1%}")
mature = follow >= 180
print(f"Только «дозревшие» когорты (≥ 180 дней, {mature.sum()} клиентов): вернулись за 180 дней "
      f"{np.mean(t_true[mature] <= 180):.1%}")


def neg_log_post(th, use_censored=True):
    k, lam = np.exp(th)
    z = t_obs / lam
    ll_event = np.log(k) - np.log(lam) + (k - 1) * np.log(z[event]) - z[event] ** k   # плотность
    ll_cens = -z[~event] ** k                                                          # log S(t)
    lp = stats.norm.logpdf(th[0], 0, 1) + stats.norm.logpdf(th[1], np.log(180), 1)
    return -(ll_event.sum() + (ll_cens.sum() if use_censored else 0) + lp)


q_cens = quap(neg_log_post, [0.0, np.log(150)], ["log k", "log λ"])
q_naive = quap(lambda th: neg_log_post(th, use_censored=False), [0.0, np.log(150)], ["log k", "log λ"])
for name, q in [("модель с цензурированием", q_cens), ("Вейбулл только по вернувшимся", q_naive)]:
    sm_ = q.sample(20_000, seed=4)
    k_s, lam_s = np.exp(sm_["log k"]), np.exp(sm_["log λ"])
    med = lam_s * np.log(2) ** (1 / k_s)
    p180, p365 = weib_cdf(180, k_s, lam_s), weib_cdf(365, k_s, lam_s)
    print(f"{name}: k = {k_s.mean():.2f}, λ = {lam_s.mean():.0f}; медиана {med.mean():.0f} дн. "
          f"[{ci(med)[0]:.0f}; {ci(med)[1]:.0f}]; за 180 дней {p180.mean():.1%} [{ci(p180)[0]:.1%}; {ci(p180)[1]:.1%}]; "
          f"за 365 дней {p365.mean():.1%} [{ci(p365)[0]:.1%}; {ci(p365)[1]:.1%}]")
    if name.startswith("модель"):
        k_c, lam_c, p365_c = k_s, lam_s, p365

MARGIN = 2500
print(f"\nМаржа повторного заказа {MARGIN} ₽ → ожидаемая маржа повторов за год на нового клиента:")
print(f"  наивно (доля вернувшихся сейчас): {event.mean() * MARGIN:.0f} ₽; модель: {p365_c.mean() * MARGIN:.0f} ₽ "
      f"[{ci(p365_c)[0] * MARGIN:.0f}; {ci(p365_c)[1] * MARGIN:.0f}]; истина {weib_cdf(365, K_TRUE, SCALE_TRUE) * MARGIN:.0f} ₽")

print("\nКогорты: вернулись к сегодняшнему дню — факт и модель")
for c_ in [0, 3, 6, 9, 10]:
    m = cohort == c_
    pred = weib_cdf(follow[m][:, None], k_c[None, :2000], lam_c[None, :2000]).mean()
    print(f"  когорта {c_ + 1:2d}: {m.sum():4d} клиентов, прошло {follow[m].mean():3.0f} дн. в среднем, "
          f"вернулись {event[m].mean():.1%}, модель {pred:.1%}")

# %%
km_t = np.sort(np.unique(t_obs[event]))
at_risk = np.array([(t_obs >= t).sum() for t in km_t])
d = np.array([((t_obs == t) & event).sum() for t in km_t])
km_s = np.cumprod(1 - d / at_risk)                               # Каплан — Мейер

fig, axes = style.figure(1, 2, size=(11.5, 4.5), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
show = np.sort(r.choice(N4, 36, replace=False))
show = show[np.argsort(-follow[show])]
for i, j in enumerate(show):
    start = 330 - follow[j]
    if event[j]:
        ax.plot([start, start + t_obs[j]], [i, i], color=style.C1, lw=1.4)
        ax.scatter(start + t_obs[j], i, color=style.C1, s=16, zorder=3)
    else:
        ax.plot([start, 330], [i, i], color=style.GREY, lw=1.4)
        ax.scatter(330, i, facecolor="white", edgecolor=style.INK2, s=16, zorder=3, lw=0.9)
ax.axvline(330, color=style.INK2, lw=1)
style.label(ax, 326, len(show) + 0.3, "сегодня", ha="right", va="bottom")
ax.set_ylim(-1, len(show) + 2)
ax.set_yticks([])
ax.set_xlabel("день с начала наблюдения")
ax.set_ylabel("клиенты, снизу — старшие когорты")
style.title(ax, "Кто уже вернулся, а кто ещё нет", "синие — повтор, белые — цензурированы")

ax = axes[1]
tt = np.linspace(1, 400, 200)
surv = 1 - weib_cdf(tt[:, None], k_c[None, :4000], lam_c[None, :4000])
ax.fill_between(tt, *np.quantile(surv, [0.055, 0.945], axis=1), color=style.C1, alpha=0.25, lw=0)
ax.plot(tt, surv.mean(axis=1), color=style.C1, lw=2)
ax.step(np.r_[0, km_t], np.r_[1, km_s], where="post", color=style.GREY, lw=1.2)
sm_n = q_naive.sample(4000, seed=4)
surv_n = 1 - weib_cdf(tt[:, None], np.exp(sm_n["log k"])[None, :], np.exp(sm_n["log λ"])[None, :])
ax.plot(tt, surv_n.mean(axis=1), color=style.C2, lw=2)
ax.plot(tt, 1 - weib_cdf(tt, K_TRUE, SCALE_TRUE), color=style.TRUTH, ls=":", lw=1.4)
ax.axvline(330, color=style.GREY_LIGHT, lw=1)
style.label(ax, 395, 0.6, "синяя — модель с цензурированием,\nсерая ступенька — Каплан — Мейер,\nоранжевая — только вернувшиеся,\nпунктир — истина", ha="right", va="bottom")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, 1.02)
ax.set_xlabel("дней после первой покупки")
ax.set_ylabel("ещё не вернулись")
style.title(ax, "Кривая «ещё не вернулись»", "после 330 дней — экстраполяция модели")
style.note(fig, f"Данные синтетические: {N4:,} клиентов, время до повтора — Вейбулл с формой 0,8.".replace(",", " ", 1))
style.save(fig, IMG / "b9_censoring.png")

print(f"\nВся практика: {time.time() - T0:.0f} с")

# %% [markdown]
# Если выбросить цензурированных или считать их «не вернувшимися», время до повтора
# занижается или доля вернувшихся недооценивается — тем сильнее, чем моложе когорты.
# Правдоподобие с цензурированием использует всех: вернувшиеся вносят плотность f(t),
# цензурированные — вероятность S(t) «ещё не вернулся к этому дню».
#
# ## Задания
#
# 1. В разделе 1 увеличьте число опрошенных в десять раз (`n * 10`). Что стало с разрывом
#    между наивным наклоном и моделью? Почему?
# 2. В разделе 2 сделайте MNAR обратным: чаще отвечают недовольные (`-0.6` вместо `0.6`).
#    Куда сместилась наивная оценка и помогает ли поправка на поездки?
# 3. В разделе 3 сделайте пропуск зависящим от самого возраста (`age` вместо `spend`
#    в вероятности пропуска). Это уже MNAR для возраста. Что стало с моделью?
# 4. В разделе 4 оставьте только три последних месяца первых покупок. Насколько расширился
#    интервал для доли вернувшихся за 365 дней и почему?
