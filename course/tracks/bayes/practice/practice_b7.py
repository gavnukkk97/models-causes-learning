"""Практика Б7. GLM: доли, счётчики, лишние нули и оценки 1–5.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b7.py
Рисунки сохраняются в course/tracks/bayes/images/. PyMC нужен только для сверки в разделе 4.
"""

# %% [markdown]
# # Б7. GLM: счётчики, доли, оценки, нули
#
# Метрики «Чемодана» редко бывают нормальными: отмена брони — да/нет, брони отеля за
# день — целое число, покупки за год — часто ноль, оценка поездки — от 1 до 5. Обобщённая
# линейная модель (GLM) берёт распределение под тип метрики, а линейную часть «вешает» на
# его параметр через функцию связи.
#
# В этой практике мы:
# 1. посмотрим, как функция связи превращает один и тот же коэффициент в разные эффекты
#    в процентных пунктах;
# 2. построим биномиальную регрессию отмен по тарифу и глубине бронирования;
# 3. построим пуассоновскую регрессию броней отеля в день и увидим сверхдисперсию;
# 4. разберём модель с лишними нулями для покупок за год;
# 5. коротко — порядковую модель для оценок 1–5.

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
IMG = ROOT / "course" / "tracks" / "bayes" / "images"

import numpy as np
from scipy import stats
from scipy.special import expit, gammaln, log1p

from lib import style
from lib.bayes import quap
from lib.world import logistic

style.setup()


def ci(x, prob=0.89):
    """Перцентильный интервал выборки."""
    a = (1 - prob) / 2
    return np.quantile(x, [a, 1 - a])


# %% [markdown]
# ## 1. Функция связи: один коэффициент — разные эффекты
#
# В логистической модели доля p = logistic(α + β·x). Коэффициент β живёт на шкале логита:
# он одинаково сдвигает логарифм шансов при любой базовой доле. Но в процентных пунктах
# тот же сдвиг даёт разный эффект: у края шкалы (5%) — маленький, в середине (50%) — большой.

# %%
BETA_DEMO = 0.8
for base in [0.05, 0.20, 0.50, 0.90]:
    new = logistic(np.log(base / (1 - base)) + BETA_DEMO)
    print(f"базовая доля {base:4.0%}: +{BETA_DEMO} на логите → {new:5.1%}, эффект {100 * (new - base):+5.1f} п.п., "
          f"отношение шансов {np.exp(BETA_DEMO):.2f}")
for base in [0.5, 2, 8]:
    print(f"базовые {base:>3} брони в день: +0,2 на логарифме → {base * np.exp(0.2):.2f}, "
          f"эффект {base * (np.exp(0.2) - 1):+.2f} брони в день (+{np.exp(0.2) - 1:.0%})")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.2))
ax = axes[0]
z = np.linspace(-5, 4, 300)
ax.plot(z, logistic(z), color=style.GREY, lw=2)
for base, col in [(0.05, style.C1), (0.20, style.C2), (0.50, style.C3)]:
    z0 = np.log(base / (1 - base))
    p1 = logistic(z0 + BETA_DEMO)
    ax.annotate("", xy=(z0 + BETA_DEMO, p1), xytext=(z0, base),
                arrowprops=dict(arrowstyle="->", color=col, lw=2.2))
    ax.scatter([z0], [base], color=col, s=30, zorder=3)
    style.label(ax, z0 + BETA_DEMO + 0.15, (base + p1) / 2,
                f"{style.pct(base)} → {style.pct(p1, 1)}: {style.fmt(100 * (p1 - base), 1)} п.п.", ha="left")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("линейный предиктор α + β·x (шкала логита)")
ax.set_ylabel("доля p")
style.title(ax, "Один и тот же сдвиг +0,8 на логите", "стрелки одинаковой длины по горизонтали")

ax = axes[1]
bases = np.linspace(0.005, 0.995, 400)
for beta, col in [(0.4, style.C1), (0.8, style.C2)]:
    eff = logistic(np.log(bases / (1 - bases)) + beta) - bases
    ax.plot(bases, 100 * eff, color=col)
    i = np.argmax(eff)
    style.label(ax, bases[i], 100 * eff[i] + 0.8, f"β = {style.fmt(beta, 1)}", ha="center", va="bottom")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("базовая доля")
ax.set_ylabel("эффект, п.п.")
ax.set_ylim(0, 23)
style.title(ax, "Эффект в процентных пунктах зависит от базы", "сильнее всего в середине шкалы, слабее всего у краёв")
style.save(fig, IMG / "b7_link.png")

# %% [markdown]
# Вывод для отчёта: коэффициент логистической модели нельзя прочитать как «+X п.п.» —
# его надо перевести в доли **при конкретной базе**, а лучше — пересчитать по выборкам
# апостериора для реальных клиентов.
#
# ## 2. Биномиальная регрессия: отмены по тарифу
#
# Три тарифа: невозвратный, стандартный (бесплатная отмена за 3 дня) и гибкий (бесплатная
# отмена до заезда). Отмена тем вероятнее, чем раньше забронировали. Механизм данных:

# %%
r = np.random.default_rng(7)
TARIFFS = ["невозвратный", "стандартный", "гибкий"]
TRUE_ALPHA = np.array([-3.0, -1.6, -0.9])      # логит отмены при глубине 30 дней
TRUE_BETA = 0.35                                # +0,35 логита за каждые 30 дней глубины
N_B = 3000
tariff = r.choice(3, size=N_B, p=[0.25, 0.5, 0.25])
lead = r.gamma(2.0, 18.0, size=N_B).round()     # глубина бронирования, дней; в среднем ~36
lead30 = (lead - 30) / 30                       # в «месяцах» от 30 дней
cancel = r.random(N_B) < logistic(TRUE_ALPHA[tariff] + TRUE_BETA * lead30)
for k, name in enumerate(TARIFFS):
    m = tariff == k
    print(f"{name:<13} броней {m.sum():5d}, отменено {cancel[m].mean():.1%}")
print(f"медианная глубина бронирования: {np.median(lead):.0f} дней")


def nlp_binom(th):
    a, b = th[:3], th[3]
    eta = a[tariff] + b * lead30
    ll = np.sum(cancel * eta - np.logaddexp(0, eta))           # логарифм бернуллиевского правдоподобия
    lp = np.sum(stats.norm.logpdf(a, -1.5, 1.5)) + stats.norm.logpdf(b, 0, 0.5)
    return -(ll + lp)


qb = quap(nlp_binom, np.zeros(4), ["α_невозвр", "α_станд", "α_гибк", "β_глубина"])
for name, m, s, lo, hi in qb.summary():
    print(f"{name:<12} {m:6.2f} ± {s:.2f}   89%: [{lo:6.2f}; {hi:6.2f}]")
sb = qb.sample(20_000, seed=2)
A = np.column_stack([sb["α_невозвр"], sb["α_станд"], sb["α_гибк"]])
B = sb["β_глубина"]

# %% [markdown]
# Коэффициенты на шкале логита ничего не говорят продакту. Переведём их в доли:
# вероятность отмены по тарифам при глубине 30 дней и контраст «гибкий − стандартный».

# %%
p30 = logistic(A)                                     # (выборки, 3 тарифа) при глубине 30 дней
for k, name in enumerate(TARIFFS):
    lo, hi = ci(p30[:, k])
    print(f"P(отмена) {name:<13} при 30 днях: {p30[:, k].mean():.1%}  [{lo:.1%}; {hi:.1%}]")
d_flex = p30[:, 2] - p30[:, 1]
lo, hi = ci(d_flex)
print(f"Гибкий − стандартный: {100 * d_flex.mean():+.1f} п.п. [{100 * lo:+.1f}; {100 * hi:+.1f}]")

# Эффект «+30 дней глубины» в п.п. разный для разных тарифов — хотя β один
for k, name in enumerate(TARIFFS):
    eff = logistic(A[:, k] + B) - logistic(A[:, k])
    print(f"+30 дней глубины, {name:<13}: {100 * eff.mean():+.1f} п.п.")

# Политика: что будет, если всех клиентов стандартного тарифа перевести на гибкий?
std = tariff == 1
idx = np.random.default_rng(3).choice(len(B), 2000, replace=False)
now = logistic(A[idx, 1][:, None] + B[idx, None] * lead30[std][None, :]).sum(axis=1)
flex = logistic(A[idx, 2][:, None] + B[idx, None] * lead30[std][None, :]).sum(axis=1)
extra_c = flex - now
lo, hi = ci(extra_c)
print(f"Стандартный → гибкий для {std.sum()} броней: +{extra_c.mean():.0f} отмен [{lo:.0f}; {hi:.0f}], "
      f"то есть {100 * extra_c.mean() / std.sum():+.1f} п.п. в среднем по этим клиентам")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.2))
ax = axes[0]
xs = np.linspace(0, 1, 400)
cols = [style.C1, style.C2, style.C3]
for k, (name, c) in enumerate(zip(TARIFFS, cols)):
    kde = stats.gaussian_kde(p30[:, k])
    ax.fill_between(xs, kde(xs), color=c, alpha=0.25, lw=0)
    ax.plot(xs, kde(xs), color=c)
    style.label(ax, p30[:, k].mean() + 0.012, float(kde(p30[:, k].mean())[0]) * 0.9, name, ha="left")
ax.set_xlim(0, 0.45)
ax.set_ylim(0, None)
ax.set_yticks([])
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("вероятность отмены при глубине 30 дней")
style.title(ax, "Апостериор доли отмен по тарифам", f"{N_B} броней, квадратичная аппроксимация")

ax = axes[1]
lg = np.linspace(0, 120, 121)
for k, (name, c) in enumerate(zip(TARIFFS, cols)):
    pr = logistic(A[:4000, k][:, None] + B[:4000, None] * ((lg - 30) / 30)[None, :])
    lo_b, hi_b = np.quantile(pr, [0.055, 0.945], axis=0)
    ax.fill_between(lg, lo_b, hi_b, color=c, alpha=0.2, lw=0)
    ax.plot(lg, pr.mean(axis=0), color=c)
    bins = np.arange(0, 121, 20)
    m = tariff == k
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mm = m & (lead >= b0) & (lead < b1)
        if mm.sum() >= 30:
            ax.scatter((b0 + b1) / 2, cancel[mm].mean(), color=c, s=16, zorder=3, edgecolor="white", lw=0.6)
    style.label(ax, 122, pr.mean(axis=0)[-1], name, ha="left")
ax.set_xlim(0, 150)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("глубина бронирования, дней")
ax.set_ylabel("доля отмен")
style.title(ax, "Доля отмен и глубина бронирования", "линии — модель, полосы — 89%, точки — факт по корзинам ≥ 30 броней")
style.note(fig, "Данные синтетические.")
style.save(fig, IMG / "b7_cancel.png")

# %% [markdown]
# ## 3. Пуассоновская регрессия и сверхдисперсия: брони отеля в день
#
# Отель в Сочи, два года наблюдений. В выходные броней больше; в 25% дней отель участвует
# в акции «Скидка дня». Спрос в отдельный день скачет сильнее, чем допускает Пуассон:
# конференции, групповые заезды, погода. Это заложено в механизм как гамма-шум на день —
# получается отрицательное биномиальное (гамма-пуассоновское) распределение.

# %%
N_D = 730
TRUE_LOGMU, TRUE_BW, TRUE_BP, TRUE_PHI = np.log(1.6), 0.25, 0.22, 1.8
weekend = (np.arange(N_D) % 7 >= 5).astype(float)


def simulate_hotel(seed):
    """Два года броней отеля: акция в 25% дней, гамма-шум спроса на каждый день."""
    rr_ = np.random.default_rng(seed)
    pr = (rr_.random(N_D) < 0.25).astype(float)
    mu = np.exp(TRUE_LOGMU + TRUE_BW * weekend + TRUE_BP * pr)
    shock = rr_.gamma(TRUE_PHI, 1 / TRUE_PHI, size=N_D)        # дневной шум спроса, среднее 1
    return pr, rr_.poisson(mu * shock)


promo, day_b = simulate_hotel(24)
print(f"Брони в день: среднее {day_b.mean():.2f}, дисперсия {day_b.var():.2f}, "
      f"отношение {day_b.var() / day_b.mean():.2f} (у Пуассона ≈ 1)")
print(f"Дней без броней: {np.mean(day_b == 0):.1%}; дней с 8+ бронями: {np.sum(day_b >= 8)}")


def nb_logpmf(y, mu, phi):
    """Отрицательное биномиальное с параметрами среднее mu и «форма» phi: дисперсия mu + mu²/phi."""
    return (gammaln(y + phi) - gammaln(phi) - gammaln(y + 1)
            + phi * np.log(phi / (phi + mu)) + y * np.log(mu / (phi + mu)))


def fit_pois(pr, y):
    def nlp(th):
        eta = th[0] + th[1] * weekend + th[2] * pr
        ll = np.sum(y * eta - np.exp(eta) - gammaln(y + 1))
        lp = stats.norm.logpdf(th[0], 0, 1.5) + np.sum(stats.norm.logpdf(th[1:], 0, 0.5))
        return -(ll + lp)
    return quap(nlp, [0.3, 0, 0], ["log μ", "β_выходной", "β_акция"])


def fit_nb(pr, y):
    def nlp(th):
        eta = th[0] + th[1] * weekend + th[2] * pr
        ll = np.sum(nb_logpmf(y, np.exp(eta), np.exp(th[3])))
        lp = (stats.norm.logpdf(th[0], 0, 1.5) + np.sum(stats.norm.logpdf(th[1:3], 0, 0.5))
              + stats.norm.logpdf(th[3], 1, 1))
        return -(ll + lp)
    return quap(nlp, [0.3, 0, 0, 1], ["log μ", "β_выходной", "β_акция", "log φ"])


qp, qn = fit_pois(promo, day_b), fit_nb(promo, day_b)
sp, sn = qp.sample(20_000, seed=4), qn.sample(20_000, seed=5)
print(f"φ (отрицательное биномиальное): {np.exp(qn.mean[3]):.2f}, истина {TRUE_PHI}")
for name, s in [("Пуассон", sp), ("отриц. биномиальное", sn)]:
    rr_ = np.exp(s["β_акция"])
    add = np.exp(s["log μ"]) * (rr_ - 1)                      # будний день: +брони от акции
    lo_r, hi_r = ci(rr_)
    lo_a, hi_a = ci(add)
    print(f"{name:<20} β_акция {s['β_акция'].mean():.3f} ± {s['β_акция'].std():.3f}; "
          f"×{rr_.mean():.2f} [{lo_r:.2f}; {hi_r:.2f}]; +{add.mean():.2f} брони в будний день [{lo_a:.2f}; {hi_a:.2f}]; "
          f"P(эффект > 0) = {np.mean(s['β_акция'] > 0):.3f}")
print(f"База отрицательного биномиального: {np.exp(sn['log μ']).mean():.2f} брони в будний день без акции "
      f"(истина {np.exp(TRUE_LOGMU):.2f})")
true_add = np.exp(TRUE_LOGMU) * (np.exp(TRUE_BP) - 1)
print(f"Истина: ×{np.exp(TRUE_BP):.2f}, +{true_add:.2f} брони в будний день")
print(f"Ширина 89%-го интервала β_акция: Пуассон {np.diff(ci(sp['β_акция']))[0]:.3f}, "
      f"отриц. биномиальное {np.diff(ci(sn['β_акция']))[0]:.3f}")

# %% [markdown]
# Насколько можно верить интервалам? Повторим «два года отеля» 200 раз с новыми данными
# и посчитаем, как часто 89%-й интервал эффекта акции накрывает истину. У честной модели —
# около 89% раз.

# %%
cover = {"Пуассон": 0, "отриц. биномиальное": 0}
N_SIM = 200
for sim in range(N_SIM):
    pr_s, y_s = simulate_hotel(1000 + sim)
    for name, fit in [("Пуассон", fit_pois), ("отриц. биномиальное", fit_nb)]:
        q_ = fit(pr_s, y_s)
        half = 1.598 * np.sqrt(q_.cov[2, 2])                    # 89%-й интервал нормального приближения
        cover[name] += abs(q_.mean[2] - TRUE_BP) <= half
for name, c in cover.items():
    print(f"{name:<20}: 89%-й интервал накрыл истину в {c / N_SIM:.0%} из {N_SIM} симуляций")

# %%
# Проверка апостериорным предсказанием: что каждая модель думает о распределении броней в день
rng_pp = np.random.default_rng(12)
K = 300
pp_p = np.empty((K, N_D))
pp_n = np.empty((K, N_D))
for k in range(K):
    e_p = sp["log μ"][k] + sp["β_выходной"][k] * weekend + sp["β_акция"][k] * promo
    pp_p[k] = rng_pp.poisson(np.exp(e_p))
    e_n = sn["log μ"][k] + sn["β_выходной"][k] * weekend + sn["β_акция"][k] * promo
    phi_k = np.exp(sn["log φ"][k])
    pp_n[k] = rng_pp.poisson(np.exp(e_n) * rng_pp.gamma(phi_k, 1 / phi_k, size=N_D))
for name, pp in [("Пуассон", pp_p), ("отриц. биномиальное", pp_n)]:
    print(f"{name:<20} предсказывает: дисперсия/среднее {np.mean(pp.var(1) / pp.mean(1)):.2f}, "
          f"дней без броней {np.mean(pp == 0):.1%}, дней с 8+ бронями {np.mean((pp >= 8).sum(1)):.1f}")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
kmax = 14
ks = np.arange(kmax + 1)
obs = np.array([np.mean(day_b == k) for k in ks])
ax.bar(ks, obs, color=style.GREY_LIGHT, edgecolor=style.GREY, width=0.85, lw=0.8)
for pp, col, name in [(pp_p, style.C2, "Пуассон"), (pp_n, style.C1, "отрицательное биномиальное")]:
    freq = np.array([np.mean(pp == k, axis=1) for k in ks])        # (k, выборки)
    ax.plot(ks, freq.mean(1), color=col, marker="o", ms=4)
style.label(ax, 2.4, 0.272, "Пуассон: слишком мало\nпустых и пиковых дней", va="bottom")
style.label(ax, 5.2, 0.05, "отрицательное биномиальное", va="bottom")
style.label(ax, 10.5, 0.03, "серые столбики — факт", color=style.INK2)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("броней за день")
ax.set_ylabel("доля дней")
style.title(ax, "Распределение броней в день: факт и две модели", f"{N_D} дней, среднее по 300 предсказаниям")

ax = axes[1]
for s, col, y, name in [(sp, style.C2, 1, "Пуассон"), (sn, style.C1, 0, "отрицательное\nбиномиальное")]:
    add = np.exp(s["log μ"]) * (np.exp(s["β_акция"]) - 1)
    lo, hi = ci(add)
    ax.plot([lo, hi], [y, y], color=col, lw=6, solid_capstyle="butt", alpha=0.85)
    ax.scatter(add.mean(), y, color="white", edgecolor=col, s=50, zorder=3, lw=2)
    style.label(ax, hi + 0.03, y, f"{style.fmt(add.mean(), 2)} [{style.fmt(lo, 2)}; {style.fmt(hi, 2)}]")
ax.axvline(true_add, color=style.TRUTH, ls=":", lw=1.3)
ax.axvline(0, color=style.GREY, lw=1)
ax.set_yticks([0, 1], ["отрицательное\nбиномиальное", "Пуассон"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(-0.2, 1.3)
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 1))
ax.set_xlabel("+броней в будний день от акции")
style.title(ax, "Эффект акции, 89%-й интервал", "пунктир — истина симуляции")
style.note(fig, "Данные синтетические: дневной спрос с гамма-шумом, φ = 1,8.")
style.save(fig, IMG / "b7_overdispersion.png")

# %% [markdown]
# Пуассон знает только одно число — среднее, — и дисперсию считает равной ему. Когда
# реальный разброс больше, оценка эффекта почти та же, но интервал **слишком узкий**:
# модель уверена в том, чего не знает. Отрицательное биномиальное добавляет параметр φ
# и честно расширяет интервал.
#
# ## 4. Лишние нули: покупки за год
#
# Из зарегистрированных пользователей часть не купит никогда — «заглянули и забыли».
# Остальные покупают с какой-то интенсивностью, и у них ноль покупок за год тоже бывает.
# Модель с лишними нулями (zero-inflated Poisson): с вероятностью π пользователь «спящий»
# (всегда 0), иначе число покупок ~ Пуассон(λ), а λ выше у подписанных на рассылку.

# %%
r = np.random.default_rng(21)
N_U = 4000
subscribed = (r.random(N_U) < 0.4).astype(float)
TRUE_PI, TRUE_LOGLAM, TRUE_BSUB = 0.45, np.log(1.4), 0.5
sleeping = r.random(N_U) < TRUE_PI
lam_u = np.exp(TRUE_LOGLAM + TRUE_BSUB * subscribed)
purchases = np.where(sleeping, 0, r.poisson(lam_u))
print(f"Покупок за год: среднее {purchases.mean():.2f}; доля нулей {np.mean(purchases == 0):.1%}")


def nlp_zip(th):
    pi = expit(th[0])
    lam = np.exp(th[1] + th[2] * subscribed)
    l0 = np.log(pi + (1 - pi) * np.exp(-lam))                       # ноль: спящий ИЛИ активный с нулём
    lk = np.log(1 - pi) + purchases * np.log(lam) - lam - gammaln(purchases + 1)
    ll = np.sum(np.where(purchases == 0, l0, lk))
    lp = stats.norm.logpdf(th[0], 0, 1.5) + stats.norm.logpdf(th[1], 0, 1) + stats.norm.logpdf(th[2], 0, 0.5)
    return -(ll + lp)


def nlp_pois_u(th):
    lam = np.exp(th[0] + th[1] * subscribed)
    ll = np.sum(purchases * np.log(lam) - lam - gammaln(purchases + 1))
    return -(ll + stats.norm.logpdf(th[0], 0, 1) + stats.norm.logpdf(th[1], 0, 0.5))


qz = quap(nlp_zip, [0, 0, 0], ["logit π", "log λ", "β_подписка"])
qpu = quap(nlp_pois_u, [0, 0], ["log λ", "β_подписка"])
sz = qz.sample(20_000, seed=6)
spu = qpu.sample(20_000, seed=7)
pi_s = expit(sz["logit π"])
print(f"ZIP: доля спящих π = {pi_s.mean():.3f} [{ci(pi_s)[0]:.3f}; {ci(pi_s)[1]:.3f}] (истина {TRUE_PI})")
for name, s, key in [("ZIP, у активных", sz, "log λ"), ("Пуассон, у всех", spu, "log λ")]:
    l0 = np.exp(s[key])
    l1 = np.exp(s[key] + s["β_подписка"])
    print(f"{name:<16}: λ без подписки {l0.mean():.2f}, с подпиской {l1.mean():.2f}, "
          f"×{np.exp(s['β_подписка']).mean():.2f}")
print(f"Истина: у активных λ без подписки {np.exp(TRUE_LOGLAM):.2f}, с подпиской "
      f"{np.exp(TRUE_LOGLAM + TRUE_BSUB):.2f}, ×{np.exp(TRUE_BSUB):.2f}")

# Предсказанная доля нулей
lam_p = np.exp(qpu.mean[0] + qpu.mean[1] * subscribed)
lam_z = np.exp(qz.mean[1] + qz.mean[2] * subscribed)
pi_z = expit(qz.mean[0])
ks = np.arange(9)
f_obs = np.array([np.mean(purchases == k) for k in ks])
f_p = np.array([stats.poisson.pmf(k, lam_p).mean() for k in ks])
f_z = np.array([(pi_z * (k == 0) + (1 - pi_z) * stats.poisson.pmf(k, lam_z)).mean() for k in ks])
print("k:        ", ks.tolist())
print("факт:     ", np.round(f_obs, 3).tolist())
print("Пуассон:  ", np.round(f_p, 3).tolist())
print("ZIP:      ", np.round(f_z, 3).tolist())

# %%
# Сверка ZIP в PyMC (если установлен): та же модель «индустриальным» способом
try:
    import pymc as pm
    with pm.Model():
        logit_pi = pm.Normal("logit_pi", 0, 1.5)
        a = pm.Normal("a", 0, 1)
        b = pm.Normal("b", 0, 0.5)
        pm.ZeroInflatedPoisson("y", psi=1 - pm.math.invlogit(logit_pi),     # psi — доля «обычного» Пуассона
                               mu=pm.math.exp(a + b * subscribed), observed=purchases)
        idata = pm.sample(500, tune=500, chains=2, cores=1, progressbar=False, random_seed=21)
    pi_pm = expit(idata.posterior["logit_pi"].values).mean()
    print(f"PyMC ZIP: π = {pi_pm:.3f}, ×подписка = {np.exp(idata.posterior['b'].values).mean():.2f}, "
          f"дивергенций {int(idata.sample_stats['diverging'].values.sum())}")
except ImportError:
    print("PyMC не установлен — сверка пропущена.")

# %%
fig, ax = style.figure(size=(9, 4.2))
w = 0.27
ax.bar(ks - w, f_obs, width=w, color=style.GREY, label="факт")
ax.bar(ks, f_p, width=w, color=style.C2, label="Пуассон")
ax.bar(ks + w, f_z, width=w, color=style.C1, label="с лишними нулями (ZIP)")
for x, v in [(-w, f_obs[0]), (0, f_p[0]), (w, f_z[0])]:
    style.label(ax, x, v + 0.01, style.pct(v, 0), ha="center", va="bottom")
ax.legend(loc="upper right")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xticks(ks)
ax.set_xlabel("покупок за год")
ax.set_ylabel("доля пользователей")
ax.set_ylim(0, 0.62)
style.title(ax, "Покупки за год: факт и две модели", f"{N_U} пользователей; модели — по моде квадратичной аппроксимации")
style.note(fig, "Данные синтетические: 45% пользователей не купят никогда, остальные — Пуассон.")
style.save(fig, IMG / "b7_zeros.png")

# %% [markdown]
# Пуассон не может одновременно объяснить много нулей и «длинный хвост» покупателей:
# он занижает нули, завышает единицы и путает два разных вопроса — «вернётся ли» и
# «сколько купит, если вернётся». Модель с лишними нулями разделяет их: π — для задачи
# «разбудить», λ — для задачи «увеличить частоту».
#
# ## 5. Порядковая модель: оценки 1–5 (кратко)
#
# Оценка поездки — порядковая: 5 лучше 4, но «расстояние» от 4 до 5 не обязано равняться
# расстоянию от 1 до 2. Порядковая логистическая модель описывает накопленные доли:
# P(оценка ≤ k) = logistic(κ_k − φ), где κ_1 < κ_2 < κ_3 < κ_4 — пороги, а φ = β · сбой —
# сдвиг всей шкалы для гостей, у которых при заселении был сбой (номер не готов).

# %%
r = np.random.default_rng(31)
N_R = 2500
problem = (r.random(N_R) < 0.15).astype(float)
TRUE_KAPPA = np.array([-3.2, -2.3, -1.2, 0.4])
TRUE_BPROB = -1.3
latent = TRUE_BPROB * problem + r.logistic(size=N_R)
rating = 1 + np.searchsorted(TRUE_KAPPA, latent)            # латентная шкала → оценка 1–5


def cum_probs(kappa, phi):
    """Вероятности оценок 1..5 из порогов kappa (4,) и сдвига phi (n,)."""
    c = logistic(kappa[None, :] - phi[:, None])                # P(R ≤ k), k = 1..4
    c = np.hstack([np.zeros((len(phi), 1)), c, np.ones((len(phi), 1))])
    return np.diff(c, axis=1)


def unpack(th):
    return np.cumsum(np.concatenate([[th[0]], np.exp(th[1:4])])), th[4]   # пороги упорядочены


def nlp_ord(th):
    kappa, b = unpack(th)
    pr = cum_probs(kappa, b * problem)
    ll = np.sum(np.log(pr[np.arange(N_R), rating - 1] + 1e-300))
    lp = stats.norm.logpdf(th[0], -2, 2) + np.sum(stats.norm.logpdf(th[1:4], 0, 1)) + stats.norm.logpdf(th[4], 0, 1)
    return -(ll + lp)


qo = quap(nlp_ord, [-2, 0, 0, 0, 0], ["κ1", "log Δ2", "log Δ3", "log Δ4", "β_сбой"])
so = qo.sample(10_000, seed=8)
b_s = so["β_сбой"]
print(f"β_сбой = {b_s.mean():.2f} [{ci(b_s)[0]:.2f}; {ci(b_s)[1]:.2f}] (истина {TRUE_BPROB})")
kap_s = np.cumsum(np.column_stack([so["κ1"], np.exp(so["log Δ2"]), np.exp(so["log Δ3"]), np.exp(so["log Δ4"])]), axis=1)
pr0 = np.array([cum_probs(k, np.array([0.0]))[0] for k in kap_s[:4000]])
pr1 = np.array([cum_probs(k, np.array([b]))[0] for k, b in zip(kap_s[:4000], b_s[:4000])])
d5 = pr1[:, 4] - pr0[:, 4]
d12 = (pr1[:, 0] + pr1[:, 1]) - (pr0[:, 0] + pr0[:, 1])
dmean = (pr1 @ np.arange(1, 6)) - (pr0 @ np.arange(1, 6))
print(f"Доля пятёрок: без сбоя {pr0[:, 4].mean():.1%}, со сбоем {pr1[:, 4].mean():.1%}; "
      f"разница {100 * d5.mean():+.1f} п.п. [{100 * ci(d5)[0]:+.1f}; {100 * ci(d5)[1]:+.1f}]")
print(f"Доля оценок 1–2: {100 * d12.mean():+.1f} п.п. [{100 * ci(d12)[0]:+.1f}; {100 * ci(d12)[1]:+.1f}]")
print(f"Средняя оценка: {dmean.mean():+.2f} [{ci(dmean)[0]:+.2f}; {ci(dmean)[1]:+.2f}]")
print(f"Средняя оценка по факту: без сбоя {rating[problem == 0].mean():.2f}, со сбоем {rating[problem == 1].mean():.2f}")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.0), sharey=True)
for ax, grp, pr, title in [(axes[0], 0, pr0, "заселение без сбоя"), (axes[1], 1, pr1, "сбой при заселении")]:
    m = problem == grp
    f = np.array([np.mean(rating[m] == k) for k in range(1, 6)])
    ax.bar(np.arange(1, 6), f, color=style.GREY_LIGHT, edgecolor=style.GREY, width=0.7, lw=0.8)
    lo_b, hi_b = np.quantile(pr, [0.055, 0.945], axis=0)
    ax.errorbar(np.arange(1, 6), pr.mean(0), yerr=[pr.mean(0) - lo_b, hi_b - pr.mean(0)],
                fmt="o", color=style.C1, ms=6, capsize=4, lw=1.6)
    for k in range(5):
        style.label(ax, k + 1.22, f[k], style.pct(f[k]), color=style.INK2, fontsize=8.5)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("оценка поездки")
    ax.set_title(f"{title}: {m.sum()} отзывов", fontsize=11)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].set_ylabel("доля отзывов")
fig.suptitle("Оценки 1–5: факт и порядковая модель", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Серые столбики — факт, синие точки — модель с 89%-м интервалом. Данные синтетические.")
style.save(fig, IMG / "b7_ordinal.png")

# %% [markdown]
# Один параметр β сдвигает всю шкалу: пятёрок становится меньше, единиц и двоек — больше.
# Для отчёта переводим его в то, что понятно бизнесу: «сбой при заселении — минус столько-то
# п.п. пятёрок и плюс столько-то п.п. оценок 1–2».
#
# ## Задания
#
# 1. В разделе 2 посчитайте эффект «+30 дней глубины» в п.п. для невозвратного тарифа при
#    глубине 90 дней. Почему он отличается от эффекта при 30 днях, хотя β тот же?
# 2. Уменьшите шум спроса в разделе 3 (TRUE_PHI = 50). Что стало с отношением
#    «дисперсия / среднее» и с разницей интервалов Пуассона и отрицательного биномиального?
# 3. В модели с лишними нулями добавьте подписку и в вероятность «спать» π. Какие два
#    эффекта рассылки вы теперь различаете и какой из них важнее для CRM?
# 4. Посчитайте среднюю оценку по группам «в лоб» и сравните разницу с порядковой моделью.
#    Когда «среднее по 1–5» вводит в заблуждение?
