"""Практика Б8. Многоуровневые модели всерьёз.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b8.py
Рисунки сохраняются в course/tracks/bayes/images/. Нужен PyMC: многоуровневые модели
квадратичной аппроксимацией не оцениваются (апостериор у них — «воронка», см. раздел 4).
"""

# %% [markdown]
# # Б8. Многоуровневые модели всерьёз
#
# Базу — частичное заимствование для групп и стягивание к среднему — разбирает САБ 5.5.
# Здесь идём глубже на данных «Чемодана»:
# 1. рейтинг отелей по доле положительных отзывов: без заимствования, полное и частичное;
# 2. эффект новой карточки отеля по 24 городам: варьирующиеся константы и наклоны,
#    корреляция между ними;
# 3. групповой конфаундинг: почему варьирующиеся константы не спасают и как помогает
#    среднее группы в модели (идея Мундлака);
# 4. дивергенции в «воронке» и нецентрированная параметризация.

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

import arviz as az
import numpy as np
import pymc as pm
from scipy import stats

from lib import style
from lib.bayes import quap
from lib.world import logistic, logit

style.setup()
warnings.filterwarnings("ignore", category=UserWarning)
T0 = time.time()
SAMPLE = dict(draws=800, tune=800, chains=4, cores=1, progressbar=False)


def ci(x, prob=0.89):
    a = (1 - prob) / 2
    return np.quantile(x, [a, 1 - a])


def post(idata, name):
    """Все выборки параметра: (цепи · итерации, …)."""
    v = idata.posterior[name].values
    return v.reshape(-1, *v.shape[2:])


# %% [markdown]
# ## 1. Рейтинг отелей: три способа посчитать долю положительных отзывов
#
# 120 отелей Казани. У каждого — истинная доля положительных отзывов (4–5 звёзд), в
# среднем около 82%, с разбросом между отелями. Отзывов у отелей очень разное число: у
# многих единицы, у сетевых — сотни.

# %%
r = np.random.default_rng(8)
J = 120
true_lp = logit(0.82) + 0.6 * r.normal(size=J)            # истинный логит доли положительных
true_p = logistic(true_lp)
n_rev = np.clip(np.round(np.exp(r.normal(2.5, 1.3, size=J))), 1, 400).astype(int)
k_pos = r.binomial(n_rev, true_p)
print(f"Отзывов на отель: медиана {np.median(n_rev):.0f}, от {n_rev.min()} до {n_rev.max()}; "
      f"отелей с ≤ 5 отзывами: {np.sum(n_rev <= 5)}")

p_none = k_pos / n_rev                                      # без заимствования: своя доля
p_all = k_pos.sum() / n_rev.sum()                           # полное: одна доля на всех
print(f"Полное заимствование: {p_all:.3f}; отелей с долей 100% по своим отзывам: {np.sum(p_none == 1)}")

with pm.Model() as m_hotels:
    mu = pm.Normal("mu", 1.5, 1)                            # средний логит по городу
    tau = pm.HalfNormal("tau", 1)                           # разброс отелей вокруг него
    z = pm.Normal("z", 0, 1, shape=J)
    theta = pm.Deterministic("theta", mu + tau * z)         # нецентрированная форма (раздел 4)
    pm.Binomial("k", n=n_rev, p=pm.math.invlogit(theta), observed=k_pos)
    id_h = pm.sample(**SAMPLE, random_seed=8)
p_part_s = logistic(post(id_h, "theta"))
p_part = p_part_s.mean(axis=0)
mu_s, tau_s = post(id_h, "mu"), post(id_h, "tau")
print(f"Средний логит μ = {mu_s.mean():.2f} (доля {logistic(mu_s.mean()):.3f}), "
      f"разброс τ = {tau_s.mean():.2f} [{ci(tau_s)[0]:.2f}; {ci(tau_s)[1]:.2f}] (истина 0,6); "
      f"дивергенций {int(id_h.sample_stats['diverging'].values.sum())}")

# Сколько отзывов «стоит» знание о городе: в нормальном приближении на шкале логита
pbar = logistic(mu_s.mean())
kappa = 1 / (pbar * (1 - pbar)) / tau_s.mean() ** 2
print(f"Знание о городе весит примерно как {kappa:.0f} отзывов: у отеля с {kappa:.0f} отзывами "
      f"оценка наполовину своя, наполовину городская")

bins = [(1, 5), (6, 20), (21, 100), (101, 400)]
print("\nСреднеквадратичная ошибка доли по числу отзывов (п.п.):")
print("отзывов     отелей  без заимств.  полное  частичное")
rmse = []
for lo, hi in bins:
    m = (n_rev >= lo) & (n_rev <= hi)
    row = [100 * np.sqrt(np.mean((est[m] - true_p[m]) ** 2)) for est in (p_none, np.full(J, p_all), p_part)]
    rmse.append(row)
    print(f"{lo:>3}–{hi:<4}    {m.sum():5d}  {row[0]:10.1f}  {row[1]:6.1f}  {row[2]:9.1f}")
tot = [100 * np.sqrt(np.mean((est - true_p) ** 2)) for est in (p_none, np.full(J, p_all), p_part)]
print(f"все        {J:5d}  {tot[0]:10.1f}  {tot[1]:6.1f}  {tot[2]:9.1f}")

print("\nТоп-5 по своей доле положительных:")
for j in np.argsort(-p_none - 1e-6 * n_rev)[:5]:          # при равной доле выше тот, у кого больше отзывов
    print(f"  отель {j:3d}: {k_pos[j]}/{n_rev[j]} = {p_none[j]:.0%}, с заимствованием {p_part[j]:.1%}, истина {true_p[j]:.1%}")
print("Топ-5 с частичным заимствованием:")
for j in np.argsort(-p_part)[:5]:
    print(f"  отель {j:3d}: {k_pos[j]}/{n_rev[j]} = {p_none[j]:.0%}, с заимствованием {p_part[j]:.1%}, истина {true_p[j]:.1%}")
top_none = np.argsort(-p_none - 1e-6 * n_rev)[:5]
top_part = np.argsort(-p_part)[:5]
true_rank = np.argsort(np.argsort(-true_p)) + 1
print(f"Средний истинный ранг топ-5: по своей доле {true_rank[top_none].mean():.0f}, "
      f"с заимствованием {true_rank[top_part].mean():.0f} (из {J})")

# %%
fig, axes = style.figure(1, 2, size=(11.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
for j in range(J):
    ax.plot([n_rev[j], n_rev[j]], [p_none[j], p_part[j]], color=style.GREY, lw=0.8, zorder=1)
ax.scatter(n_rev, p_none, s=16, facecolor="white", edgecolor=style.INK2, lw=0.9, zorder=2)
ax.scatter(n_rev, p_part, s=16, color=style.C1, zorder=3)
ax.axhline(p_all, color=style.C2, ls="--", lw=1.3)
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0.2, 1.04)
style.label(ax, 300, 0.22, "белые — своя доля отеля,\nсиние — с частичным заимствованием,\nпунктир — одна доля на всех", ha="right", va="bottom")
ax.set_xlabel("отзывов у отеля (логарифмическая шкала)")
ax.set_ylabel("доля положительных отзывов")
style.title(ax, "Стягивание к среднему города", f"{J} отелей; линия — сдвиг оценки отеля")

ax = axes[1]
x = np.arange(len(bins))
w = 0.26
for i, (col, name) in enumerate([(style.C2, "без заимствования"), (style.GREY, "полное"), (style.C1, "частичное")]):
    vals = [row[i] for row in rmse]
    ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=name)
ax.set_xticks(x, [f"{lo}–{hi}" for lo, hi in bins])
ax.set_xlabel("отзывов у отеля")
ax.set_ylabel("ошибка доли, п.п. (корень из средн. квадрата)")
ax.legend(loc="upper right")
style.title(ax, "Ошибка относительно истинной доли", "чем меньше, тем лучше")
style.note(fig, "Данные синтетические; истинная доля каждого отеля известна только в симуляции.")
style.save(fig, IMG / "b8_pooling.png")

# %% [markdown]
# Своя доля отеля хороша, когда отзывов сотни, и ужасна, когда их три: «100%» по трём
# отзывам — шум. Одна доля на всех не врёт на малых выборках, но стирает различия между
# хорошими и плохими отелями. Частичное заимствование выигрывает везде: малые выборки
# стягиваются к среднему сильно, большие — почти не двигаются.
#
# ## 2. Варьирующиеся наклоны: эффект новой карточки отеля по 24 городам
#
# «Чемодан» тестирует новую карточку отеля в 24 городах. В каждом городе своя базовая
# конверсия в бронь (константа α_город) и свой эффект карточки (наклон β_город). В городах,
# где конверсия и так высокая, новая карточка помогает меньше: эффекты коррелируют
# отрицательно. Трафик городов отличается в сотню раз.

# %%
CITY24 = ["Москва", "Санкт-Петербург", "Казань", "Сочи", "Калининград", "Екатеринбург",
          "Новосибирск", "Краснодар", "Нижний Новгород", "Самара", "Ростов-на-Дону", "Уфа",
          "Пермь", "Воронеж", "Волгоград", "Красноярск", "Владивосток", "Иркутск", "Мурманск",
          "Ярославль", "Тюмень", "Минеральные Воды", "Анапа", "Геленджик"]
C = len(CITY24)
r = np.random.default_rng(12)
A_BAR, B_BAR, SD_A, SD_B, RHO = logit(0.06), 0.12, 0.35, 0.10, -0.6
cov_true = np.array([[SD_A ** 2, RHO * SD_A * SD_B], [RHO * SD_A * SD_B, SD_B ** 2]])
ab = r.multivariate_normal([A_BAR, B_BAR], cov_true, size=C)          # (город, [α, β])
n_arm = np.clip(np.round(np.exp(r.normal(7.6, 1.1, size=C))), 200, 40_000).astype(int)
k_ctrl = r.binomial(n_arm, logistic(ab[:, 0]))
k_test = r.binomial(n_arm, logistic(ab[:, 0] + ab[:, 1]))
print(f"Пользователей на группу в городе: от {n_arm.min()} до {n_arm.max()}")

# Без заимствования: каждый город — отдельный тест
pc_raw, pt_raw = k_ctrl / n_arm, k_test / n_arm
eff_raw = pt_raw - pc_raw
se_raw = np.sqrt(pc_raw * (1 - pc_raw) / n_arm + pt_raw * (1 - pt_raw) / n_arm)
print(f"Сырые эффекты по городам: от {100 * eff_raw.min():+.2f} до {100 * eff_raw.max():+.2f} п.п.; "
      f"отрицательных: {np.sum(eff_raw < 0)}; «значимых» на 5%: {np.sum(np.abs(eff_raw) > 1.96 * se_raw)}")

city_idx = np.repeat(np.arange(C), 2)
treat = np.tile([0.0, 1.0], C)
n_obs = np.repeat(n_arm, 2)
k_obs = np.column_stack([k_ctrl, k_test]).ravel()
with pm.Model() as m_slopes:
    mean_ab = pm.Normal("mean_ab", mu=[logit(0.06), 0.0], sigma=[1.0, 0.3])
    chol, corr, sds = pm.LKJCholeskyCov("chol", n=2, eta=2, sd_dist=pm.HalfNormal.dist(0.5), compute_corr=True)
    z_ab = pm.Normal("z_ab", 0, 1, shape=(C, 2))
    ab_c = pm.Deterministic("ab_c", mean_ab + z_ab @ chol.T)          # нецентрированная форма
    pm.Deterministic("rho", corr[0, 1])
    pm.Deterministic("sd_ab", sds)
    eta = ab_c[city_idx, 0] + ab_c[city_idx, 1] * treat
    pm.Binomial("k", n=n_obs, p=pm.math.invlogit(eta), observed=k_obs)
    id_s = pm.sample(**SAMPLE, random_seed=12, target_accept=0.9)
ab_s = post(id_s, "ab_c")                                             # (выборки, город, 2)
mean_s = post(id_s, "mean_ab")
rho_s = post(id_s, "rho")
sd_s = post(id_s, "sd_ab")
print(f"Дивергенций: {int(id_s.sample_stats['diverging'].values.sum())}")
eff_avg = logistic(mean_s[:, 0] + mean_s[:, 1]) - logistic(mean_s[:, 0])
print(f"Средний эффект: {100 * eff_avg.mean():+.2f} п.п. [{100 * ci(eff_avg)[0]:+.2f}; {100 * ci(eff_avg)[1]:+.2f}] "
      f"при базе {logistic(mean_s[:, 0]).mean():.2%}; истина "
      f"{100 * (logistic(A_BAR + B_BAR) - logistic(A_BAR)):+.2f} п.п.")
print(f"Разброс эффекта между городами (логит): {sd_s[:, 1].mean():.3f} [{ci(sd_s[:, 1])[0]:.3f}; {ci(sd_s[:, 1])[1]:.3f}], истина {SD_B}")
print(f"Корреляция константы и наклона: {rho_s.mean():.2f} [{ci(rho_s)[0]:.2f}; {ci(rho_s)[1]:.2f}], "
      f"P(ρ < 0) = {np.mean(rho_s < 0):.2f}, истина {RHO}")

eff_part_s = logistic(ab_s[:, :, 0] + ab_s[:, :, 1]) - logistic(ab_s[:, :, 0])
eff_part = eff_part_s.mean(axis=0)
eff_true = logistic(ab[:, 0] + ab[:, 1]) - logistic(ab[:, 0])
print(f"Ошибка эффекта по городам (корень из средн. квадрата): без заимствования "
      f"{100 * np.sqrt(np.mean((eff_raw - eff_true) ** 2)):.2f} п.п., частичное "
      f"{100 * np.sqrt(np.mean((eff_part - eff_true) ** 2)):.2f} п.п.")
p_pos = (eff_part_s > 0).mean(axis=0)
print(f"Городов, где P(эффект > 0) > 0,9: {np.sum(p_pos > 0.9)}; где P(эффект > 0) < 0,5: {np.sum(p_pos < 0.5)}")
small = np.argmin(n_arm)
print(f"Самый маленький город — {CITY24[small]} ({n_arm[small]} на группу): сырой эффект "
      f"{100 * eff_raw[small]:+.2f} п.п., с заимствованием {100 * eff_part[small]:+.2f} п.п., истина {100 * eff_true[small]:+.2f}")

# %%
fig, axes = style.figure(1, 2, size=(11.5, 5.0), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]
base_raw, base_part = pc_raw, logistic(ab_s[:, :, 0]).mean(axis=0)
for c in range(C):
    ax.annotate("", xy=(base_part[c], 100 * eff_part[c]), xytext=(base_raw[c], 100 * eff_raw[c]),
                arrowprops=dict(arrowstyle="->", color=style.GREY, lw=0.9))
sizes = 12 + 60 * np.sqrt(n_arm / n_arm.max())
ax.scatter(base_raw, 100 * eff_raw, s=sizes, facecolor="white", edgecolor=style.INK2, lw=0.9, zorder=2)
ax.scatter(base_part, 100 * eff_part, s=sizes, color=style.C1, zorder=3)
ax.axhline(0, color=style.GREY, lw=0.8)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("базовая конверсия города")
ax.set_ylabel("эффект новой карточки, п.п.")
style.label(ax, 0.115, -0.95, "белые — каждый город отдельно,\nсиние — одна модель на все города;\nразмер — трафик", ha="right", va="top")
style.title(ax, "Константы и наклоны: стягивание в двух измерениях", "стрелка — от сырой оценки к модельной")

ax = axes[1]
order = np.argsort(n_arm)
y = np.arange(C)
lo_p, hi_p = np.quantile(eff_part_s, [0.055, 0.945], axis=0)
for i, c in enumerate(order):
    ax.plot([100 * (eff_raw[c] - 1.598 * se_raw[c]), 100 * (eff_raw[c] + 1.598 * se_raw[c])], [i + 0.18, i + 0.18],
            color=style.GREY, lw=1.6)
    ax.plot([100 * lo_p[c], 100 * hi_p[c]], [i - 0.18, i - 0.18], color=style.C1, lw=2.2)
    ax.scatter(100 * eff_true[c], i, marker="|", color=style.TRUTH, s=60, zorder=4)
ax.axvline(0, color=style.GREY, lw=0.8)
ax.set_yticks(y, [f"{CITY24[c]} · {n_arm[c]:,}".replace(",", " ") for c in order], fontsize=7.5)
ax.set_xlabel("эффект, п.п.; 89%-е интервалы")
ax.set_xlim(-3, 4)
style.title(ax, "Эффект по городам: серый — отдельно, синий — модель", "снизу вверх — по росту трафика; штрих — истина")
style.note(fig, "Данные синтетические: 24 города, истинная корреляция константы и наклона −0,6.")
style.save(fig, IMG / "b8_slopes.png")

# %% [markdown]
# Сырые эффекты маленьких городов разбросаны от сильно отрицательных до огромных: это шум.
# Модель стягивает их к общему среднему, но не одинаково: она «знает», что в городах
# с высокой базовой конверсией эффект в среднем меньше (ρ < 0), и тянет каждый город к
# эффекту, типичному для его базовой конверсии.
#
# ## 3. Групповой конфаундинг: среднее группы как ковариата
#
# Вопрос: как скидка в карточке отеля связана с конверсией? У городов есть скрытая
# «привлекательность» U: в привлекательных городах конверсия выше, а скидки меньше —
# отелям незачем демпинговать. Внутри города скидка повышает конверсию (+0,15 п.п. на
# каждый п.п. скидки), но U путает сравнение между городами.

# %%
r = np.random.default_rng(5)
NCITY = 40
U = r.normal(0, 1, NCITY)                                  # скрытая привлекательность города
n_h = r.integers(2, 7, NCITY)                              # отелей в городе: от 2 до 6
cid = np.repeat(np.arange(NCITY), n_h)
disc = 10 - 3 * U[cid] + r.normal(0, 2.5, len(cid))        # скидка, п.п.: меньше в привлекательных
conv = 4 + 0.15 * disc + 1.2 * U[cid] + r.normal(0, 1.2, len(cid))   # конверсия, %
TRUE_EFF = 0.15
disc_bar = np.array([disc[cid == c].mean() for c in range(NCITY)])
print(f"Отелей: {len(cid)} в {NCITY} городах")

# (а) одна регрессия по всем отелям, без городов
qpool = quap(lambda th: -(np.sum(stats.norm.logpdf(conv, th[0] + th[1] * disc, np.exp(th[2])))
                         + stats.norm.logpdf(th[1], 0, 0.5)), [4, 0, 0], ["a", "b", "log s"])
b_pool = qpool.sample(20_000, seed=1)["b"]
# (б) фиксированные эффекты городов: своя константа у каждого города, без заимствования
D = np.column_stack([disc] + [(cid == c).astype(float) for c in range(NCITY)])
coef, res, *_ = np.linalg.lstsq(D, conv, rcond=None)
s2 = np.sum((conv - D @ coef) ** 2) / (len(conv) - D.shape[1])
b_fe, se_fe = coef[0], np.sqrt(s2 * np.linalg.inv(D.T @ D)[0, 0])


def city_model(mundlak):
    with pm.Model():
        a = pm.Normal("a", 4, 3)
        b = pm.Normal("b", 0, 0.5)
        tau = pm.HalfNormal("tau", 2)
        sigma = pm.HalfNormal("sigma", 2)
        z_c = pm.Normal("z_c", 0, 1, shape=NCITY)
        mu = a + tau * z_c[cid] + b * disc
        if mundlak:                                         # среднее скидки в городе — ковариата
            g = pm.Normal("g", 0, 0.5)
            mu = mu + g * (disc_bar[cid] - disc.mean())
        pm.Normal("y", mu, sigma, observed=conv)
        return pm.sample(**SAMPLE, random_seed=5)


id_vi = city_model(False)
id_mu = city_model(True)
b_vi, b_mu = post(id_vi, "b"), post(id_mu, "b")
EST = [("одна регрессия, без городов", b_pool.mean(), *ci(b_pool)),
       ("фиксированные эффекты городов", b_fe, b_fe - 1.598 * se_fe, b_fe + 1.598 * se_fe),
       ("варьирующиеся константы", b_vi.mean(), *ci(b_vi)),
       ("варьирующиеся константы + среднее скидки", b_mu.mean(), *ci(b_mu))]
print("\nЭффект +1 п.п. скидки на конверсию, п.п. (истина 0,15):")
for name, m, lo, hi in EST:
    print(f"  {name:<44} {m:+.3f}  [{lo:+.3f}; {hi:+.3f}]")
print(f"Разброс городов τ: без среднего {post(id_vi, 'tau').mean():.2f}, со средним {post(id_mu, 'tau').mean():.2f}")

# %%
fig, axes = style.figure(1, 2, size=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
ax.scatter(disc, conv, s=12, color=style.GREY, zorder=1)
show = [c for c in np.argsort(U)[:: NCITY // 6]][:6]
for c in show:
    m = cid == c
    if m.sum() >= 3:
        xs = np.linspace(disc[m].min(), disc[m].max(), 2)
        ax.plot(xs, conv[m].mean() + b_fe * (xs - disc[m].mean()), color=style.C1, lw=1.6)
        ax.scatter(disc[m], conv[m], s=16, color=style.C1, zorder=2)
xs = np.linspace(disc.min(), disc.max(), 2)
ax.plot(xs, qpool.mean[0] + qpool.mean[1] * xs, color=style.C2, lw=2)
style.label(ax, xs[0], qpool.mean[0] + qpool.mean[1] * xs[0] - 0.2, "одна прямая\nпо всем отелям", va="top")
style.label(ax, disc.min(), conv.max(), "синие — отели нескольких городов\nи наклон внутри города", va="top")
ax.set_xlabel("скидка в карточке, п.п.")
ax.set_ylabel("конверсия карточки в бронь, %")
style.title(ax, "Между городами и внутри города", f"{len(cid)} отелей в {NCITY} городах")

ax = axes[1]
cols = [style.C2, style.GREY, style.GREY, style.C1]
for i, ((name, m, lo, hi), col) in enumerate(zip(EST, cols)):
    yy = len(EST) - 1 - i
    ax.plot([lo, hi], [yy, yy], color=col, lw=5, solid_capstyle="butt")
    ax.scatter(m, yy, color="white", edgecolor=col, s=50, lw=2, zorder=3)
    style.label(ax, hi + 0.01, yy, style.fmt(m, 2))
ax.axvline(TRUE_EFF, color=style.TRUTH, ls=":", lw=1.3)
ax.axvline(0, color=style.GREY, lw=0.8)
ax.set_yticks(range(len(EST)), [e[0].replace(" + ", "\n+ ").replace(", без", ",\nбез") for e in EST][::-1], fontsize=8.5)
ax.set_xlim(-0.15, 0.35)
ax.set_xlabel("эффект +1 п.п. скидки на конверсию, п.п.")
style.title(ax, "Оценки эффекта скидки, 89%-е интервалы", "пунктир — истина симуляции 0,15")
style.note(fig, "Данные синтетические: скрытая привлекательность города снижает скидки и повышает конверсию.")
style.save(fig, IMG / "b8_mundlak.png")

# %% [markdown]
# Одна прямая по всем отелям видит в основном различия *между* городами, а они испорчены U.
# Варьирующиеся константы помогают лишь отчасти: при 2–6 отелях на город модель стягивает
# константы городов к общему среднему, и часть различий между городами снова «протекает» в
# оценку наклона. Фиксированные эффекты честно сравнивают только внутри города, но тратят по
# параметру на город. Добавив среднюю скидку города как ковариату, мы отдаём различия между
# городами ей — и наклон по скидке остаётся чисто внутригородским, при сохранённом
# заимствовании для констант.
#
# ## 4. Дивергенции и нецентрированная параметризация
#
# 40 маленьких отелей с 1–4 отзывами, разброс между отелями небольшой. Запишем одну и ту же
# модель двумя способами:
# - центрированно: θ_j ~ Normal(μ, τ);
# - нецентрированно: z_j ~ Normal(0, 1), θ_j = μ + τ · z_j.
# Математически это одно и то же. Для сэмплера — нет.

# %%
r = np.random.default_rng(4)
J2 = 40
n2 = r.integers(1, 5, J2)
k2 = r.binomial(n2, logistic(1.4 + 0.3 * r.normal(size=J2)))
runs = {}
for name in ["центрированная", "нецентрированная"]:
    with pm.Model():
        mu2 = pm.Normal("mu", 1.5, 1)
        tau2 = pm.HalfNormal("tau", 1)
        if name == "центрированная":
            th2 = pm.Normal("theta", mu2, tau2, shape=J2)
        else:
            z2 = pm.Normal("z", 0, 1, shape=J2)
            th2 = pm.Deterministic("theta", mu2 + tau2 * z2)
        pm.Binomial("k", n=n2, p=pm.math.invlogit(th2), observed=k2)
        idata = pm.sample(**SAMPLE, random_seed=2)
    summ = az.summary(idata, var_names=["tau"])
    div = idata.sample_stats["diverging"].values.ravel()
    runs[name] = (idata, div)
    print(f"{name:<17}: дивергенций {div.sum():4d} из {div.size}; ESS(τ) = {float(summ['ess_bulk'].iloc[0]):5.0f}; "
          f"R-hat(τ) = {float(summ['r_hat'].iloc[0]):.3f}; τ = {post(idata, 'tau').mean():.3f}")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.2), sharey=True)
idc, divc = runs["центрированная"]
idn, divn = runs["нецентрированная"]
lt_c = np.log(post(idc, "tau"))
th_c = post(idc, "theta")[:, 0]
axes[0].scatter(th_c[~divc], lt_c[~divc], s=4, color=style.GREY, alpha=0.5)
axes[0].scatter(th_c[divc], lt_c[divc], s=14, color=style.C2, zorder=3)
style.label(axes[0], th_c.min(), -6.5, f"оранжевые — {divc.sum()} дивергенций:\nцепь не может войти в горло", va="bottom")
axes[0].set_xlabel("θ₁ — логит доли первого отеля")
axes[0].set_ylabel("log τ — разброс между отелями")
style.title(axes[0], "Центрированная: «воронка»", "θ₁ зажата в узкое горло, когда τ мала")
lt_n = np.log(post(idn, "tau"))
z_n = post(idn, "z")[:, 0]
axes[1].scatter(z_n[~divn], lt_n[~divn], s=4, color=style.C1, alpha=0.4)
if divn.any():
    axes[1].scatter(z_n[divn], lt_n[divn], s=14, color=style.C2, zorder=3)
axes[1].set_xlabel("z₁ — стандартизованное отклонение первого отеля")
style.title(axes[1], "Нецентрированная: без горла", f"дивергенций: {divn.sum()}")
style.note(fig, "40 отелей по 1–4 отзыва; 4 цепи по 800 выборок. Данные синтетические.")
style.save(fig, IMG / "b8_funnel.png")

print(f"\nВся практика: {time.time() - T0:.0f} с")

# %% [markdown]
# В центрированной форме при малом τ все θ_j должны сжаться в узкую полосу у μ, а при
# большом τ — разойтись: апостериор — воронка с узким горлом. Шаг HMC, подобранный для
# широкой части, слишком велик для горла: дивергенции, плохой ESS, R-hat выше 1,01.
# В нецентрированной форме сэмплер ходит по z — стандартным нормальным, которые от τ не
# зависят, — и горло исчезает.
#
# ## Задания
#
# 1. В разделе 1 найдите отель, у которого оценка сдвинулась сильнее всех. Сколько у него
#    отзывов? Проверьте формулу «вес своих данных = n / (n + κ)» на нём.
# 2. В разделе 2 замените LKJ-модель на две независимые варьирующиеся величины (без
#    корреляции). Как изменились оценки эффекта в городах с крайней базовой конверсией?
# 3. В разделе 3 увеличьте число отелей в городе до 20–30. Что стало с разрывом между
#    варьирующимися константами и моделью со средним группы? Почему?
# 4. В разделе 4 запустите центрированную модель с `target_accept=0.99`. Сколько осталось
#    дивергенций и сколько времени это стоило?
