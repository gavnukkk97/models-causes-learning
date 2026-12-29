"""Практика Б2. Выборки из апостериора и прогноз.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b2.py
Рисунки сохраняются в course/tracks/bayes/images/.
"""

# %% [markdown]
# # Б2. Выборки из апостериора и прогноз
#
# Продолжаем историю «Ереван на выходные» из Б1. Там мы получили апостериор конверсии
# после 20 посетителей. Теперь работаем с ним не формулами, а **выборками**: тысячами
# правдоподобных значений конверсии, частоты которых повторяют апостериор.
#
# В этой практике мы:
# 1. достанем выборку из апостериора и ответим на вопросы бизнеса подсчётом;
# 2. сравним перцентильный интервал и интервал наибольшей плотности (HPDI);
# 3. выберем точечную оценку через функцию потерь;
# 4. построим прогноз броней на неделю — апостериорное предсказательное распределение;
# 5. проверим модель, сравнив её предсказания с данными, и решим, сколько номеров выкупить.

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

from lib import style
from lib.bayes import grid_posterior, hpdi, interval, sample_grid

style.setup()

# %% [markdown]
# ## 1. Выборки вместо формул
#
# Апостериор из Б1: 3 брони из 20 посетителей, априор по истории Beta(3, 15). Считаем его
# на сетке и достаём 10 000 значений конверсии с вероятностями, равными весам сетки.
# Дальше любой вопрос — это подсчёт доли выборки.

# %%
THRESHOLD = 0.15                     # порог окупаемости из Б1
A0, B0 = 3, 15                       # априор по истории прошлых запусков
grid = np.linspace(0, 1, 2001)
log_prior = stats.beta.logpdf(grid, A0, B0)
post = grid_posterior(grid, log_prior, stats.binom.logpmf(3, 20, grid))
samples = sample_grid(grid, post, 10_000, seed=1)

exact = post[grid > THRESHOLD].sum()
print(f"P(p > 15%): по сетке {exact:.3f}, по выборке {np.mean(samples > THRESHOLD):.3f}")
print(f"P(p > 20%) по выборке: {np.mean(samples > 0.20):.3f}")
print(f"P(10% < p < 20%) по выборке: {np.mean((samples > 0.10) & (samples < 0.20)):.3f}")
print(f"Медиана: {np.median(samples):.3f}; 90% выборки ниже {np.quantile(samples, 0.9):.3f}")

# %% [markdown]
# Сколько выборок нужно? Оценка по выборке сама случайна. Повторим её 300 раз для разного
# числа выборок и посмотрим на разброс оценки P(p > 15%).

# %%
sizes = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
r = np.random.default_rng(11)
mc_sd = []
for n in sizes:
    est = [np.mean(r.choice(grid, size=n, p=post) > THRESHOLD) for _ in range(300)]
    mc_sd.append(np.std(est))
    print(f"выборок {n:>7,}: разброс оценки P(p > 15%) ±{np.std(est):.4f}".replace(",", " "))

# %%
fig, axes = style.figure(1, 2, size=(10, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
bins = np.arange(0.00025, 0.51, 0.01)      # граница корзины проходит ровно по порогу
below, above = samples[samples <= THRESHOLD], samples[samples > THRESHOLD]
ax.hist(below, bins=bins, color=style.GREY, label=f"≤ 15%: {np.mean(samples <= THRESHOLD):.0%} выборки")
ax.hist(above, bins=bins, color=style.C1, alpha=0.85, label=f"> 15%: {np.mean(samples > THRESHOLD):.0%} выборки")
dens = stats.beta.pdf(grid, A0 + 3, B0 + 17) * len(samples) * (bins[1] - bins[0])
ax.plot(grid, dens, color=style.TRUTH, lw=1.3, ls="--")
style.label(ax, 0.27, dens.max() * 0.55, "точный апостериор\n(пунктир)", color=style.INK2)
ax.set_xlim(0, 0.5)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("конверсия p")
ax.set_ylabel("число выборок")
ax.legend(loc="upper right")
style.title(ax, "10 000 выборок из апостериора", "3 брони из 20, априор Beta(3, 15)")

ax = axes[1]
ax.plot(sizes, mc_sd, color=style.C1, marker="o")
ax.set_xscale("log")
ax.set_xlabel("число выборок (лог. шкала)")
ax.set_ylabel("разброс оценки, ±")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
style.title(ax, "Точность оценки P(p > 15%)", "стандартное отклонение по 300 повторам")
style.save(fig, IMG / "b2_samples.png")

# %% [markdown]
# Гистограмма выборки повторяет форму апостериора, а доля выборки правее порога — это и есть
# вероятность окупаемости. Ошибка подсчёта падает как 1/√(число выборок): 10 000 выборок
# хватает для двух знаков после запятой.
#
# ## 2. Интервалы: перцентильный и HPDI
#
# Перцентильный интервал отрезает одинаковые хвосты слева и справа. Интервал наибольшей
# плотности (HPDI) — самый узкий отрезок с той же долей выборки. На симметричном апостериоре
# они совпадают, на скошенном — нет. Сравним два случая:
# — первый день продаж: 7 посетителей, ни одной брони, плоский априор;
# — апостериор из Б1: 3 брони из 20, априор по истории.

# %%
cases = {
    "день 1: 0 броней из 7, плоский априор": (0, 7, 1, 1),
    "Б1: 3 брони из 20, априор Beta(3, 15)": (3, 20, A0, B0),
}
fig, axes = style.figure(1, 2, size=(10, 3.9))
case_samples = {}
for ax, (name, (k, n, a, b)) in zip(axes, cases.items()):
    w = grid_posterior(grid, stats.beta.logpdf(np.clip(grid, 1e-9, 1 - 1e-9), a, b),
                       stats.binom.logpmf(k, n, grid))
    s = sample_grid(grid, w, 100_000, seed=3)
    case_samples[name] = s
    pi, hp = interval(s, 0.89), hpdi(s, 0.89)
    print(f"{name}: среднее {s.mean():.3f}, медиана {np.median(s):.3f}, мода {grid[np.argmax(w)]:.3f}")
    print(f"   89% перцентильный [{pi[0]:.3f}; {pi[1]:.3f}] ширина {pi[1] - pi[0]:.3f}")
    print(f"   89% HPDI          [{hp[0]:.3f}; {hp[1]:.3f}] ширина {hp[1] - hp[0]:.3f}")
    d = w / (grid[1] - grid[0])
    ax.plot(grid, d, color=style.C1)
    ymax = d.max()
    ax.plot(pi, [-0.07 * ymax] * 2, color=style.C2, lw=5, solid_capstyle="butt")
    ax.plot(hp, [-0.16 * ymax] * 2, color=style.C1, lw=5, solid_capstyle="butt")
    style.label(ax, pi[1] + 0.012, -0.07 * ymax, "перцентильный 89%")
    style.label(ax, hp[1] + 0.012, -0.16 * ymax, "HPDI 89%")
    ax.set_ylim(-0.24 * ymax, ymax * 1.08)
    ax.set_xlim(0, 0.6)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("конверсия p")
    ax.set_title(name, fontsize=11)
fig.suptitle("Два 89%-х интервала на скошенном и почти симметричном апостериоре",
             x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.save(fig, IMG / "b2_intervals.png")

# %% [markdown]
# После нуля броней из семи самая правдоподобная конверсия — около нуля, и HPDI начинается
# с нуля. Перцентильный интервал отрезает левые 5,5% и выбрасывает именно самые правдоподобные
# значения. На апостериоре из Б1 интервалы почти совпадают.
#
# ## 3. Точечная оценка — это решение
#
# Если начальник просит «одну цифру», выбор между средним, медианой и модой — это выбор
# функции потерь: во что обходится ошибка оценки. Посчитаем ожидаемые потери для каждого
# кандидата d прямо по выборке.

# %%
s0 = case_samples["день 1: 0 броней из 7, плоский априор"]
cand = np.linspace(0, 0.4, 401)
sub = s0[:20_000]
loss_abs = np.array([np.mean(np.abs(d - sub)) for d in cand])
loss_sq = np.array([np.mean((d - sub) ** 2) for d in cand])
print(f"Минимум модульных потерь при d = {cand[loss_abs.argmin()]:.3f} (медиана {np.median(s0):.3f})")
print(f"Минимум квадратичных потерь при d = {cand[loss_sq.argmin()]:.3f} (среднее {s0.mean():.3f})")
# Асимметричные потери: недооценить вдвое дороже, чем переоценить → квантиль 2/3
loss_asym = np.array([np.mean(np.where(sub > d, 2 * (sub - d), d - sub)) for d in cand])
print(f"Минимум потерь «недооценка вдвое дороже» при d = {cand[loss_asym.argmin()]:.3f} "
      f"(квантиль 2/3: {np.quantile(s0, 2 / 3):.3f})")

# %% [markdown]
# ## 4. Прогноз: апостериорное предсказательное распределение
#
# Прошло две недели. Ниже — данные по дням. Механизм в симуляции такой: каждый день приходит
# рекламный трафик с конверсией 16%, а в первые три дня ещё и посетители из рассылки по
# лояльным клиентам с конверсией 40%. В отчёте по дням источники не разделены — аналитик
# видит только посетителей и брони.

# %%
r = np.random.default_rng(9)
DAYS = 14
P_ADS, P_MAIL = 0.16, 0.40            # истинные конверсии; в жизни их никто не знает
ads_n = r.poisson(32, DAYS)            # рекламный трафик по дням
mail_n = np.zeros(DAYS, int)
mail_n[:3] = [110, 55, 20]              # рассылка по лояльным: только первые три дня
ads_k = r.binomial(ads_n, P_ADS)
mail_k = r.binomial(mail_n, P_MAIL)
n_day, k_day = ads_n + mail_n, ads_k + mail_k   # что видно в отчёте
N, K = n_day.sum(), k_day.sum()
print("Посетителей по дням:", n_day.tolist())
print("Броней по дням:     ", k_day.tolist())
print(f"Всего: {N} посетителей, {K} броней ({K / N:.1%}); из них рассылка — "
      f"{mail_n.sum()} посетителей и {mail_k.sum()} броней")

# %% [markdown]
# Модель 1: одна конверсия p для всех посетителей, априор по истории. Прогноз на следующую
# неделю: маркетинг закупает 250 посетителей. Для каждого значения p из выборки разыгрываем
# число броней Binomial(250, p) — так в прогнозе складываются две неопределённости:
# что мы не знаем p и что даже при известном p брони случайны.

# %%
N_NEXT = 250


def posterior_samples(k, n, size=20_000, seed=5):
    w = grid_posterior(grid, log_prior, stats.binom.logpmf(k, n, grid))
    return sample_grid(grid, w, size, seed=seed)


p1 = posterior_samples(K, N)
r = np.random.default_rng(8)
pred1 = r.binomial(N_NEXT, p1)                         # параметр неизвестен + шум
plug1 = r.binomial(N_NEXT, p1.mean(), size=len(p1))    # «подставили среднее»: только шум
lo, hi = hpdi(p1, 0.89)
print(f"Модель 1: конверсия {p1.mean():.3f}, 89% HPDI [{lo:.3f}; {hi:.3f}], P(p > 15%) = {np.mean(p1 > THRESHOLD):.3f}")
for name, y in [("полное предсказательное", pred1), ("подстановка среднего", plug1)]:
    a, b = interval(y, 0.89)
    print(f"   {name:<24} среднее {y.mean():.1f}, медиана {np.median(y):.0f}, sd {y.std():.2f}, 89% [{a:.0f}; {b:.0f}]")
print(f"   полное шире подстановки на {pred1.std() / plug1.std() - 1:.0%} (по sd)")

# %%
fig, ax = style.figure(size=(8, 3.9))
ys = np.arange(28, 90)
f_full = np.array([np.mean(pred1 == y) for y in ys])
f_plug = np.array([np.mean(plug1 == y) for y in ys])
ax.bar(ys, f_full, width=0.85, color=style.C1, alpha=0.8)
ax.step(ys, f_plug, where="mid", color=style.C2, lw=1.8)
style.label(ax, 29, f_plug.max() * 0.9, "оранжевая ступенька — подставили\nсреднее p: только шум данных")
style.label(ax, 29, f_plug.max() * 0.62, "синие столбики — полный прогноз:\nнеопределённость p + шум")
ax.set_xlim(27, 90)
ax.set_xlabel(f"брони на следующей неделе при {N_NEXT} посетителях")
ax.set_ylabel("доля выборки")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
style.title(ax, "Прогноз броней на неделю: полное предсказательное и подстановка среднего",
            f"модель 1: одна конверсия для всех; {N} посетителей, {K} броней за две недели")
style.save(fig, IMG / "b2_predictive.png")

# %% [markdown]
# ## 5. Проверка модели: предсказания против данных
#
# Тот же механизм прогноза можно применить к прошлому: разыграть, какими могли бы быть
# брони по дням, если модель верна, и сравнить с тем, что было. Если реальные дни
# выбиваются из предсказанных — модель чего-то не знает.

# %%
def replicate(p_samples, n_by_day, seed):
    rr = np.random.default_rng(seed)
    k_rep = rr.binomial(n_by_day[None, :], p_samples[:4000, None])
    return k_rep / n_by_day[None, :]


rep1 = replicate(p1, n_day, 9)
band1 = np.quantile(rep1, [0.055, 0.945], axis=0)
conv_day = k_day / n_day
out1 = np.where((conv_day < band1[0]) | (conv_day > band1[1]))[0] + 1
print("Модель 1: дни вне 89%-й полосы предсказаний:", out1.tolist())


# Одна общая статистика: насколько дни в сумме отклоняются от ожидаемого при данном p
# (хи-квадрат Пирсона). Сравниваем её на реальных и на разыгранных данных при тех же p.
def chi2(k_by_day, n_by_day, p):
    e = n_by_day[None, :] * p[:, None]
    return (((k_by_day - e) ** 2) / (e * (1 - p[:, None]))).sum(axis=1)


ps1 = p1[:4000]
t_obs1 = chi2(k_day[None, :], n_day, ps1)
t_rep1 = chi2(np.rint(rep1 * n_day).astype(int), n_day, ps1)
print(f"Хи-квадрат по дням: в данных медиана {np.median(t_obs1):.1f}, в разыгранных {np.median(t_rep1):.1f}; "
      f"P(разыгранный ≥ реального) = {np.mean(t_rep1 >= t_obs1):.4f}")

# %% [markdown]
# Первые дни выбиваются вверх. Выясняем у маркетинга: в эти дни шла рассылка по лояльным.
# По меткам трафика (UTM) источники можно разделить. Модель 2: конверсия только рекламного
# трафика — именно он будет на следующей неделе.

# %%
p2 = posterior_samples(ads_k.sum(), ads_n.sum())
rep2 = replicate(p2, ads_n, 10)
band2 = np.quantile(rep2, [0.055, 0.945], axis=0)
conv_ads = ads_k / ads_n
out2 = np.where((conv_ads < band2[0]) | (conv_ads > band2[1]))[0] + 1
print(f"Модель 2 (реклама: {ads_n.sum()} посетителей, {ads_k.sum()} броней): дни вне полосы {out2.tolist()}")
ps2 = p2[:4000]
t_obs2 = chi2(ads_k[None, :], ads_n, ps2)
t_rep2 = chi2(np.rint(rep2 * ads_n).astype(int), ads_n, ps2)
print(f"   хи-квадрат: P(разыгранный ≥ реального) = {np.mean(t_rep2 >= t_obs2):.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9), sharey=True)
days = np.arange(1, DAYS + 1)
for ax, band, conv, title in [
    (axes[0], band1, conv_day, "модель 1: одна p, все посетители"),
    (axes[1], band2, conv_ads, "модель 2: только рекламный трафик"),
]:
    ax.fill_between(days, band[0], band[1], color=style.GREY, alpha=0.45, lw=0, step="mid")
    inside = (conv >= band[0]) & (conv <= band[1])
    ax.scatter(days[inside], conv[inside], color=style.C1, s=30, zorder=3)
    ax.scatter(days[~inside], conv[~inside], color=style.C2, s=42, zorder=3)
    ax.set_xticks(days)
    ax.set_xlabel("день")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title(title, fontsize=11)
axes[0].set_ylabel("конверсия дня")
style.label(axes[0], 2.5, conv_day[1] + 0.005, "дни рассылки", va="center")
fig.suptitle("Проверка модели: наблюдаемая конверсия по дням и 89% предсказаний модели",
             x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Серая полоса — где модель ожидает конверсию дня; точки — данные. Данные синтетические.")
style.save(fig, IMG / "b2_ppc.png")

# %% [markdown]
# ## 6. Решение по прогнозу: сколько номеров выкупить
#
# «Чемодан» заранее выкупает у отеля в Ереване блок номеров под брони следующей недели.
# Пустой номер в блоке — убыток 3 000 ₽. Бронь, под которую номера не хватило, приходится
# закрывать по рыночной цене — минус 7 000 ₽ маржи. Ожидаемые потери для каждого размера
# блока считаем по выборке прогноза; минимум — в квантиле 7 / (3 + 7) = 0,7.

# %%
C_EMPTY, C_SHORT = 3_000, 7_000
Q = C_SHORT / (C_SHORT + C_EMPTY)                 # 0,7
pred2 = np.random.default_rng(12).binomial(N_NEXT, p2)
truth = np.random.default_rng(14).binomial(N_NEXT, P_ADS, size=200_000)   # истинное будущее (только в симуляции)
blocks = np.arange(20, 81)


def exp_loss(pred, b):
    return np.mean(C_EMPTY * np.maximum(b - pred, 0) + C_SHORT * np.maximum(pred - b, 0))


def rub(x):
    return f"{x:,.0f} ₽".replace(",", " ")


decisions = {}
for name, pred in [("модель 1", pred1), ("модель 2", pred2)]:
    losses = np.array([exp_loss(pred, b) for b in blocks])
    b_star = blocks[losses.argmin()]
    decisions[name] = (b_star, losses)
    print(f"{name}: блок {b_star} номеров (квантиль {Q:.1f} прогноза = {np.quantile(pred, Q):.0f}); "
          f"ожидаемые потери по своей модели {rub(losses.min())}, по истине {rub(exp_loss(truth, b_star))}")
true_losses = np.array([exp_loss(truth, b) for b in blocks])
best_truth = blocks[true_losses.argmin()]
print(f"Лучший блок при известной истине: {best_truth}; потери {rub(true_losses.min())}")
a, b = interval(pred2, 0.89)
lo2, hi2 = hpdi(p2, 0.89)
print(f"Модель 2: конверсия {p2.mean():.3f}, 89% HPDI [{lo2:.3f}; {hi2:.3f}], P(p > 15%) = {np.mean(p2 > THRESHOLD):.3f}")
print(f"Модель 2: прогноз броней — среднее {pred2.mean():.1f}, медиана {np.median(pred2):.0f}, 89% [{a:.0f}; {b:.0f}]")
real_next = np.random.default_rng(15).binomial(N_NEXT, P_ADS)
print(f"Что случилось на следующей неделе в симуляции: {real_next} броней")

# %% [markdown]
# Одна симуляция — один бросок кубика. Чтобы сравнить правила «полный прогноз», «подстановка
# среднего p» и «блок = средний прогноз» честно, повторим всю историю 4 000 раз: новые данные
# рекламы → апостериор → решение → потери при истинной конверсии. Для скорости берём точные
# формулы (апостериор Beta, прогноз — бета-биномиальное распределение): это то же самое,
# что выборка, только без шума подсчёта.

# %%
ys = np.arange(N_NEXT + 1)
true_pmf = stats.binom.pmf(ys, N_NEXT, P_ADS)
loss_tab = np.array([(C_EMPTY * np.maximum(b - ys, 0) + C_SHORT * np.maximum(ys - b, 0)) @ true_pmf
                     for b in range(N_NEXT + 1)])         # потери по истине для каждого блока
rr = np.random.default_rng(16)
for label, n_hist in [("2 дня рекламы", 64), ("2 недели рекламы", 448)]:
    k_sim = rr.binomial(n_hist, P_ADS, size=4_000)
    a_post, b_post = A0 + k_sim, B0 + n_hist - k_sim
    full = stats.betabinom.ppf(Q, N_NEXT, a_post, b_post).astype(int)
    plug = stats.binom.ppf(Q, N_NEXT, a_post / (a_post + b_post)).astype(int)
    mean_rule = np.rint(N_NEXT * a_post / (a_post + b_post)).astype(int)
    # Как часто реальная следующая неделя попадает в 89%-й интервал прогноза
    y_next = rr.binomial(N_NEXT, P_ADS, size=4_000)
    cov_full = np.mean((y_next >= stats.betabinom.ppf(0.055, N_NEXT, a_post, b_post))
                       & (y_next <= stats.betabinom.ppf(0.945, N_NEXT, a_post, b_post)))
    pm = a_post / (a_post + b_post)
    cov_plug = np.mean((y_next >= stats.binom.ppf(0.055, N_NEXT, pm)) & (y_next <= stats.binom.ppf(0.945, N_NEXT, pm)))
    print(f"{label} ({n_hist} посетителей): 89%-й интервал накрывает реальность — полный прогноз {cov_full:.1%}, "
          f"подстановка среднего {cov_plug:.1%}")
    print(f"   средние потери по истине — полный прогноз {rub(loss_tab[full].mean())}, "
          f"подстановка среднего {rub(loss_tab[plug].mean())}, блок = средний прогноз {rub(loss_tab[mean_rule].mean())}")
print(f"Минимум при известной истине: {rub(loss_tab.min())}")

# %%
fig, ax = style.figure(size=(8, 3.9))
ax.plot(blocks, true_losses / 1000, color=style.GREY, lw=2.5)
b2s, l2 = decisions["модель 2"]
b1s, _ = decisions["модель 1"]
ax.plot(blocks, l2 / 1000, color=style.C1)
ax.axvline(b2s, color=style.C1, lw=1, ls="--")
ax.axvline(b1s, color=style.C2, lw=1, ls="--")
style.label(ax, b2s - 0.8, l2.max() / 1000 * 0.92, f"модель 2:\nблок {b2s}", ha="right")
style.label(ax, b1s + 0.8, l2.max() / 1000 * 0.92, f"модель 1:\nблок {b1s}", ha="left")
style.label(ax, 66, l2[46] / 1000 * 0.9, "ожидаемые потери\nпо модели 2", va="top")
ax.set_xlabel("размер блока, номеров")
ax.set_ylabel("ожидаемые потери, тыс. ₽")
style.title(ax, "Ожидаемые потери от размера блока номеров",
            "пустой номер — 3 000 ₽, нехватка — 7 000 ₽; 250 посетителей на неделе")
style.note(fig, "Серая кривая — потери при истинной конверсии рекламы 16% (известна только в симуляции).")
style.save(fig, IMG / "b2_block.png")

# %% [markdown]
# Модель 1, которая не заметила рассылку, переоценивает конверсию и советует выкупить больше
# номеров, чем нужно. Модель 2 даёт решение, близкое к лучшему возможному при известной истине.
# Подстановка среднего p сужает прогноз и на малых данных обходится дороже полного прогноза;
# «блок = средний прогноз» игнорирует асимметрию потерь и проигрывает всегда.
#
# ## Задания
#
# 1. Посчитайте по выборке из раздела 1 вероятность, что конверсия «Еревана» хотя бы на треть
#    выше порога (p > 20%), и 80%-й HPDI. Сравните с перцентильным интервалом.
# 2. Сделайте трафик следующей недели неопределённым: число посетителей ~ Poisson(250).
#    Насколько расширится 89%-й интервал прогноза и сдвинется оптимальный блок?
# 3. Поменяйте цены ошибок: пустой номер 7 000 ₽, нехватка 3 000 ₽. Какой теперь квантиль
#    прогноза оптимален и как меняется сравнение трёх правил в повторной симуляции?
# 4. Придумайте статистику проверки модели, которую модель 1 проходит, хотя она неверна
#    (подсказка: общее число броней за две недели). Почему важна статистика, а не только «похоже ли»?
