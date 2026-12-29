"""Практика Б3. Генеративная модель и линейная регрессия.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b3.py
Рисунки сохраняются в course/tracks/bayes/images/.
"""

# %% [markdown]
# # Б3. Генеративная модель и линейная регрессия
#
# «Чемодан» хочет показывать в карточке рейса подсказку «когда покупать»: сколько обычно
# стоит билет Москва — Сочи, если брать его за 7, 14, 30 или 60 дней до вылета, и в каком
# диапазоне. Цена зависит от глубины бронирования — числа дней до вылета.
#
# В этой практике мы:
# 1. запишем модель как программу, которая порождает данные;
# 2. оценим простую гауссову модель цены на сетке;
# 3. заменим сетку квадратичной аппроксимацией;
# 4. проверим априоры регрессии симуляцией — до данных;
# 5. оценим байесовскую линейную регрессию и проверим, что она находит истину;
# 6. построим две полосы: неопределённость среднего и неопределённость предсказания.

# %%
import sys
import time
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
import statsmodels.api as sm
from scipy import stats

from lib import style
from lib.bayes import grid_posterior, hpdi, quap, sample_grid

style.setup()


def rub(x):
    """Рубли с пробелом между разрядами: 15443.2 → «15 443»."""
    return f"{x:,.0f}".replace(",", " ")

# %% [markdown]
# ## 1. Модель как программа
#
# Генеративная модель — это ответ на вопрос «как могли появиться эти данные», записанный
# так, чтобы его можно было запустить. Для цены билета:
# 1. покупатель выбирает, за сколько дней до вылета брать билет (глубина бронирования);
# 2. средняя цена линейно зависит от глубины: μ = α + β · (глубина − 30);
# 3. конкретная цена разбросана вокруг средней нормально со стандартным отклонением σ.
#
# α — средняя цена при покупке за 30 дней, β — на сколько рублей меняется средняя цена за
# каждый лишний день до вылета, σ — разброс цен при одной и той же глубине.

# %%
CENTER = 30                                   # глубина, к которой привязан α
TRUE = {"alpha": 15_000, "beta": -90, "sigma": 2_200}   # истина; в жизни её никто не знает


def simulate_prices(n, alpha, beta, sigma, seed):
    """Генеративная модель цены билета Москва — Сочи."""
    r = np.random.default_rng(seed)
    depth = np.clip(np.round(r.gamma(2.0, 12.0, n)), 1, 90)   # дни до вылета: чаще берут за 1–4 недели
    mu = alpha + beta * (depth - CENTER)                       # средняя цена при такой глубине
    price = r.normal(mu, sigma)                                # конкретный билет
    return depth, price


depth, price = simulate_prices(150, **TRUE, seed=3)
print(f"Билетов: {len(price)}; глубина от {depth.min():.0f} до {depth.max():.0f} дней, медиана {np.median(depth):.0f}")
print(f"Цена: среднее {rub(price.mean())} ₽, стандартное отклонение {rub(price.std(ddof=1))} ₽")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.8), sharey=True)
xs = np.linspace(1, 90, 100)
ax = axes[0]
ax.scatter(depth, price / 1000, s=14, color=style.C1, alpha=0.7)
ax.plot(xs, (TRUE["alpha"] + TRUE["beta"] * (xs - CENTER)) / 1000, color=style.TRUTH, lw=1.3, ls="--")
ax.set_title("данные: 150 билетов, seed 3", fontsize=11)
ax.set_xlabel("дней до вылета")
ax.set_ylabel("цена, тыс. ₽")
ax = axes[1]
for s, c in zip([11, 12, 13], [style.C1, style.C2, style.C3]):
    d, p = simulate_prices(150, **TRUE, seed=s)
    ax.scatter(d, p / 1000, s=10, color=c, alpha=0.55)
ax.plot(xs, (TRUE["alpha"] + TRUE["beta"] * (xs - CENTER)) / 1000, color=style.TRUTH, lw=1.3, ls="--")
ax.set_title("та же программа, ещё три запуска", fontsize=11)
ax.set_xlabel("дней до вылета")
fig.suptitle("Генеративная модель цены билета Москва — Сочи", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Пунктир — истинная средняя цена: 15 000 ₽ за 30 дней, +90 ₽ за каждый день ближе к вылету. Данные синтетические.")
style.save(fig, IMG / "b3_generative.png")

# %% [markdown]
# Одна и та же программа служит трём целям: порождает синтетические данные с известной
# истиной, позволяет проверить априоры до данных (раздел 4) и проверить, что метод оценки
# находит истину (раздел 5).
#
# ## 2. Гауссова модель на сетке
#
# Начнём без предиктора: цена ~ Normal(μ, σ). Параметров два, и апостериор ещё можно
# посчитать на сетке — как в Б1, только сетка двумерная.
# Априоры: μ ~ Normal(15 000, 5 000) — типичная цена билета на юг; σ ~ Exponential со
# средним 3 000 ₽.

# %%
mu_grid = np.linspace(14_500, 16_800, 200)
sd_grid = np.linspace(2_000, 3_400, 200)
M, SD = np.meshgrid(mu_grid, sd_grid, indexing="ij")
t0 = time.time()
log_lik = stats.norm.logpdf(price[None, None, :], M[..., None], SD[..., None]).sum(axis=2)
log_prior = stats.norm.logpdf(M, 15_000, 5_000) + stats.expon.logpdf(SD, scale=3_000)
post2d = grid_posterior(M.ravel(), log_prior.ravel(), log_lik.ravel()).reshape(M.shape)
t_grid = time.time() - t0
idx = sample_grid(np.arange(post2d.size), post2d.ravel(), 20_000, seed=4)
mu_s, sd_s = M.ravel()[idx], SD.ravel()[idx]
print(f"Сетка 200 × 200 = {rub(post2d.size)} узлов, {t_grid:.2f} с")
print(f"   μ: среднее {rub(mu_s.mean())}, sd {rub(mu_s.std())}; σ: среднее {rub(sd_s.mean())}, sd {rub(sd_s.std())}")


# %% [markdown]
# ## 3. Квадратичная аппроксимация
#
# Сетка растёт как (число узлов на параметр) в степени числа параметров. Для трёх параметров
# по 200 узлов — 8 миллионов узлов, для десяти — 10²³. Квадратичная аппроксимация
# (`lib.bayes.quap`) находит моду апостериора оптимизатором и приближает апостериор
# нормальным распределением с той же кривизной в моде. Сравним с сеткой.
#
# Важная деталь: кривизну quap считает численно, малыми шагами по параметрам. Если параметр
# измеряется десятками тысяч рублей, шаг тонет в погрешности вычислений. Поэтому считаем в
# **тысячах рублей**: параметры порядка единиц — и оптимизатору, и кривизне так удобнее.

# %%
def make_gauss(y, scale):
    """Минус лог-апостериор гауссовой модели; scale — единица измерения цены в рублях."""
    def nlp(theta):
        mu, log_sd = theta
        sd = np.exp(log_sd)
        lp = stats.norm.logpdf(y, mu, sd).sum()
        lp += stats.norm.logpdf(mu, 15_000 / scale, 5_000 / scale)
        lp += stats.expon.logpdf(sd, scale=3_000 / scale) + log_sd     # + log_sd: якобиан перехода к log σ
        return -lp
    return nlp


q_raw = quap(make_gauss(price, 1), [15_000, np.log(3_000)], ["mu", "log_sigma"])
print(f"quap в рублях:      μ = {rub(q_raw.mean[0])}, sd {rub(np.sqrt(q_raw.cov[0, 0]))} — сетка дала sd {rub(mu_s.std())}")
t0 = time.time()
qg = quap(make_gauss(price / 1000, 1000), [15, np.log(3)], ["mu", "log_sigma"])
t_quap = time.time() - t0
qs = qg.sample(20_000, seed=5)
qs["mu"] = qs["mu"] * 1000
sig_q = np.exp(qs["log_sigma"]) * 1000
print(f"quap в тыс. рублей: {t_quap:.2f} с")
print(f"   μ: среднее {rub(qs['mu'].mean())}, sd {rub(qs['mu'].std())}; σ: среднее {rub(sig_q.mean())}, sd {rub(sig_q.std())}")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9))
ax = axes[0]
ax.contourf(M, SD, post2d, levels=np.linspace(post2d.max() * 0.04, post2d.max(), 8), cmap=style.SEQ)
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
ax.scatter(qs["mu"][:400], sig_q[:400], s=3, color=style.C2, alpha=0.5)
ax.set_xlabel("μ, ₽")
ax.set_ylabel("σ, ₽")
ax.set_xlim(14_900, 16_300)
ax.set_ylim(2_350, 3_200)
style.title(ax, "Апостериор на сетке и выборка quap", "синие слои — сетка, точки — 400 выборок quap")
ax = axes[1]
w_mu = post2d.sum(axis=1)
ax.plot(mu_grid, w_mu / w_mu.max(), color=style.C1, lw=3, label="сетка 200 × 200")
dq = stats.norm.pdf(mu_grid, qg.mean[0] * 1000, np.sqrt(qg.cov[0, 0]) * 1000)
ax.plot(mu_grid, dq / dq.max(), color=style.C2, ls="--", label="квадратичная аппроксимация")
ax.set_xlim(14_900, 16_300)
ax.xaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
ax.set_yticks([])
ax.set_xlabel("μ, ₽")
ax.legend(loc="upper right")
style.title(ax, "Апостериор средней цены μ", "без предиктора, 150 билетов")
style.save(fig, IMG / "b3_grid_quap.png")

# %% [markdown]
# Кривые почти совпадают: апостериор средней цены по 150 билетам — колокол, и нормальное
# приближение здесь точное. Квадратичная аппроксимация ошибается, когда апостериор не похож
# на колокол — скошен, упирается в границу, имеет несколько вершин. Тогда нужен MCMC (Б6).
#
# ## 4. Проверка априоров симуляцией
#
# Теперь регрессия: μ = α + β · (глубина − 30). Какие априоры поставить на α и β? Не гадаем,
# а запускаем генеративную модель **без данных**: тянем α и β из априоров и смотрим, какие
# зависимости цены от глубины модель считает возможными.

# %%
PRIORS = {
    "широкие": {"alpha": (15_000, 30_000), "beta": (0, 1_000)},
    "осмысленные": {"alpha": (15_000, 4_000), "beta": (-50, 50)},
}
LIMIT = 60_000            # дороже 60 тыс. ₽ эконом в Сочи не бывает
r = np.random.default_rng(6)
grid_d = np.arange(1, 91)
prior_lines = {}
for name, pr in PRIORS.items():
    a = r.normal(*pr["alpha"], 1_000)
    b = r.normal(*pr["beta"], 1_000)
    mu_lines = a[:, None] + b[:, None] * (grid_d[None, :] - CENTER)
    bad = np.mean((mu_lines.min(axis=1) < 0) | (mu_lines.max(axis=1) > LIMIT))
    prior_lines[name] = (mu_lines, bad)
    swing = np.abs(b) * 89
    print(f"Априоры «{name}»: доля линий, выходящих за 0…60 000 ₽: {bad:.1%}; "
          f"медиана разницы цены между 1 и 90 днями {rub(np.median(swing))} ₽")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9), sharey=True)
for ax, (name, (lines, bad)) in zip(axes, prior_lines.items()):
    for ln in lines[:60]:
        ax.plot(grid_d, ln / 1000, color=style.C1, lw=0.8, alpha=0.45)
    ax.axhspan(-100, 0, color=style.GREY, alpha=0.35, lw=0)
    ax.axhspan(LIMIT / 1000, 200, color=style.GREY, alpha=0.35, lw=0)
    box = dict(facecolor="white", alpha=0.8, lw=0, pad=1.5)
    style.label(ax, 3, -8, "цена ниже нуля", color=style.INK2, bbox=box)
    style.label(ax, 3, LIMIT / 1000 + 8, "дороже 60 тыс. ₽", color=style.INK2, bbox=box)
    ax.set_ylim(-60, 120)
    ax.set_xlabel("дней до вылета")
    ax.set_title(f"априоры «{name}»: {style.pct(bad, 0)} линий в серой зоне", fontsize=11)
axes[0].set_ylabel("средняя цена μ, тыс. ₽")
fig.suptitle("Какие зависимости цены от глубины модель допускает до данных", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Слева: α ~ Normal(15 000, 30 000), β ~ Normal(0, 1 000). Справа: α ~ Normal(15 000, 4 000), β ~ Normal(−50, 50). 60 линий из каждого априора.")
style.save(fig, IMG / "b3_prior_predictive.png")

# %% [markdown]
# Широкие априоры считают возможным, что билет за 60 дней стоит минус 30 тысяч, а за день
# до вылета — 100 тысяч. Это не «нейтральность», а утверждение о мире, причём заведомо
# ложное. Осмысленные априоры опираются на то, что мы знаем о рынке: билет на юг за месяц
# стоит обычно 7–23 тыс. ₽, а ближе к вылету цена скорее растёт, чем падает.
#
# ## 5. Байесовская линейная регрессия
#
# Апостериор трёх параметров (α, β, σ) ищем квадратичной аппроксимацией — в тысячах рублей,
# как в разделе 3. σ оцениваем на логарифмической шкале, чтобы оптимизатор не уходил в
# отрицательные значения. Наружу всё возвращаем в рублях.

# %%
def make_neg_log_post(x, y_k, prior):
    """y_k — цены в тыс. ₽; априоры заданы в рублях и пересчитываются."""
    (ma, sa), (mb, sb) = prior["alpha"], prior["beta"]
    def nlp(theta):
        a, b, log_s = theta
        s = np.exp(log_s)
        lp = stats.norm.logpdf(y_k, a + b * (x - CENTER), s).sum()
        lp += stats.norm.logpdf(a, ma / 1000, sa / 1000) + stats.norm.logpdf(b, mb / 1000, sb / 1000)
        lp += stats.expon.logpdf(s, scale=3.0) + log_s
        return -lp
    return nlp


class Fit:
    """Квадратичная аппроксимация регрессии; среднее, ковариация и выборка — в рублях."""
    def __init__(self, x, y, prior):
        self.q = quap(make_neg_log_post(x, y / 1000, prior), [15, -0.05, np.log(3)], ["alpha", "beta", "log_sigma"])
        self.mean = self.q.mean[:2] * 1000
        self.cov = self.q.cov[:2, :2] * 1e6

    def sample(self, size, seed):
        s = self.q.sample(size, seed=seed)
        return {"alpha": s["alpha"] * 1000, "beta": s["beta"] * 1000, "sigma": np.exp(s["log_sigma"]) * 1000}


def fit(x, y, prior=PRIORS["осмысленные"]):
    return Fit(x, y, prior)


q = fit(depth, price)
post = q.sample(20_000, seed=7)
print(f"Апостериор (квадратичная аппроксимация), 150 билетов; корреляция α и β {q.cov[0, 1] / np.sqrt(q.cov[0, 0] * q.cov[1, 1]):.2f}:")
for name in ["alpha", "beta", "sigma"]:
    lo, hi = hpdi(post[name], 0.89)
    print(f"   {name:<6} среднее {post[name].mean():9.1f}  89% HPDI [{lo:9.1f}; {hi:9.1f}]   истина {TRUE[name]}")
ols = sm.OLS(price, sm.add_constant(depth - CENTER)).fit()
print(f"МНК (statsmodels): α = {ols.params[0]:.1f} (SE {ols.bse[0]:.1f}), β = {ols.params[1]:.2f} (SE {ols.bse[1]:.2f})")

# %% [markdown]
# Проверим метод на программе из раздела 1: 200 раз порождаем данные с известной истиной,
# оцениваем модель и смотрим, как часто 89%-й интервал для β накрывает истинные −90 ₽.

# %%
t0 = time.time()
hits, est = 0, []
for s in range(200):
    d_s, p_s = simulate_prices(150, **TRUE, seed=1_000 + s)
    q_s = fit(d_s, p_s)
    m, sd = q_s.mean[1], np.sqrt(q_s.cov[1, 1])
    hits += (m - 1.598 * sd <= TRUE["beta"] <= m + 1.598 * sd)
    est.append(m)
print(f"Калибровка: 89%-й интервал β накрыл истину в {hits / 200:.1%} из 200 симуляций; "
      f"среднее оценок β {np.mean(est):.1f}; {time.time() - t0:.1f} с")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9), sharey=True)
r = np.random.default_rng(8)
for ax, n in zip(axes, [12, 150]):
    q_n = fit(depth[:n], price[:n]) if n < 150 else q
    s_n = q_n.sample(40, seed=9)
    for a, b in zip(s_n["alpha"], s_n["beta"]):
        ax.plot(xs, (a + b * (xs - CENTER)) / 1000, color=style.C1, lw=0.9, alpha=0.35)
    ax.scatter(depth[:n], price[:n] / 1000, s=14 if n < 150 else 9, color=style.INK, alpha=0.75, zorder=3)
    ax.plot(xs, (TRUE["alpha"] + TRUE["beta"] * (xs - CENTER)) / 1000, color=style.TRUTH, lw=1.3, ls="--")
    lo, hi = hpdi(q_n.sample(20_000, seed=10)["beta"], 0.89)
    print(f"{n} билетов: β 89% HPDI [{lo:.1f}; {hi:.1f}]")
    ax.set_title(f"{n} билетов: β от {style.fmt(lo, 0)} до {style.fmt(hi, 0)} ₽/день (89%)", fontsize=11)
    ax.set_xlabel("дней до вылета")
axes[0].set_ylabel("цена, тыс. ₽")
fig.suptitle("40 правдоподобных прямых из апостериора", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Пунктир — истинная средняя цена (известна только в симуляции). Априоры «осмысленные».")
style.save(fig, IMG / "b3_posterior_lines.png")

# %% [markdown]
# ## 6. Две полосы: среднее и предсказание
#
# Вопрос «сколько в среднем стоит билет за 14 дней» и вопрос «сколько будет стоить билет,
# который купит клиент за 14 дней», — разные. Первый — про μ, и его неопределённость —
# только незнание α и β. Второй — про конкретную цену, и к незнанию добавляется разброс σ.

# %%
mu_at = post["alpha"][:, None] + post["beta"][:, None] * (grid_d[None, :] - CENTER)
r = np.random.default_rng(11)
pred_at = r.normal(mu_at, post["sigma"][:, None])
mu_band = np.array([hpdi(mu_at[:, j], 0.89) for j in range(len(grid_d))])
pred_band = np.quantile(pred_at, [0.055, 0.945], axis=0).T

for dd in [7, 14, 30, 60]:
    j = dd - 1
    print(f"За {dd:2d} дней: средняя цена {rub(mu_at[:, j].mean())} ₽, 89% [{rub(mu_band[j, 0])}; {rub(mu_band[j, 1])}]; "
          f"конкретный билет 89% [{rub(pred_band[j, 0])}; {rub(pred_band[j, 1])}]")
save = mu_at[:, 44] - mu_at[:, 13]     # 45 дней против 14
lo, hi = hpdi(save, 0.89)
print(f"Разница средней цены «за 45 дней» − «за 14 дней»: {rub(save.mean())} ₽, 89% [{rub(lo)}; {rub(hi)}]; "
      f"P(экономия > 2 500 ₽) = {np.mean(save < -2_500):.2f}")

# Как часто новые билеты попадают в каждую полосу
d_new, p_new = simulate_prices(5_000, **TRUE, seed=12)
j_new = d_new.astype(int) - 1
in_mu = np.mean((p_new >= mu_band[j_new, 0]) & (p_new <= mu_band[j_new, 1]))
in_pred = np.mean((p_new >= pred_band[j_new, 0]) & (p_new <= pred_band[j_new, 1]))
print(f"Новые билеты внутри полосы среднего: {in_mu:.1%}; внутри полосы предсказания: {in_pred:.1%}")

# %%
fig, ax = style.figure(size=(8, 4.2))
ax.fill_between(grid_d, pred_band[:, 0] / 1000, pred_band[:, 1] / 1000, color=style.GREY, alpha=0.35, lw=0)
ax.fill_between(grid_d, mu_band[:, 0] / 1000, mu_band[:, 1] / 1000, color=style.C1, alpha=0.45, lw=0)
ax.plot(grid_d, mu_at.mean(axis=0) / 1000, color=style.C1, lw=1.5)
ax.scatter(depth, price / 1000, s=9, color=style.INK, alpha=0.6, zorder=3)
style.label(ax, 66, pred_band[65, 1] / 1000 + 0.4, "89% предсказания:\nконкретный билет", va="bottom")
style.label(ax, 66, mu_band[65, 0] / 1000 - 0.5, "89% среднего:\nсредняя цена", va="top")
ax.set_xlabel("дней до вылета")
ax.set_ylabel("цена, тыс. ₽")
ax.set_xlim(0, 91)
style.title(ax, "Полоса средней цены и полоса цены конкретного билета",
            "150 билетов Москва — Сочи; квадратичная аппроксимация, априоры «осмысленные»")
style.note(fig, "Данные синтетические.")
style.save(fig, IMG / "b3_bands.png")

# %% [markdown]
# Узкая синяя полоса — где средняя цена; в неё попадает малая доля конкретных билетов.
# Широкая серая — где цена конкретного билета; в неё попадает около 89% новых билетов, как
# и обещано. Для подсказки «когда покупать» клиенту нужна серая полоса, для отчёта о рынке —
# синяя.
#
# ## Задания
#
# 1. Повторите раздел 5 с «широкими» априорами. Изменится ли апостериор на 150 билетах?
#    А на первых 12? Объясните, почему проверка априоров важнее всего на малых данных.
# 2. Измените генеративную модель: пусть ближе к вылету цена растёт быстрее (например,
#    добавьте 3 000 ₽ · exp(−глубина / 7)). Что покажут полосы линейной модели около нуля дней?
#    Как это заметить без знания истины (подсказка: остатки по глубине)?
# 3. Посчитайте по выборке, сколько экономит покупка за 30 дней вместо 7, и вероятность,
#    что экономия больше 2 000 ₽. Как бы вы сформулировали это для маркетинга?
# 4. Уменьшите выборку до 30 билетов и повторите калибровку из раздела 5. Остаётся ли
#    89%-й интервал честным?
