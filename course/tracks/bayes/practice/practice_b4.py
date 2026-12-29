"""Практика Б4. Категории, контрасты и эстиманды.

Запуск из корня репозитория: python course/tracks/bayes/practice/practice_b4.py
Рисунки сохраняются в course/tracks/bayes/images/.
"""

# %% [markdown]
# # Б4. Категории, контрасты и эстиманды
#
# Средний чек заказа авиабилетов в «Чемодане» различается по платформам: iOS, Android, веб.
# Руководитель мобильного направления спрашивает: «Насколько iOS приносит больше Android?»
# Продакт Android-приложения спрашивает другое: «Хуже ли мы продаём тот же самый продукт?»
# Это два разных вопроса — и два разных числа.
#
# В этой практике мы:
# 1. закодируем платформу индексом, а не фиктивными переменными, и посмотрим, чем это лучше;
# 2. оценим средний чек по платформам квадратичной аппроксимацией;
# 3. посчитаем контрасты по выборке апостериора и увидим, почему сравнение интервалов обманывает;
# 4. сформулируем два эстиманда — разницу «вообще» и «при том же направлении» — и оценим оба.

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
import pandas as pd
from scipy import stats

from lib import style
from lib.bayes import hpdi, quap
from lib.world import PLATFORMS, ROUTES

style.setup()


def rub(x):
    return f"{x:,.0f}".replace(",", " ").replace("-", "−")


# %% [markdown]
# ## 0. Как появляются данные
#
# Генеративная модель (как в Б3, только с категориями):
# 1. заказ приходит с платформы: iOS 42%, Android 38%, веб 20%;
# 2. направление зависит от платформы: пользователи iOS чаще летят за границу;
# 3. чек = базовая цена направления + надбавка платформы (допродажи багажа, мест, страховок) + шум.
#
# Надбавка платформы — то, что отличает платформы «при том же направлении». Её истинные
# значения известны только в симуляции.

# %%
ROUTE_NAMES = ["Москва — Сочи", "Москва — Казань", "Москва — Стамбул", "Москва — Дубай"]
BASE = np.array([ROUTES[r] for r in ROUTE_NAMES], float)    # 14 000, 9 000, 32 000, 41 000 ₽
UPLIFT = np.array([800, 0, 450], float)                    # надбавка платформы: iOS, Android, веб
MIX = np.array([[0.30, 0.20, 0.28, 0.22],                   # iOS: половина заказов — за границу
                [0.40, 0.33, 0.17, 0.10],                   # Android
                [0.33, 0.22, 0.25, 0.20]])                  # веб
r = np.random.default_rng(11)
N = 1200
plat = r.choice(3, N, p=[0.42, 0.38, 0.20])
route = np.array([r.choice(4, p=MIX[k]) for k in plat])
check = BASE[route] + UPLIFT[plat] + r.normal(0, 3_500, N)
df = pd.DataFrame({"platform": np.array(PLATFORMS)[plat], "route": np.array(ROUTE_NAMES)[route], "check": check.round()})
print(df.groupby("platform", sort=False)["check"].agg(["count", "mean"]).round(0))
intl = df.route.isin(["Москва — Стамбул", "Москва — Дубай"]).groupby(df.platform, sort=False).mean()
print("Доля международных заказов:", {k: round(v, 3) for k, v in intl.items()})

# Истинные эстиманды (из механизма симуляции)
truth_total = MIX @ BASE + UPLIFT                 # средний чек платформы при её собственном составе направлений
print("Истина: разница «вообще» iOS − Android =", rub(truth_total[0] - truth_total[1]),
      "₽; «при том же направлении» =", rub(UPLIFT[0] - UPLIFT[1]), "₽; «вообще» iOS − веб =",
      rub(truth_total[0] - truth_total[2]), "₽")

# %% [markdown]
# ## 1. Индекс вместо фиктивных переменных
#
# Фиктивное кодирование: чек = a + b_iOS · [iOS] + b_веб · [веб]. Android становится «базой»,
# а средний чек iOS — суммой двух параметров. Если на a и b поставить одинаковые априоры,
# неопределённость iOS и веба **до данных** окажется больше, чем у Android, — только из-за
# способа записи. Индексное кодирование: у каждой платформы свой параметр α[платформа] с
# одним и тем же априором.

# %%
r = np.random.default_rng(1)
a = r.normal(20_000, 8_000, 50_000)
b_ios, b_web = r.normal(0, 8_000, 50_000), r.normal(0, 8_000, 50_000)
dummy = {"Android": a, "iOS": a + b_ios, "Веб": a + b_web}
index = {p: r.normal(20_000, 8_000, 50_000) for p in ["iOS", "Android", "Веб"]}
for p in ["iOS", "Android", "Веб"]:
    print(f"Априор среднего чека {p:<8}: фиктивные — sd {rub(dummy[p].std())} ₽; индекс — sd {rub(index[p].std())} ₽")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.6), sharey=True)
xs = np.linspace(-30_000, 70_000, 400)
for ax, (name, pri) in zip(axes, [("фиктивные переменные", dummy), ("индекс платформы", index)]):
    for p, c in zip(["iOS", "Android", "Веб"], [style.C1, style.C2, style.C3]):
        kde = stats.gaussian_kde(pri[p][:5_000])
        ax.plot(xs / 1000, kde(xs), color=c, label=p)
    ax.set_yticks([])
    ax.set_xlabel("средний чек до данных, тыс. ₽")
    ax.set_title(name, fontsize=11)
axes[0].legend(loc="upper right")
fig.suptitle("Априоры среднего чека трёх платформ при двух способах кодирования", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Слева: a, b_iOS, b_веб ~ Normal(20 000, 8 000) и Normal(0, 8 000); Android — база. Справа: α[платформа] ~ Normal(20 000, 8 000).")
style.save(fig, IMG / "b4_coding.png")

# %% [markdown]
# ## 2. Модель A: индекс платформы
#
# чек ~ Normal(α[платформа], σ); α[p] ~ Normal(20 000, 8 000); σ ~ Exponential(среднее 10 000).
# Считаем, как в Б3, в тысячах рублей.

# %%
y_k = check / 1000


def fit_model_a():
    def nlp(th):
        al, log_s = th[:3], th[3]
        s = np.exp(log_s)
        lp = stats.norm.logpdf(y_k, al[plat], s).sum()
        lp += stats.norm.logpdf(al, 20, 8).sum() + stats.expon.logpdf(s, scale=10) + log_s
        return -lp
    return quap(nlp, [20, 20, 20, np.log(10)], ["a_ios", "a_android", "a_web", "log_sigma"])


qa = fit_model_a()
sa = qa.sample(20_000, seed=2)
A = {p: sa[k] * 1000 for p, k in zip(["iOS", "Android", "Веб"], ["a_ios", "a_android", "a_web"])}
print("Модель A: средний чек по платформам")
for p, v in A.items():
    lo, hi = hpdi(v, 0.89)
    print(f"   {p:<8} {rub(v.mean())} ₽, 89% HPDI [{rub(lo)}; {rub(hi)}]")
print(f"   σ = {rub(np.exp(sa['log_sigma']).mean() * 1000)} ₽")

# %% [markdown]
# ## 3. Контраст — по выборке, а не по интервалам
#
# Отличается ли средний чек iOS от веба? Частая ошибка — сравнить интервалы: перекрываются,
# значит, разницы нет. Правильно — посчитать разность **для каждой выборки** апостериора и
# смотреть на распределение разности: это и есть контраст.

# %%
contrasts = {"iOS − Android": A["iOS"] - A["Android"], "iOS − Веб": A["iOS"] - A["Веб"], "Веб − Android": A["Веб"] - A["Android"]}
for name, c in contrasts.items():
    lo, hi = hpdi(c, 0.89)
    print(f"Контраст {name:<14} {rub(c.mean())} ₽, 89% HPDI [{rub(lo)}; {rub(hi)}], P(> 0) = {np.mean(c > 0):.3f}")
ios_lo, ios_hi = hpdi(A["iOS"], 0.89)
web_lo, web_hi = hpdi(A["Веб"], 0.89)
print(f"Интервалы iOS [{rub(ios_lo)}; {rub(ios_hi)}] и веба [{rub(web_lo)}; {rub(web_hi)}] перекрываются: {web_hi > ios_lo}")
rel = A["iOS"] / A["Android"] - 1
print(f"iOS к Android в процентах: {rel.mean():.1%}, 89% HPDI [{hpdi(rel)[0]:.1%}; {hpdi(rel)[1]:.1%}]")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.7), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
for i, (p, c) in enumerate(zip(["iOS", "Веб", "Android"], [style.C1, style.C3, style.C2])):
    lo, hi = hpdi(A[p], 0.89)
    ax.plot([lo / 1000, hi / 1000], [i, i], color=c, lw=6, solid_capstyle="butt")
    ax.plot(A[p].mean() / 1000, i, "o", color="white", markeredgecolor=c, markersize=7, mew=2)
    style.label(ax, hi / 1000 + 0.25, i, f"{p}: {style.fmt(lo / 1000, 1)}–{style.fmt(hi / 1000, 1)}")
ax.axvspan(ios_lo / 1000, web_hi / 1000, color=style.GREY, alpha=0.35, lw=0)
style.label(ax, (ios_lo + web_hi) / 2000, 0.5, "перекрытие", ha="center", color=style.INK2, fontsize=8.5)
ax.set_yticks([])
ax.set_ylim(-0.6, 2.6)
ax.set_xlim(16.5, 28.5)
ax.set_xlabel("средний чек, тыс. ₽")
style.title(ax, "89% HPDI среднего чека", "модель A: только индекс платформы")
ax = axes[1]
c = contrasts["iOS − Веб"] / 1000
lo, hi = hpdi(c, 0.89)
bins = np.linspace(-2, 5, 71)
ax.hist(c[c <= 0], bins=bins, color=style.GREY)
ax.hist(c[c > 0], bins=bins, color=style.C1, alpha=0.85)
ax.plot([lo, hi], [-60, -60], color=style.C2, lw=5, solid_capstyle="butt")
style.label(ax, hi + 0.15, -60, "89% HPDI", fontsize=9)
style.label(ax, 3.0, ax.get_ylim()[1] * 0.75, f"P(iOS > веб) = {style.fmt(np.mean(c > 0), 2)}", weight="bold")
ax.axvline(0, color=style.INK2, lw=1, ls="--")
ax.set_yticks([])
ax.set_xlabel("iOS − веб, тыс. ₽")
style.title(ax, "Контраст iOS − веб по выборке", "разность для каждой из 20 000 выборок")
style.save(fig, IMG / "b4_contrast.png")

# %% [markdown]
# Интервалы iOS и веба перекрываются, а 89%-й интервал контраста ноль не содержит. Перекрытие
# интервалов — плохой тест: разброс разности меньше суммы разбросов (он растёт как корень из
# суммы квадратов), а в моделях посложнее параметры ещё и связаны между собой.
#
# ## 4. Эстиманд: что именно мы оцениваем
#
# Контраст iOS − Android в модели A — разница средних чеков **вообще**: в него входит и то,
# что пользователи iOS чаще летят за границу. Продакту Android нужна другая величина —
# разница **при том же направлении**. Добавим направление вторым индексом.
#
# Модель B: чек ~ Normal(α[платформа] + γ[направление], σ);
# α ~ Normal(20 000, 8 000), γ ~ Normal(0, 10 000), σ ~ Exponential(среднее 10 000).

# %%
def fit_model_b():
    def nlp(th):
        al, ga, log_s = th[:3], th[3:7], th[7]
        s = np.exp(log_s)
        lp = stats.norm.logpdf(y_k, al[plat] + ga[route], s).sum()
        lp += stats.norm.logpdf(al, 20, 8).sum() + stats.norm.logpdf(ga, 0, 10).sum()
        lp += stats.expon.logpdf(s, scale=10) + log_s
        return -lp
    names = ["a_ios", "a_android", "a_web", "g_sochi", "g_kazan", "g_ist", "g_dxb", "log_sigma"]
    return quap(nlp, [20, 20, 20, 0, 0, 0, 0, np.log(5)], names)


qb = fit_model_b()
sb = qb.sample(20_000, seed=3)
B = {p: sb[k] * 1000 for p, k in zip(["iOS", "Android", "Веб"], ["a_ios", "a_android", "a_web"])}
print(f"Модель B: σ = {rub(np.exp(sb['log_sigma']).mean() * 1000)} ₽")
for p, v in B.items():
    lo, hi = hpdi(v, 0.89)
    print(f"   α[{p}] {rub(v.mean())} ₽, 89% HPDI [{rub(lo)}; {rub(hi)}] — ширина {rub(hi - lo)} ₽")
corr = np.corrcoef(B["iOS"], B["Android"])[0, 1]
print(f"   корреляция α[iOS] и α[Android] в апостериоре: {corr:.2f}")

total = A["iOS"] - A["Android"]
direct = B["iOS"] - B["Android"]
for name, c, t in [("вообще (модель A)", total, truth_total[0] - truth_total[1]),
                   ("при том же направлении (модель B)", direct, UPLIFT[0] - UPLIFT[1])]:
    lo, hi = hpdi(c, 0.89)
    print(f"iOS − Android {name:<34} {rub(c.mean())} ₽, 89% HPDI [{rub(lo)}; {rub(hi)}]; истина {rub(t)} ₽")
naive_ab = df.groupby("platform")["check"].mean()
print(f"Простая разность средних в данных: {rub(naive_ab['iOS'] - naive_ab['Android'])} ₽")
d_web = B["Веб"] - B["Android"]
print(f"Веб − Android при том же направлении: {rub(d_web.mean())} ₽, 89% HPDI [{rub(hpdi(d_web)[0])}; {rub(hpdi(d_web)[1])}], "
      f"P(> 0) = {np.mean(d_web > 0):.3f}; истина {rub(UPLIFT[2] - UPLIFT[1])} ₽")

# %%
fig, ax = style.figure(size=(8, 3.9))
bins = np.linspace(-1, 9.5, 106)
ax.hist(direct / 1000, bins=bins, color=style.C1, alpha=0.85)
ax.hist(total / 1000, bins=bins, color=style.C2, alpha=0.85)
ax.axvline((UPLIFT[0] - UPLIFT[1]) / 1000, color=style.TRUTH, lw=1.2, ls=":")
ax.axvline((truth_total[0] - truth_total[1]) / 1000, color=style.TRUTH, lw=1.2, ls=":")
ymax = ax.get_ylim()[1]
style.label(ax, direct.mean() / 1000 + 0.45, ymax * 0.8, "при том же направлении\n(модель B)")
style.label(ax, total.mean() / 1000 - 1.3, ymax * 0.8, "вообще\n(модель A)", ha="right")
ax.set_yticks([])
ax.set_xlabel("iOS − Android, тыс. ₽")
style.title(ax, "Два эстиманда — две модели — два ответа",
            "контраст среднего чека iOS − Android по выборке апостериора; 1 200 заказов")
style.note(fig, "Точечные линии — истинные значения эстимандов в симуляции.")
style.save(fig, IMG / "b4_estimands.png")

# %% [markdown]
# Модель A отвечает руководителю мобильного направления: заказ с iOS в среднем приносит на
# несколько тысяч больше, и для планирования выручки это правильное число — неважно, за
# счёт направлений или допродаж. Модель B отвечает продакту Android: при том же направлении
# разница — сотни рублей, и почти вся «пропасть» между платформами — это состав направлений.
# Какую переменную добавлять в модель, решает вопрос, а не данные: подробно — в уроке П4.
#
# ## Задания
#
# 1. Перепишите модель A через фиктивные переменные (Android — база) с априорами из раздела 1.
#    Совпадёт ли контраст iOS − Android? Чем отличаются отдельные параметры?
# 2. Посчитайте контраст «iOS − Android при том же направлении» только для заказов в Дубай —
#    по подвыборке, моделью A. Почему интервал шире, чем у модели B?
# 3. Измените механизм симуляции: пусть надбавка iOS есть только у международных заказов.
#    Что теперь означает α[iOS] − α[Android] в модели B и какой эстиманд нужен продакту?
# 4. Пусть вопрос звучит так: «Каким был бы средний чек Android, если бы его пользователи
#    летали туда же, куда пользователи iOS?» Посчитайте ответ по выборке модели B.
