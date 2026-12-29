"""Практика П11. Чувствительность и медиация.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c11.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П11. Чувствительность и медиация
#
# Два вопроса, которые руководство задаёт после любой причинной оценки:
#
# 1. **«А вдруг это не подписка, а что-то, чего вы не видите?»** Оценили по логам эффект
#    подписки «Чемодан+» на повторную бронь — насколько сильным должен быть скрытый фактор,
#    чтобы эффект исчез?
# 2. **«Через что это работает?»** A/B-тест показал, что промокод на карточке тура поднимает
#    оплаты. Он приводит больше людей в корзину или помогает дожать тех, кто уже там?
#
# В этой практике мы:
# 1. оценим эффект подписки и проведём анализ чувствительности симуляцией — контурная карта;
# 2. посчитаем E-value и сравним скрытый фактор с измеренными;
# 3. разложим эффект промокода на прямой и косвенный и покажем, где ломается наивный разбор воронки;
# 4. посмотрим на медиацию как на вмешательство: «скидка без значка» как новый вариант теста.

# %%
import sys
import warnings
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
import statsmodels.api as sm
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MultipleLocator
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from lib import style
from lib.world import logistic, make_users

style.setup()

# %% [markdown]
# ## 1. Подписка «Чемодан+»: мир со скрытым фактором
#
# 30 000 пользователей. Подписка (бесплатная отмена и кэшбэк) — воздействие `A`, повторная
# бронь в течение квартала — исход `Y`. Измерены: сегмент, вовлечённость, платформа.
# Не измерено `U` — пользователь уже планирует отпуск на ближайшие месяцы. Такие чаще
# оформляют подписку и чаще бронируют.

# %%
N = 30_000
users = make_users(N, seed=11)
regular = (users["segment"] == "постоянный").to_numpy().astype(float)
act = users["activity"].to_numpy()
web = (users["platform"] == "Веб").to_numpy().astype(float)
r = np.random.default_rng(111)                                 # свой поток: не тот же seed, что у make_users
U = (r.random(N) < 0.3).astype(float)                          # планирует отпуск: 30% пользователей

G_AU, G_YU, B_A = 1.0, 0.8, 0.3                               # U → подписка, U → бронь, подписка → бронь
p_sub = logistic(-1.7 + 0.6 * regular + 0.5 * act - 0.3 * web + G_AU * U)
A = (r.random(N) < p_sub).astype(float)


def p_book(a, u):
    """Вероятность повторной брони за квартал при подписке a и скрытом u."""
    return logistic(-1.5 + 0.6 * regular + 0.4 * act - 0.3 * web + B_A * a + G_YU * u)


Y = (r.random(N) < p_book(A, U)).astype(float)
TRUE_RD = (p_book(1, U) - p_book(0, U)).mean()
TRUE_RR = p_book(1, U).mean() / p_book(0, U).mean()
print(f"Подписка у {A.mean():.1%}; повторная бронь у {Y.mean():.1%}")
print(f"Истинный эффект подписки: разность рисков {100 * TRUE_RD:+.2f} п. п., отношение рисков {TRUE_RR:.3f}")

# %% [markdown]
# ## 2. Оценка с поправкой на измеренное
#
# Стандартизация (g-формула из П7): логистическая модель брони по подписке и измеренным
# признакам, предсказание для всех «с подпиской» и «без», разность и отношение средних.

# %%
X_COLS = ["regular", "act", "web"]
D = pd.DataFrame({"A": A, "regular": regular, "act": act, "web": web, "Y": Y})


def standardize(d):
    X = sm.add_constant(d[["A"] + X_COLS])
    m = sm.GLM(d.Y, X, family=sm.families.Binomial()).fit()
    X1, X0 = X.copy(), X.copy()
    X1["A"], X0["A"] = 1.0, 0.0
    p1, p0 = m.predict(X1).mean(), m.predict(X0).mean()
    return p1 - p0, p1 / p0, m


naive = D.Y[D.A == 1].mean() - D.Y[D.A == 0].mean()
rd, rr, m_out = standardize(D)
rb = np.random.default_rng(12)
boot = np.array([standardize(D.iloc[rb.integers(0, N, N)])[:2] for _ in range(150)])
rd_lo, rd_hi = np.percentile(boot[:, 0], [2.5, 97.5])
rr_lo, rr_hi = np.percentile(boot[:, 1], [2.5, 97.5])
print(f"Наивная разность: {100 * naive:+.2f} п. п.")
print(f"С поправкой на сегмент, вовлечённость, платформу: {100 * rd:+.2f} п. п. "
      f"[{100 * rd_lo:+.2f}; {100 * rd_hi:+.2f}], отношение рисков {rr:.3f} [{rr_lo:.3f}; {rr_hi:.3f}]")
print(f"Истина: {100 * TRUE_RD:+.2f} п. п., отношение рисков {TRUE_RR:.3f}")

# %% [markdown]
# ## 3. Анализ чувствительности симуляцией
#
# Вопрос: каким должен быть скрытый фактор, чтобы весь эффект оказался иллюзией?
# Опишем скрытый фактор двумя ручками:
#
# - **Δp** — насколько он чаще встречается у подписчиков, чем у остальных (при тех же
#   измеренных признаках), в п. п.;
# - **δ** — насколько он повышает вероятность брони, в п. п.
#
# Для каждой пары (Δp, δ) создаём мир, где подписка **не действует вовсе**, а скрытый фактор
# с такими силами есть, и прогоняем на нём наш анализ. Измеренные признаки и подписка —
# как в логах, риск брони без подписки — по нашей модели. Что он покажет — это смещение,
# которое такой фактор создаёт. Если смещение не меньше нашей оценки, эффект мог быть
# целиком иллюзией.

# %%
p_base = m_out.predict(sm.add_constant(D[["A"] + X_COLS]).assign(A=0.0)).to_numpy()   # риск без подписки по модели
DP = np.linspace(0, 0.5, 11)
DELTA = np.linspace(0, 0.3, 11)
rs = np.random.default_rng(13)
bias = np.zeros((len(DELTA), len(DP)))
warnings.simplefilter("ignore", PerfectSeparationWarning)     # при δ = 0 модель «угадывает» y_sim точно — это ожидаемо
for j, dp in enumerate(DP):
    U_sim = (rs.random(N) < 0.2 + dp * A).astype(float)        # скрытый фактор чаще у подписчиков на dp
    for i, dl in enumerate(DELTA):
        # Подписка не действует. Вместо брони 0/1 берём её вероятность: среднее то же, а карта без шума монетки
        y_sim = np.clip(p_base + dl * U_sim, 0, 1)
        bias[i, j] = standardize(D.assign(Y=y_sim))[0]
corrected = rd - bias
print("Проверка: смещение из симуляции против формулы Δp · δ (п. п.)")
for dp, dl in [(0.1, 0.1), (0.2, 0.15), (0.3, 0.3), (0.5, 0.2)]:
    j, i = np.argmin(np.abs(DP - dp)), np.argmin(np.abs(DELTA - dl))
    print(f"  Δp = {dp:.2f}, δ = {dl:.2f}: симуляция {100 * bias[i, j]:+.2f}, формула {100 * dp * dl:+.2f}")

# %% [markdown]
# Ориентиры: насколько сильны **измеренные** признаки? Для сегмента «постоянный» и для
# высокой вовлечённости (выше медианы) считаем те же две величины: насколько их доля выше
# у подписчиков при тех же остальных признаках и насколько они повышают бронь по модели.
# Скрытый фактор «сильнее сегмента» — понятная руководству формулировка.


# %%
def link_with_a(z, others):
    """Связь бинарного признака z с подпиской при тех же остальных признаках: (Δp, RR)."""
    Xz = sm.add_constant(pd.DataFrame({"A": A, **{c: D[c] for c in others}}))
    mz = sm.GLM(z, Xz, family=sm.families.Binomial()).fit()
    q1, q0 = mz.predict(Xz.assign(A=1.0)).mean(), mz.predict(Xz.assign(A=0.0)).mean()
    return q1 - q0, q1 / q0


hi_act = (act > np.median(act)).astype(float)
bench = {}
for name, z, col, lo_v, hi_v, others in [
    ("сегмент «постоянный»", regular, "regular", 0.0, 1.0, ["act", "web"]),
    ("высокая вовлечённость", hi_act, "act", act[hi_act == 0].mean(), act[hi_act == 1].mean(), ["regular", "web"]),
]:
    dp_z = link_with_a(z, others)[0]
    Xb = sm.add_constant(D[["A"] + X_COLS])
    d_z = (m_out.predict(Xb.assign(**{col: hi_v})) - m_out.predict(Xb.assign(**{col: lo_v}))).mean()
    bench[name] = (dp_z, d_z)
    print(f"Ориентир «{name}»: Δp = {100 * dp_z:.1f} п. п., δ = {100 * d_z:.1f} п. п., смещение ≈ {100 * dp_z * d_z:.2f} п. п.")
dp_u, rr_u_a = link_with_a(U, X_COLS)                            # U в логах нет — считаем только потому, что это симуляция
d_u = (p_book(A, 1) - p_book(A, 0)).mean()
print(f"Настоящий скрытый фактор (только в симуляции): Δp = {100 * dp_u:.1f} п. п., δ = {100 * d_u:.1f} п. п., "
      f"поправка по формуле: {100 * (rd - dp_u * d_u):+.2f} п. п. (истина {100 * TRUE_RD:+.2f})")
print("Чтобы объяснить весь эффект, при δ = 10 п. п. нужно Δp ≈ "
      f"{100 * rd / 0.10:.0f} п. п.; при δ = 20 п. п. — Δp ≈ {100 * rd / 0.20:.0f} п. п.")

# %%
fig, ax = style.figure(size=(8, 5.0))
cf = ax.contourf(100 * DP, 100 * DELTA, 100 * corrected, levels=np.arange(-6, 11, 1), cmap=style.DIV.reversed(),
                 norm=TwoSlopeNorm(vmin=-6, vcenter=0, vmax=10), alpha=0.9)
cs = ax.contour(100 * DP, 100 * DELTA, 100 * corrected, levels=[0], colors=[style.INK], linewidths=2.2)
cl = ax.contour(100 * DP, 100 * DELTA, 100 * (rd_lo - bias), levels=[0], colors=[style.INK], linewidths=1.3, linestyles="--")
cbar = fig.colorbar(cf, ax=ax, pad=0.02)
cbar.set_label("оценка эффекта с поправкой, п. п.", color=style.INK2)
for name, (dp_z, d_z) in bench.items():
    ax.plot(100 * dp_z, 100 * d_z, "o", color=style.SURFACE, mec=style.INK, mew=1.5, markersize=8)
    style.label(ax, 100 * dp_z + 1.2, 100 * d_z, name)
ax.plot(100 * dp_u, 100 * d_u, "*", color=style.SURFACE, mec=style.INK, mew=1.2, markersize=14)
style.label(ax, 100 * dp_u + 1.2, 100 * d_u - 0.9, "настоящий скрытый фактор\n(только в симуляции)")
style.label(ax, 39, 27.5, "эффект = 0", weight="bold")
style.label(ax, 28.5, 29.4, "нижняя граница\nинтервала = 0", color=style.INK2, fontsize=8.5, ha="right", va="top")
ax.set_xlabel("Δp: насколько скрытый фактор чаще у подписчиков, п. п.")
ax.set_ylabel("δ: насколько он повышает шанс брони, п. п.")
style.title(ax, "Сколько эффекта подписки остаётся при скрытом факторе",
            f"оценка с поправкой на измеренное {style.fmt(100 * rd, 1)} п. п.; точка сетки — симуляция мира без эффекта")
style.note(fig, "Сплошная линия — граница, где эффект исчезает; пунктир — где исчезает нижняя граница 95% интервала. "
                "Данные синтетические.")
style.save(fig, IMG / "c11_contour.png")

# %% [markdown]
# ## 4. E-value: одна цифра для отчёта
#
# E-value отвечает на тот же вопрос в шкале отношений рисков: минимальная сила связи
# скрытого фактора **и** с подпиской, **и** с бронью (одинаковая для обеих), при которой
# он может полностью объяснить наблюдаемое отношение рисков. Формула для RR > 1:
# E = RR + √(RR · (RR − 1)). Подробно — в САБ 6.5.


# %%
def e_value(rr_):
    return rr_ + np.sqrt(rr_ * (rr_ - 1)) if rr_ > 1 else 1.0


E_point, E_low = e_value(rr), e_value(rr_lo)
print(f"E-value для оценки RR = {rr:.3f}: {E_point:.2f}; для нижней границы RR = {rr_lo:.3f}: {E_low:.2f}")

# Граница в шкале отношений рисков: скрытый фактор с RR_AU = a и RR_UY = b
# может сдвинуть отношение рисков не больше чем в a · b / (a + b − 1) раз.
a_grid = np.linspace(1.01, 6, 400)


def frontier(target):
    b = target * (a_grid - 1) / (a_grid - target)
    return np.where(a_grid > target, b, np.nan)


rr_seg_a = link_with_a(regular, ["act", "web"])[1]
Xb = sm.add_constant(D[["A"] + X_COLS])
rr_seg_y = m_out.predict(Xb.assign(regular=1.0)).mean() / m_out.predict(Xb.assign(regular=0.0)).mean()
print(f"Ориентир «сегмент»: RR с подпиской {rr_seg_a:.2f}, RR с бронью {rr_seg_y:.2f}")
rr_u_y = p_book(A, 1).mean() / p_book(A, 0).mean()
bf_u = rr_u_a * rr_u_y / (rr_u_a + rr_u_y - 1)
print(f"Настоящий скрытый фактор: RR с подпиской {rr_u_a:.2f}, RR с бронью {rr_u_y:.2f}; "
      f"сдвигает RR не больше чем в {bf_u:.2f} раза: {rr:.3f} / {bf_u:.2f} = {rr / bf_u:.3f} (истина {TRUE_RR:.3f})")

fig, ax = style.figure(size=(8, 4.6))
ax.plot(a_grid, frontier(rr), color=style.C1)
ax.plot(a_grid, frontier(rr_lo), color=style.C1, ls="--", lw=1.4)
ax.plot([E_point], [E_point], "o", color=style.C1, markersize=8)
ax.plot([E_low], [E_low], "o", mfc="white", mec=style.C1, mew=1.5, markersize=7)
style.label(ax, E_point + 0.06, E_point + 0.06, f"E-value {style.fmt(E_point, 2)}", va="bottom")
style.label(ax, E_low - 0.06, E_low - 0.06, f"для нижней границы {style.fmt(E_low, 2)}", ha="right", va="top")
ax.plot([rr_seg_a], [rr_seg_y], "o", color=style.GREY, markersize=8)
style.label(ax, rr_seg_a, rr_seg_y - 0.06, "сегмент «постоянный»", color=style.INK2, ha="center", va="top")
ax.plot([rr_u_a], [rr_u_y], "*", color=style.SURFACE, mec=style.INK, mew=1.2, markersize=14)
style.label(ax, rr_u_a + 0.06, rr_u_y - 0.04, "скрытый фактор\n(симуляция)", color=style.INK2, va="top")
style.label(ax, 3.1, 2.6, "может объяснить\nвесь эффект", va="bottom")
style.label(ax, 3.1, 1.25, "не может", color=style.INK2)
ax.set_xlim(1, 4)
ax.set_ylim(1, 4)
ax.set_xlabel("связь скрытого фактора с подпиской, отношение рисков")
ax.set_ylabel("связь с бронью, отношение рисков")
style.title(ax, "Какие скрытые факторы могут объяснить отношение рисков",
            f"оценка RR = {style.fmt(rr, 2)}, нижняя граница {style.fmt(rr_lo, 2)}; выше кривой — может, ниже — нет")
style.save(fig, IMG / "c11_evalue.png")

# %% [markdown]
# ## 5. Медиация: через что работает промокод
#
# Новый сюжет. A/B-тест: половине посетителей карточки тура показывали промокод «−7% до
# конца недели», половине — нет. 40 000 посетителей. Воронка: **дошёл до корзины** (`M`) →
# **оплатил** (`Y`). Без корзины оплаты нет.
#
# Промокод действует двумя путями: значок на карточке приводит больше людей в корзину
# (косвенный путь через `M`), а скидка в чеке помогает оплатить тем, кто уже в корзине
# (прямой путь). Ещё есть **намерение** `I` — посетитель уже ввёл даты поездки: такие и
# в корзину доходят чаще, и оплачивают чаще. Это конфаундер «медиатор — исход»: рандомизация
# промокода его не убирает.

# %%
M2 = 40_000
SEED_AB = 23
r2 = np.random.default_rng(SEED_AB)
reg2 = (r2.random(M2) < 0.4).astype(float)                    # повторный клиент
intent = (r2.random(M2) < 0.35).astype(float)                 # ввёл даты поездки
promo = (r2.random(M2) < 0.5).astype(float)                   # рандомизация A/B-теста
uM, uY = r2.random(M2), r2.random(M2)                          # общие случайные числа для контрфактов


def p_cart(badge, reg=reg2, intent=intent):
    """Шанс дойти до корзины: значок промокода, повторный клиент, намерение."""
    return logistic(-1.8 + 1.3 * badge + 0.4 * reg + 2.4 * intent)


def p_pay(discount, reg=reg2, intent=intent):
    """Шанс оплатить из корзины: скидка в чеке, повторный клиент, намерение."""
    return logistic(-1.0 + 0.4 * discount + 0.4 * reg + 2.2 * intent)


def outcome(badge, discount):
    """Потенциальные исходы: корзина и оплата при заданных компонентах промокода."""
    m = (uM < p_cart(badge)).astype(float)
    return m, m * (uY < p_pay(discount))


cart, paid = outcome(promo, promo)                             # то, что видно в тесте
ab = pd.DataFrame({"promo": promo, "reg": reg2, "intent": intent, "cart": cart, "paid": paid})

# Истина: перекрёстные контрфакты известны только в симуляции
m0, y00 = outcome(0, 0)
m1, y11 = outcome(1, 1)
_, y10 = outcome(0, 1)                                         # скидка в чеке, но корзина как без промокода
TE, NDE, NIE = y11.mean() - y00.mean(), y10.mean() - y00.mean(), y11.mean() - y10.mean()
print(f"Истина: полный эффект {100 * TE:+.2f} п. п., прямой (через оплату) {100 * NDE:+.2f}, "
      f"косвенный (через корзину) {100 * NIE:+.2f}; доля косвенного {NIE / TE:.0%}")

# %%
funnel = ab.groupby("promo").agg(cart=("cart", "mean"), paid=("paid", "mean"))
funnel["pay_from_cart"] = ab[ab.cart == 1].groupby("promo").paid.mean()
funnel["intent_in_cart"] = ab[ab.cart == 1].groupby("promo").intent.mean()
print(funnel.round(4).to_string())
te_hat = funnel.paid[1] - funnel.paid[0]
print(f"Полный эффект в тесте: {100 * te_hat:+.2f} п. п. (оплатили {funnel.paid[0]:.2%} → {funnel.paid[1]:.2%})")
print(f"Наивно: корзина {100 * (funnel.cart[1] - funnel.cart[0]):+.2f} п. п., "
      f"оплата из корзины {100 * (funnel.pay_from_cart[1] - funnel.pay_from_cart[0]):+.2f} п. п.")
print(f"Истинный эффект скидки на оплату из корзины у одних и тех же людей: "
      f"{100 * (p_pay(1) - p_pay(0))[m0 == 1].mean():+.2f} п. п.")

# %%
fig, axes = style.figure(1, 3, size=(10, 3.6))
items = [("cart", "дошли до корзины"), ("pay_from_cart", "оплатили из корзины"), ("intent_in_cart", "в корзине: уже с датами")]
for ax, (col, title) in zip(axes, items):
    vals = funnel[col]
    ax.bar([0, 1], vals, color=[style.GREY, style.C1], width=0.6)
    for k, v in enumerate(vals):
        style.label(ax, k, v + 0.01, style.pct(v, 1), ha="center", va="bottom")
    ax.set_xticks([0, 1], ["без промокода", "с промокодом"])
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title(title, fontsize=11)
fig.suptitle("Воронка A/B-теста промокода по шагам", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"{style.fmt(M2, 0)} посетителей карточки тура, рандомизация 50/50, seed {SEED_AB}. Данные синтетические.")
style.save(fig, IMG / "c11_funnel.png")

# %% [markdown]
# Промокод заметно поднял долю дошедших до корзины, а оплата из корзины даже чуть снизилась.
# Вывод «скидка в чеке не работает» — ошибка: с промокодом в корзину пришли и те, кто
# ещё не выбрал даты, — они оплачивают реже. Сравнение шага воронки между группами — это
# сравнение **разных людей**: корзина — следствие и промокода, и намерения (коллайдер, П4).
#
# ## 6. Формула медиации
#
# Прямой эффект: что дала бы скидка в чеке тем, кто дошёл бы до корзины и без промокода.
# Косвенный: сколько оплат принесли дополнительно пришедшие в корзину. Считаем внутри
# слоёв признаков `C`, чтобы сравнивать сравнимых, и усредняем:
#
# - прямой = Σ P(c) · P(M=1 | без промокода, c) · [P(Y=1 | промокод, M=1, c) − P(Y=1 | без, M=1, c)];
# - косвенный = Σ P(c) · P(Y=1 | промокод, M=1, c) · [P(M=1 | промокод, c) − P(M=1 | без, c)].


# %%
def mediation(d, by):
    """Формула медиации на слоях by (дискретные признаки). Возвращает (прямой, косвенный)."""
    g = d.groupby(by + ["promo"])
    pm = g.cart.mean().unstack("promo")
    py = d[d.cart == 1].groupby(by + ["promo"]).paid.mean().unstack("promo")
    w = d.groupby(by).size() / len(d)
    nde = (w * pm[0] * (py[1] - py[0])).sum()
    nie = (w * py[1] * (pm[1] - pm[0])).sum()
    return nde, nie


rows = [("истина", TE, NDE, NIE)]
for label, by in [("формула медиации, слои: повторный клиент", ["reg"]),
                  ("формула медиации, слои: повторный + даты", ["reg", "intent"])]:
    nde_h, nie_h = mediation(ab, by)
    rows.append((label, nde_h + nie_h, nde_h, nie_h))
fn_direct = (funnel.pay_from_cart[1] - funnel.pay_from_cart[0]) * funnel.cart[0]
rows.append(("наивная воронка", te_hat, fn_direct, te_hat - fn_direct))
print("Метод                                       полный   прямой  косвенный  доля косвенного (п. п.)")
for label, te_, nde_, nie_ in rows:
    print(f"  {label:<42} {100 * te_:+.2f}   {100 * nde_:+.2f}   {100 * nie_:+.2f}     {nie_ / te_:.0%}")

boot_m = []
rb2 = np.random.default_rng(22)
for _ in range(200):
    d = ab.iloc[rb2.integers(0, M2, M2)]
    boot_m.append(mediation(d, ["reg", "intent"]))
boot_m = np.array(boot_m)
lo_m, hi_m = np.percentile(boot_m, [2.5, 97.5], axis=0)
print(f"С учётом дат: прямой [{100 * lo_m[0]:+.2f}; {100 * hi_m[0]:+.2f}], косвенный [{100 * lo_m[1]:+.2f}; {100 * hi_m[1]:+.2f}]")

# %%
fig, ax = style.figure(size=(8, 4.3))
labels = ["истина", "слои: повторный\nклиент", "слои: повторный\nклиент + даты"]
x = np.arange(3)
for k, (label, te_, nde_, nie_) in enumerate(rows[:3]):
    ax.bar(k - 0.17, 100 * nde_, width=0.32, color=style.C1)
    ax.bar(k + 0.17, 100 * nie_, width=0.32, color=style.C2)
    style.label(ax, k - 0.17, 100 * nde_ + (0.15 if nde_ >= 0 else -0.15), style.fmt(100 * nde_, 2), ha="center",
                va="bottom" if nde_ >= 0 else "top")
    style.label(ax, k + 0.17, 100 * nie_ + 0.15, style.fmt(100 * nie_, 2), ha="center", va="bottom")
ax.set_xticks(x, labels)
ax.set_ylabel("п. п. оплат")
ax.set_ylim(-2, max(100 * max(r_[2], r_[3]) for r_ in rows[:3]) * 1.25)
ax.axhline(0, color=style.INK2, lw=0.8)
ax.yaxis.set_major_locator(MultipleLocator(5))
style.label(ax, -0.45, ax.get_ylim()[1] * 0.95, "синие — прямой путь (скидка в чеке)\nоранжевые — через корзину (значок)",
            va="top", color=style.INK2)
style.title(ax, "Прямой и косвенный эффект промокода",
            "формула медиации на данных теста; без учёта дат поездки оценка смещена")
style.note(fig, "Истина посчитана по перекрёстным контрфактам — они известны только в симуляции.")
style.save(fig, IMG / "c11_mediation.png")

# %% [markdown]
# ## 7. Медиация как вмешательство: «скидка без значка»
#
# Прямой эффект — величина из мира, которого нет: промокод в чеке, но корзина «как без
# промокода». Проверить её напрямую нельзя. Зато можно спросить продуктово: промокод — это
# **две компоненты**, значок на карточке и скидка в чеке. Вариант «скидка без значка»
# (скидка сюрпризом в корзине) — реальный продукт. Если значок влияет только на корзину,
# а скидка — только на оплату, эффект такого варианта равен прямому эффекту, и его можно
# проверить новым A/B-тестом.

# %%
pred_variant = mediation(ab, ["reg", "intent"])[0]
_, y_var = outcome(0, 1)
print(f"Прогноз эффекта варианта «скидка без значка» по формуле медиации: {100 * pred_variant:+.2f} п. п.")
print(f"Истинный эффект этого варианта в симуляции: {100 * (y_var.mean() - y00.mean()):+.2f} п. п.")
# Новый тест: 20 000 посетителей, «скидка без значка» против контроля
r3 = np.random.default_rng(36)
n3 = 20_000
arm = r3.random(n3) < 0.5
g3 = (r3.random(n3) < 0.4).astype(float)
i3 = (r3.random(n3) < 0.35).astype(float)
cart3 = r3.random(n3) < p_cart(0, g3, i3)                     # значка нет ни в одной группе
pay3 = cart3 & (r3.random(n3) < p_pay(arm, g3, i3))           # скидка в чеке — только в тестовой
d3 = pay3[arm].mean() - pay3[~arm].mean()
se3 = np.sqrt(pay3[arm].mean() * (1 - pay3[arm].mean()) / arm.sum() + pay3[~arm].mean() * (1 - pay3[~arm].mean()) / (~arm).sum())
print(f"Новый тест «скидка без значка» на {n3:,} посетителях: {100 * d3:+.2f} п. п. "
      f"[{100 * (d3 - 1.96 * se3):+.2f}; {100 * (d3 + 1.96 * se3):+.2f}]".replace(",", " "))

# %% [markdown]
# ## Задания
#
# 1. Поставьте `G_AU = 0` (скрытый фактор не влияет на подписку). Где на контурной карте
#    окажется звезда и почему оценка с поправкой совпала с истиной?
# 2. Повторите сетку чувствительности для нижней границы интервала и найдите, при каком δ
#    нижняя граница обнуляется, если Δp такое же, как у сегмента.
# 3. Добавьте в мир медиации влияние промокода на намерение (например, промокод подталкивает
#    ввести даты: `intent` зависит от `promo`). Что станет с формулой медиации со слоями
#    «повторный + даты» и почему?
# 4. Сделайте скидку в чеке нулевой (`0.0 * discount` в `p_pay`). Что покажет наивная воронка,
#    а что формула медиации?
