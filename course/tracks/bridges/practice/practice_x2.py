"""Практика Х2. ML внутри причинного вывода.

Запуск из корня репозитория: python course/tracks/bridges/practice/practice_x2.py
Рисунки сохраняются в course/tracks/bridges/images/.
"""

# %% [markdown]
# # Х2. ML внутри причинного вывода
#
# «Чемодан» дарит клиентам персональную скидку на отели. В хранилище — сотни признаков
# о каждом клиенте. Маркетинг спрашивает две вещи: **сколько приносит скидка** и **кому
# её показывать**. Соблазн — обучить бустинг и посмотреть на важность признаков.
#
# В этой практике мы:
# 1. увидим, почему важность признака и «что будет, если поменять признак в модели» —
#    не причинный эффект;
# 2. проверим, как контроль на инструмент усиливает смещение от скрытого конфаундера;
# 3. соберём double ML с кросс-фиттингом своими руками и сравним с наивной оценкой,
#    линейной регрессией и ML без кросс-фиттинга;
# 4. посмотрим, как смещение без кросс-фиттинга зависит от гибкости модели поправок;
# 5. обучим аплифт-модели (T- и DR-learner) и проверим их аплифт-кривой на отложенном
#    эксперименте — и увидим, почему проверка на логах обманывает.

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
IMG = ROOT / "course" / "tracks" / "bridges" / "images"

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from lib import style
from lib.world import logistic

style.setup()

# %% [markdown]
# ## 1. Важность признака — не причинный эффект
#
# Мир с известной истиной. У клиента есть скрытое намерение поехать (в логах его нет).
# Намерение оставляет след — поиски туров за неделю до рассылки. CRM дарит скидку
# малоактивным клиентам, чтобы их «разбудить». Скидка повышает шанс зайти на страницу
# оплаты и купить. Исход — покупка тура за 30 дней.

# %%
N1 = 20_000
r = np.random.default_rng(7)
U = r.normal(size=N1)                                   # скрытое намерение: в данных его нет
act = r.normal(size=N1)                                 # активность в приложении
search = 0.9 * U + r.normal(0, 0.45, N1)                # поиски туров до рассылки: след намерения
disc = (r.random(N1) < logistic(-0.3 - 0.8 * act)).astype(float)   # скидку дарят малоактивным
noise = r.normal(size=(N1, 5))                          # платформа, город, стаж… — ни на что не влияют


def p_pay(d):            # зашёл на страницу оплаты после рассылки
    return logistic(-1.5 + 1.2 * d + 1.0 * U + 0.3 * act)


def p_buy(d, m):         # купил тур за 30 дней
    return logistic(-2.6 + 1.0 * U + 0.5 * act + 0.3 * d + 1.6 * m)


u_m, u_y = r.random(N1), r.random(N1)
pay = (u_m < p_pay(disc)).astype(float)
buy = (u_y < p_buy(disc, pay)).astype(int)


def expected_buy(d):     # ожидаемая доля покупок, если всем назначить скидку d (истина симуляции)
    pm = p_pay(d)
    return float(np.mean(pm * p_buy(d, 1) + (1 - pm) * p_buy(d, 0)))


true_disc = expected_buy(1.0) - expected_buy(0.0)
names = ["активность", "поиски туров", "скидка", "страница оплаты"] + [f"шум {i + 1}" for i in range(5)]
F = np.column_stack([act, search, disc, pay, noise])
tr = np.arange(N1) < 14_000
clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(F[tr], buy[tr])
imp = permutation_importance(clf, F[~tr], buy[~tr], scoring="roc_auc", n_repeats=5, random_state=0)
order = np.argsort(-imp.importances_mean)
print("Доля покупок:", f"{buy.mean():.1%}; скидку получили {disc.mean():.1%}")
print("Важность признаков (падение ROC AUC при перемешивании):")
for i in order:
    print(f"  {names[i]:<16} {imp.importances_mean[i]:.3f}")


def model_effect(col, new_values):
    F2 = F.copy(); F2[:, col] = new_values
    return float(clf.predict_proba(F2)[:, 1].mean() - clf.predict_proba(F)[:, 1].mean())


F1 = F.copy(); F1[:, 2] = 1
F0 = F.copy(); F0[:, 2] = 0
model_disc = float(clf.predict_proba(F1)[:, 1].mean() - clf.predict_proba(F0)[:, 1].mean())
model_search = model_effect(1, search + 1)
naive_disc = buy[disc == 1].mean() - buy[disc == 0].mean()
print(f"\nСкидка: наивная разница {100 * naive_disc:+.2f} п.п.; модель «всем скидку против никому» "
      f"{100 * model_disc:+.2f} п.п.; истина {100 * true_disc:+.2f} п.п.")
print(f"Поиски туров +1: модель {100 * model_search:+.2f} п.п.; истина +0,00 п.п. (поиски не причина покупки)")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes[0]
ys = np.arange(len(names))[::-1]
vals = imp.importances_mean[order]
cols = [style.C1 if names[i] in ("скидка",) else style.GREY for i in order]
ax.barh(ys, vals, color=cols, height=0.65)
ax.set_yticks(ys, [names[i] for i in order])
ax.set_xlabel("падение ROC AUC при перемешивании признака")
ax.set_title("Важность признаков в модели покупки", fontsize=11)

ax = axes[1]
labels = ["скидка:\nвсем против никому", "поиски туров:\n+1 ст. откл."]
model_v = [100 * model_disc, 100 * model_search]
true_v = [100 * true_disc, 0.0]
xx = np.arange(2)
ax.bar(xx - 0.19, model_v, width=0.36, color=style.C2)
ax.bar(xx + 0.19, true_v, width=0.36, color=style.GREY)
for xi, a, b_ in zip(xx, model_v, true_v):
    style.label(ax, xi - 0.19, a + 0.15, style.fmt(a, 1), ha="center", va="bottom")
    style.label(ax, xi + 0.19, b_ + 0.15, style.fmt(b_, 1), ha="center", va="bottom", color=style.INK2)
ax.axhline(0, color=style.INK2, lw=0.8)
ax.set_xticks(xx, labels)
ax.set_ylabel("изменение доли покупок, п.п.")
ax.set_ylim(top=max(model_v + true_v) * 1.25)
style.label(ax, -0.45, max(model_v + true_v) * 1.2, "оранжевые — по модели\nсерые — истина", ha="left", va="top")
ax.set_title("«Что будет, если поменять признак»", fontsize=11)
fig.suptitle("Прогнозная модель отвечает не на причинный вопрос", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"{N1:,}".replace(",", " ") + " клиентов, seed 7; бустинг обучен на 14 000, важность — на остальных 6 000. "
          "Данные синтетические.")
style.save(fig, IMG / "x2_importance.png")

# %% [markdown]
# Модель предсказывает отлично, но на вопрос «что будет, если» отвечает неверно:
# - **поиски туров** важны, потому что выдают скрытое намерение; заставить людей искать
#   туры — не значит заставить купить;
# - **скидка** теряется: её эффект идёт через страницу оплаты, а модель «держит» страницу
#   оплаты постоянной и видит только остаток.
#
# ## 2. Переменные, которые усиливают смещение
#
# Линейный мир. Размер скидки D зависит от скрытого намерения U и от признака Z —
# случайного сплита другой команды, который влиял только на размер скидки (инструмент).
# Траты Y зависят от D (эффект 1) и от U. Сравним регрессию Y на D с регрессией Y на D и Z.

# %%
N2 = 50_000
r2 = np.random.default_rng(8)
rows2 = []
for alpha in np.linspace(0, 2.0, 11):
    Z = r2.normal(size=N2)
    U2 = r2.normal(size=N2)
    D = alpha * Z + 0.7 * U2 + r2.normal(size=N2)
    Y = 1.0 * D + 1.0 * U2 + r2.normal(size=N2)
    b_d = LinearRegression().fit(D[:, None], Y).coef_[0]
    b_dz = LinearRegression().fit(np.column_stack([D, Z]), Y).coef_[0]
    r2z = alpha**2 / (alpha**2 + 0.49 + 1)           # доля разброса скидки, объяснённая Z
    rows2.append((alpha, r2z, b_d - 1, b_dz - 1))
rows2 = np.array(rows2)
print(" сила Z   доля разброса D от Z   смещение без Z   смещение с Z   во сколько раз больше")
for a, s, b1, b2 in rows2[::2]:
    print(f"{a:6.1f} {s:18.0%} {b1:16.3f} {b2:14.3f} {b2 / b1:12.1f}")

# %%
fig, ax = style.figure(size=(8, 3.9))
ax.plot(rows2[:, 1], rows2[:, 2], color=style.GREY, marker="o", ms=4)
ax.plot(rows2[:, 1], rows2[:, 3], color=style.C2, marker="o", ms=4)
style.label(ax, rows2[-1, 1], rows2[-1, 2] + 0.03, "Y ~ D: без Z", ha="right", va="bottom")
style.label(ax, rows2[-1, 1], rows2[-1, 3] + 0.03, "Y ~ D + Z: контроль на инструмент", ha="right", va="bottom")
ax.axhline(0, color=style.TRUTH, lw=1, ls="--")
style.label(ax, 0.01, 0.02, "нет смещения", va="bottom", color=style.INK2)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("доля разброса скидки, которую объясняет Z")
ax.set_ylabel("смещение оценки эффекта")
ax.set_ylim(-0.05, 0.6)
style.title(ax, "Контроль на инструмент при скрытом конфаундере",
            "истинный эффект 1; скрытое намерение влияет и на скидку, и на траты; n = 50 000")
style.note(fig, "Данные синтетические, seed 8.")
style.save(fig, IMG / "x2_amplification.png")

# %% [markdown]
# Чем лучше Z предсказывает скидку, тем меньше смещение без Z (часть разброса скидки
# «чистая») — и тем сильнее контроль на Z его усиливает: Z убирает именно чистую часть,
# а смещённая часть от U остаётся. Модель поправок в double ML, которой дали сотни
# признаков, первым делом выучит такие Z: они лучше всех предсказывают воздействие.
#
# ## 3. Double ML с кросс-фиттингом своими руками
#
# Главный мир урока. 4 000 клиентов, 200 признаков; скидку (D = 1 или 0) CRM показывала по
# трём из них, нелинейно: пороги, квадрат, взаимодействие. Исход — траты на отели за 30 дней,
# тыс. ₽. Истинный эффект скидки — 0,6 тыс. ₽ у всех. Остальные 197 признаков — шум,
# но аналитик этого не знает.
#
# Частичная линейная модель: Y = θ·D + g(X) + ε, D = m(X) + v. Double ML:
# 1. ML-модель предсказывает траты по X — ℓ(X) = E[Y | X]; остаток Ỹ = Y − ℓ̂(X);
# 2. ML-модель предсказывает скидку по X — m(X) = E[D | X]; остаток D̃ = D − m̂(X);
# 3. θ — наклон регрессии Ỹ на D̃.
# Кросс-фиттинг: данные делим на 5 групп, остатки для каждой группы считаем по моделям,
# обученным на остальных четырёх. Модели поправок — двух видов: гибкий бустинг, который
# сильно переобучается, и осторожный.

# %%
THETA = 0.6
N3, P3 = 4_000, 200
r3 = np.random.default_rng(3)
X3 = r3.normal(size=(N3, P3))
a3, v3, s3 = X3[:, 0], X3[:, 1], X3[:, 2]     # активность, доля покупок со скидкой, давность покупки
m_true = logistic(1.4 * (a3 > 0) + 1.2 * (v3 > 0.5) * (s3 < 0) + 0.5 * a3**2 - 1.3)
D3 = (r3.random(N3) < m_true).astype(float)
g_true = 1.5 * (a3 > 0) + 1.5 * (v3 > 0.5) * (s3 < 0) + 0.6 * a3**2 + 0.3 * s3
Y3 = THETA * D3 + g_true + r3.normal(0, 2.0, N3)
print(f"Скидку показали {D3.mean():.1%} клиентов; средние траты {Y3.mean():.2f} тыс. ₽")


def flexible():
    """Гибкий бустинг: крупные деревья и большой шаг — сильно переобучается."""
    return HistGradientBoostingRegressor(max_iter=60, learning_rate=0.5, max_leaf_nodes=31, max_bins=32,
                                         min_samples_leaf=2, early_stopping=False, random_state=0)


def cautious():
    """Осторожный бустинг: мелкие деревья, крупные листья."""
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=4, max_bins=32,
                                         min_samples_leaf=40, early_stopping=False, random_state=0)


def ols_slope(dt, yt):
    th = float(dt @ yt / (dt @ dt))
    eps = yt - th * dt
    se = float(np.sqrt(np.sum(dt**2 * eps**2)) / np.sum(dt**2))     # робастная стандартная ошибка
    return th, se


def r2(y, resid):
    return 1 - np.var(resid) / np.var(y)


def residuals_in_sample(make):
    """ML без кросс-фиттинга: модели учатся и предсказывают на одних и тех же клиентах."""
    return Y3 - make().fit(X3, Y3).predict(X3), D3 - make().fit(X3, D3).predict(X3)


K = 5
fold = r3.permutation(np.arange(N3) % K)


def residuals_cross_fit(make):
    """Кросс-фиттинг: остатки группы — по моделям, обученным на остальных группах."""
    y_cf, d_cf = np.zeros(N3), np.zeros(N3)
    for k in range(K):
        trn, tst = fold != k, fold == k
        y_cf[tst] = Y3[tst] - make().fit(X3[trn], Y3[trn]).predict(X3[tst])
        d_cf[tst] = D3[tst] - make().fit(X3[trn], D3[trn]).predict(X3[tst])
    return y_cf, d_cf


res3 = {}
naive = Y3[D3 == 1].mean() - Y3[D3 == 0].mean()
se_naive = np.sqrt(Y3[D3 == 1].var() / (D3 == 1).sum() + Y3[D3 == 0].var() / (D3 == 0).sum())
res3["наивная разница"] = (naive, se_naive)
lin = LinearRegression().fit(np.column_stack([D3, X3]), Y3)
Xd = np.column_stack([np.ones(N3), D3, X3])
e_lin = Y3 - lin.predict(np.column_stack([D3, X3]))
XtX_inv = np.linalg.inv(Xd.T @ Xd)
se_lin = np.sqrt((XtX_inv @ (Xd.T * e_lin**2) @ Xd @ XtX_inv)[1, 1])
res3["регрессия на 200 признаков"] = (lin.coef_[0], se_lin)
diag = {}
for name, make in [("гибкий бустинг", flexible), ("осторожный бустинг", cautious)]:
    y_in, d_in = residuals_in_sample(make)
    y_cf, d_cf = residuals_cross_fit(make)
    res3[f"{name}: без кросс-фиттинга"] = ols_slope(d_in, y_in)
    res3[f"{name}: double ML"] = ols_slope(d_cf, y_cf)
    diag[name] = (r2(Y3, y_in), r2(Y3, y_cf), r2(D3, d_in), r2(D3, d_cf), d_in.std(), d_cf.std())

print(f"\nИстинный эффект {THETA} тыс. ₽")
print("метод                                      оценка   95%-й интервал")
for k_, (th, se) in res3.items():
    print(f"{k_:<42} {th:6.3f}   [{th - 1.96 * se:.3f}; {th + 1.96 * se:.3f}]")
print(f"\nИстинный разброс случайной части скидки (D − m(X)): {np.std(D3 - m_true):.3f}")
print("модель поправок      R² трат: те же / отложенные   R² скидки: те же / отложенные   разброс остатка скидки: те же / отложенные")
for name, (a1, a2, b1, b2, c1, c2) in diag.items():
    print(f"{name:<20} {a1:14.2f} / {a2:5.2f} {b1:22.2f} / {b2:5.2f} {c1:26.3f} / {c2:5.3f}")

# %%
fig, ax = style.figure(size=(8, 4.2))
labels3 = list(res3)[::-1]
for i, k_ in enumerate(labels3):
    th, se = res3[k_]
    c = style.C1 if k_.endswith("double ML") else (style.C2 if "без кросс" in k_ else style.GREY)
    ax.plot([th - 1.96 * se, th + 1.96 * se], [i, i], color=c, lw=3, solid_capstyle="round")
    ax.scatter([th], [i], color=c, s=50, zorder=3, edgecolor="white", linewidths=1.2)
    style.label(ax, th, i + 0.12, style.fmt(th, 2), ha="center", va="bottom")
ax.axvline(THETA, color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, THETA + 0.02, len(labels3) - 0.45, f"истина {style.fmt(THETA, 1)}", ha="left", color=style.INK2)
ax.set_yticks(range(len(labels3)), labels3)
ax.set_xlabel("эффект скидки на траты за 30 дней, тыс. ₽")
ax.set_ylim(-0.6, len(labels3) - 0.2)
style.title(ax, "Оценки эффекта скидки и 95%-е интервалы",
            "4 000 клиентов, 200 признаков; истинный эффект 0,6 тыс. ₽")
style.note(fig, "Оранжевые — без кросс-фиттинга, синие — double ML с 5 группами. Данные синтетические, seed 3.")
style.save(fig, IMG / "x2_dml.png")

# %% [markdown]
# Наивная разница и линейная регрессия не справляются с нелинейным конфаундингом.
# Гибкий бустинг на тех же клиентах почти запомнил и траты, и скидку (R² около 1):
# от «случайной» части скидки в остатке почти ничего не осталось, и оценка съехала.
# С кросс-фиттингом тот же бустинг даёт оценку рядом с истиной. Осторожной модели
# кросс-фиттинг почти не нужен — но заранее вы не знаете, насколько ваша модель
# переобучится, а кросс-фиттинг стоит лишь нескольких обучений.
#
# ## 4. Гибкость модели поправок и кросс-фиттинг
#
# Почему без кросс-фиттинга оценка съезжает? Гибкая модель, обученная на тех же клиентах,
# частично запоминает их случайные отклонения — и в скидке, и в тратах. Остатки становятся
# меньше настоящих, и в них остаётся меньше той самой «случайной» вариации скидки,
# по которой считается эффект. Проверим на мини-мире с одним признаком (активностью)
# и деревом решений, гибкость которого задаёт минимальный размер листа: 200 симуляций
# по 1 000 клиентов на каждую гибкость. Истинный эффект — 1 тыс. ₽.

# %%
def mini_world(rng, n=1_000, conf=1.0):
    x = rng.uniform(-2, 2, n)
    m = logistic(conf * 1.5 * np.sin(1.5 * x))
    d = (rng.random(n) < m).astype(float)
    y = 1.0 * d + conf * 1.5 * np.sin(1.5 * x) + 0.5 * x**2 + rng.normal(0, 1, n)
    return x[:, None], d, y


def tree_fit_predict(xtr, ytr, xte, leaf):
    return DecisionTreeRegressor(min_samples_leaf=leaf, random_state=0).fit(xtr, ytr).predict(xte)


leaves = [2, 3, 5, 10, 20, 50, 100, 200]
r4 = np.random.default_rng(4)
sweep = {"без кросс-фиттинга": [], "double ML, 2 группы": []}
naive4 = []
for leaf in leaves:
    est_in, est_cf = [], []
    for _ in range(200):
        x, d, y = mini_world(r4)
        naive4.append(y[d == 1].mean() - y[d == 0].mean())
        yi = y - tree_fit_predict(x, y, x, leaf)
        di = d - tree_fit_predict(x, d, x, leaf)
        est_in.append(di @ yi / (di @ di))
        f = r4.permutation(np.arange(len(y)) % 2)
        yc, dc = np.zeros_like(y), np.zeros_like(d)
        for k in range(2):
            a_, b_ = f != k, f == k
            yc[b_] = y[b_] - tree_fit_predict(x[a_], y[a_], x[b_], leaf)
            dc[b_] = d[b_] - tree_fit_predict(x[a_], d[a_], x[b_], leaf)
        est_cf.append(dc @ yc / (dc @ dc))
    sweep["без кросс-фиттинга"].append(np.quantile(est_in, [0.1, 0.5, 0.9]).tolist() + [np.mean(est_in)])
    sweep["double ML, 2 группы"].append(np.quantile(est_cf, [0.1, 0.5, 0.9]).tolist() + [np.mean(est_cf)])
sweep = {k: np.array(v) for k, v in sweep.items()}
print(f"Мини-мир: наивная разница в среднем {np.mean(naive4):.2f} при истине 1")
print("лист   без кросс-фиттинга (среднее)   double ML (среднее)")
for i, leaf in enumerate(leaves):
    print(f"{leaf:4d} {sweep['без кросс-фиттинга'][i, 3]:20.3f} {sweep['double ML, 2 группы'][i, 3]:22.3f}")

# %%
fig, ax = style.figure(size=(8, 4.0))
for (name, arr), c, dx in zip(sweep.items(), [style.C2, style.C1], [0.97, 1.03]):
    xs = np.array(leaves) * dx
    ax.fill_between(xs, arr[:, 0], arr[:, 2], color=c, alpha=0.15, lw=0)
    ax.plot(xs, arr[:, 3], color=c, marker="o", ms=4)
ax.axhline(1.0, color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, 2.05, sweep["без кросс-фиттинга"][0, 3] - 0.04, "без кросс-фиттинга", va="top")
style.label(ax, 2.05, sweep["double ML, 2 группы"][0, 3] + 0.06, "double ML", va="bottom")
style.label(ax, 7, 1.005, "истина", ha="center", va="bottom", color=style.INK2)
ax.set_xscale("log")
ax.set_xticks(leaves, [str(v) for v in leaves])
ax.set_xlabel("минимальный размер листа дерева   (слева — гибче)")
ax.set_ylabel("оценка эффекта, тыс. ₽")
style.title(ax, "Оценка эффекта при разной гибкости модели поправок",
            "один признак, 1 000 клиентов; линия — среднее, полоса — от 10-го до 90-го процентиля 200 симуляций")
style.note(fig, "Данные синтетические, seed 4.")
style.save(fig, IMG / "x2_crossfit.png")

# %% [markdown]
# ## 5. Аплифт: кому показывать скидку
#
# Средний эффект не говорит, кому скидка нужна. Аплифт-модель оценивает эффект для
# клиента с признаками x: τ(x) = P(покупка | скидка, x) − P(покупка | без скидки, x).
# Учить её лучше всего на эксперименте. У «Чемодана» был A/B-тест скидки (половине клиентов
# случайно), 30 000 человек; для проверки отложим ещё 30 000 из того же теста.
# Отдельно есть логи, где скидку показывала CRM — активным и тем, кто, по её сигналам,
# «вот-вот купит». Этих сигналов (намерения) в выгрузке нет.

# %%
P5 = 20


def make_clients(n, rng):
    Xc = rng.normal(size=(n, P5))
    Uc = rng.normal(size=n)                          # скрытое намерение
    new = Xc[:, 0] > 0.3                             # новичок
    act_c, price = Xc[:, 1], Xc[:, 2]                # активность, чувствительность к цене
    base = -2.3 + 0.6 * act_c + 0.4 * (~new) + 0.2 * Xc[:, 3] + 0.7 * Uc
    lift = 0.05 + 0.9 * (price > 0) + 0.5 * new      # эффект на шкале логита: сильнее у чувствительных к цене и новичков
    return Xc, Uc, logistic(base), logistic(base + lift)


def outcomes(p0, p1, d, rng):
    return (rng.random(len(d)) < np.where(d == 1, p1, p0)).astype(int)


r5 = np.random.default_rng(5)
Xtr, _, p0tr, p1tr = make_clients(30_000, r5)
Dtr = (r5.random(30_000) < 0.5).astype(int)
Ytr = outcomes(p0tr, p1tr, Dtr, r5)
Xho, _, p0ho, p1ho = make_clients(30_000, r5)        # отложенный эксперимент: для проверки
Dho = (r5.random(30_000) < 0.5).astype(int)
Yho = outcomes(p0ho, p1ho, Dho, r5)
Xlg, Ulg, p0lg, p1lg = make_clients(60_000, r5)      # логи: скидку выбирала CRM
# CRM: активным и тем, кто, по её сигналам, «вот-вот купит»; сигналы намерения сильнее
# работали у клиентов, равнодушных к цене
Dlg = (r5.random(60_000) < logistic(-0.5 + 0.8 * Xlg[:, 1] + 1.5 * Ulg * (Xlg[:, 2] < 0))).astype(int)
Ylg = outcomes(p0lg, p1lg, Dlg, r5)
tau_ho = p1ho - p0ho
print(f"Эксперимент: эффект скидки {100 * (Ytr[Dtr == 1].mean() - Ytr[Dtr == 0].mean()):.2f} п.п.; "
      f"истинный средний {100 * tau_ho.mean():.2f} п.п., у клиентов от {100 * tau_ho.min():.1f} до {100 * tau_ho.max():.1f} п.п.")
print(f"Логи: скидку показали {Dlg.mean():.1%}; наивная разница "
      f"{100 * (Ylg[Dlg == 1].mean() - Ylg[Dlg == 0].mean()):.2f} п.п.")


def clf5():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=100, random_state=0)


def t_learner(X, D, Y):
    m1 = clf5().fit(X[D == 1], Y[D == 1])
    m0 = clf5().fit(X[D == 0], Y[D == 0])
    return lambda Xn: m1.predict_proba(Xn)[:, 1] - m0.predict_proba(Xn)[:, 1]


def dr_learner(X, D, Y, e=0.5):
    """DR-learner: псевдоисход с поправкой на остатки, модели исхода — с кросс-фиттингом."""
    f = np.random.default_rng(0).permutation(np.arange(len(Y)) % 2)
    phi = np.zeros(len(Y))
    for k in range(2):
        a_, b_ = f != k, f == k
        m1 = clf5().fit(X[a_ & (D == 1)], Y[a_ & (D == 1)])
        m0 = clf5().fit(X[a_ & (D == 0)], Y[a_ & (D == 0)])
        mu1, mu0 = m1.predict_proba(X[b_])[:, 1], m0.predict_proba(X[b_])[:, 1]
        phi[b_] = mu1 - mu0 + D[b_] * (Y[b_] - mu1) / e - (1 - D[b_]) * (Y[b_] - mu0) / (1 - e)
    final = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_leaf_nodes=7,
                                          min_samples_leaf=300, random_state=0).fit(X, phi)
    return final.predict


score = {
    "T-learner": t_learner(Xtr, Dtr, Ytr)(Xho),
    "DR-learner": dr_learner(Xtr, Dtr, Ytr)(Xho),
}
score_logs_model = t_learner(Xlg[:30_000], Dlg[:30_000], Ylg[:30_000])


def uplift_curve(s, D, Y, qs):
    """Дополнительные покупки на 1 000 клиентов, если дать скидку доле q с наибольшей оценкой."""
    o = np.argsort(-s)
    D, Y = D[o], Y[o]
    out = []
    for q in qs:
        k = max(int(q * len(s)), 1)
        t, c = D[:k] == 1, D[:k] == 0
        out.append((Y[:k][t].mean() - Y[:k][c].mean()) * k / len(s) * 1000 if t.any() and c.any() else 0.0)
    return np.array(out)


qs = np.linspace(0.05, 1, 20)
curves = {"истинный эффект (оракул)": uplift_curve(tau_ho, Dho, Yho, qs)}
for k_, s in score.items():
    curves[k_] = uplift_curve(s, Dho, Yho, qs)
rand_line = curves["T-learner"][-1] * qs
dq = qs[1] - qs[0]


def area(cv):          # площадь между кривой и прямой «случайно», в долях от оракула
    return float(np.sum(cv - rand_line) * dq)


a_or = area(curves["истинный эффект (оракул)"])
print("\nАплифт-кривая на отложенном эксперименте (доп. покупок на 1 000 клиентов):")
print("модель                       топ-20%   топ-40%   все   площадь над «случайно», доля оракула")
for k_, cv in curves.items():
    i20, i40 = int(np.argmin(np.abs(qs - 0.2))), int(np.argmin(np.abs(qs - 0.4)))
    print(f"{k_:<28} {cv[i20]:7.1f} {cv[i40]:9.1f} {cv[-1]:6.1f} {area(cv) / a_or:12.2f}")
corr = {k_: np.corrcoef(s, tau_ho)[0, 1] for k_, s in score.items()}
print("Корреляция оценки с истинным эффектом:", {k_: round(v, 2) for k_, v in corr.items()})

# Модель, обученная на логах: проверка на логах против проверки на эксперименте
s_lg_on_logs = score_logs_model(Xlg[30_000:])
cv_logs = uplift_curve(s_lg_on_logs, Dlg[30_000:], Ylg[30_000:], qs)
s_lg_on_ho = score_logs_model(Xho)
cv_lg_ho = uplift_curve(s_lg_on_ho, Dho, Yho, qs)
print(f"\nМодель по логам. Проверка на логах: все {cv_logs[-1]:.1f}, топ-20% {cv_logs[3]:.1f}; "
      f"на эксперименте: все {cv_lg_ho[-1]:.1f}, топ-20% {cv_lg_ho[3]:.1f}, площадь {area(cv_lg_ho) / a_or:.2f} оракула")
print(f"  корреляция её оценки с истинным эффектом: {np.corrcoef(s_lg_on_ho, tau_ho)[0, 1]:.2f}")

# %%
fig, axes = style.figure(1, 2, size=(10, 4.1), sharey=False)
ax = axes[0]
qx = np.r_[0, qs]
ax.plot(qx, np.r_[0, rand_line], color=style.GREY, lw=1.5)
ax.plot(qx, np.r_[0, curves["истинный эффект (оракул)"]], color=style.TRUTH, lw=1.2, ls="--")
ax.plot(qx, np.r_[0, curves["DR-learner"]], color=style.C1)
ax.plot(qx, np.r_[0, curves["T-learner"]], color=style.C2)
style.label(ax, 0.62, rand_line[-1] * 0.5, "случайно", color=style.INK2)
style.label(ax, 0.02, curves["истинный эффект (оракул)"].max() * 1.02, "оракул: истинный эффект", va="bottom", color=style.INK2)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("кому даём скидку: доля клиентов с наибольшей оценкой")
ax.set_ylabel("доп. покупок на 1 000 клиентов")
ax.set_title("Проверка на отложенном эксперименте", fontsize=11)
style.label(ax, 0.98, 2, "синяя — DR-learner\nоранжевая — T-learner", ha="right", va="bottom")

ax = axes[1]
ax.plot(qx, np.r_[0, cv_logs], color=style.C2)
ax.plot(qx, np.r_[0, cv_lg_ho], color=style.C1)
ax.plot(qx, np.r_[0, curves["истинный эффект (оракул)"]], color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, qs[-1], cv_logs[-1] - 3, "проверка на логах", ha="right", va="top")
style.label(ax, qs[-1], cv_lg_ho[-1] + 3, "та же модель\nна эксперименте", ha="right", va="bottom")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("доля клиентов с наибольшей оценкой")
ax.set_title("Модель, обученная на логах CRM", fontsize=11)
fig.suptitle("Аплифт-кривые: дополнительные покупки от скидки", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Отложенный эксперимент — 30 000 клиентов, логи — 30 000; пунктир — оракул, знающий истинный эффект "
                "(только в симуляции). Данные синтетические, seed 5.")
style.save(fig, IMG / "x2_qini.png")

# %% [markdown]
# Слева: обе модели лучше случайного выбора, DR-learner ближе к оракулу. Справа: на логах
# аплифт-кривая модели выглядит прекрасно — но это не эффект скидки, а то, что CRM
# показывала её клиентам, которые купили бы и так. Сравнение «получил — не получил»
# внутри группы снова смещено. Честно проверить аплифт можно только там, где воздействие
# было случайным: на эксперименте или на случайной контрольной группе.
#
# ## Задания
#
# 1. В разделе 1 уберите из модели «страницу оплаты». Как изменится ответ модели про
#    скидку и стал ли он равен истине? Что ещё мешает?
# 2. В разделе 3 замените гибкий бустинг на более осторожный (max_iter=100,
#    learning_rate=0.1, max_leaf_nodes=4, min_samples_leaf=40). Что стало с ML без
#    кросс-фиттинга и с double ML?
# 3. В разделе 3 добавьте к X3 признак-инструмент (случайный сплит, сдвигающий
#    вероятность скидки) и скрытый конфаундер. Сравните double ML с этим признаком и без него.
# 4. В разделе 5 уменьшите обучающий эксперимент до 5 000 клиентов. Что происходит
#    с аплифт-кривыми T- и DR-learner и с их площадью относительно оракула?
