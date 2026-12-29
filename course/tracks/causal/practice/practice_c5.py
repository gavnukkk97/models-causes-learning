"""Практика П5. Смещение отбора и измерения.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c5.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П5. Смещение отбора и измерения
#
# «Чемодан» провёл A/B-тест новой «ленты вдохновения» на главном экране приложения.
# Продакт просит: «посчитай эффект на бронирования, но только по активным — неактивные
# всё равно шум». Кажется безобидным. Посмотрим, что такой фильтр делает с честным
# рандомизированным тестом, а заодно разберём другие способы «потерять» часть людей
# или «криво» их измерить.
#
# В этой практике мы:
# 1. увидим, как фильтр «только активные» создаёт ложный эффект там, где истинный равен нулю;
# 2. поймём, когда смещение появляется, а когда нет (обе стрелки в коллайдер);
# 3. сравним три механизма «исход виден не у всех» и проверим, где помогают IP-веса, а где нет;
# 4. посмотрим на ошибки измерения: недифференциальные и дифференциальные.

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
from scipy import stats

from lib import style
from lib.world import logistic, make_users

style.setup()


def rd_ci(y, a):
    """Разность долей y между a = 1 и a = 0 и 95%-й интервал (нормальное приближение)."""
    y1, y0 = y[a == 1], y[a == 0]
    p1, p0 = y1.mean(), y0.mean()
    se = np.sqrt(p1 * (1 - p1) / len(y1) + p0 * (1 - p0) / len(y0))
    d = p1 - p0
    return d, d - 1.96 * se, d + 1.96 * se


def pp(x, d=2):
    """Доля → процентные пункты по-русски."""
    return style.fmt(100 * x, d)


# %% [markdown]
# ## 1. «Только активные»: коллайдер в рандомизированном тесте
#
# Механизм данных (в жизни его никто не знает, в симуляции мы задаём его сами):
#
# - `interest` — скрытый **интерес к поездкам** (берём `activity` из базовой таблицы «Чемодана»);
#   в логах его нет;
# - `a` — вариант теста: лента вдохновения есть (1) или нет (0), монетка 50/50;
# - `active` — «активный» пользователь (3+ сессии за две недели). Лента добавляет сессий,
#   интерес — тоже: обе стрелки ведут в `active`, это **коллайдер**;
# - `booked` — бронь за 30 дней. Зависит **только от интереса**: истинный эффект ленты равен нулю.

# %%
N = 200_000
users = make_users(N, seed=3)
interest = users["activity"].to_numpy()
r = np.random.default_rng(31)                              # свой seed: поток make_users(seed=3) не повторяем

a = (r.random(N) < 0.5).astype(int)                       # рандомизация 50/50
ALPHA, GAMMA = 1.2, 1.5                                   # лента → активность, интерес → активность
p_active = logistic(-0.5 + ALPHA * a + GAMMA * interest)
active = (r.random(N) < p_active).astype(int)
DELTA = 0.9                                               # интерес → бронь
p_book = logistic(-2.8 + 0.0 * a + DELTA * interest)      # лента на бронь не влияет
booked = (r.random(N) < p_book).astype(int)

print(f"Пользователей: {N}, бронь за 30 дней: {style.pct(booked.mean(), 1)}")
print(f"Доля активных: без ленты {style.pct(active[a == 0].mean(), 1)}, с лентой {style.pct(active[a == 1].mean(), 1)}")

groups = {"все пользователи": np.ones(N, bool), "только активные": active == 1, "только неактивные": active == 0}
res1 = {}
for name, m in groups.items():
    d, lo, hi = rd_ci(booked[m], a[m])
    res1[name] = (d, lo, hi)
    print(f"{name:<18} n = {m.sum():>7}  эффект ленты на бронь: {pp(d)} п.п. [{pp(lo)}; {pp(hi)}]")

mi0 = interest[(active == 1) & (a == 0)].mean()
mi1 = interest[(active == 1) & (a == 1)].mean()
print(f"Средний интерес среди активных: без ленты {style.fmt(mi0)}, с лентой {style.fmt(mi1)}")

# %%
fig, axes = style.figure(1, 2, size=(10.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
grid = np.linspace(-4, 4, 300)
top = 0
for arm, col, lab, mi in [(0, style.GREY, "без ленты", mi0), (1, style.C1, "с лентой", mi1)]:
    kde = stats.gaussian_kde(interest[(active == 1) & (a == arm)][:20_000])
    dens = kde(grid)
    top = max(top, dens.max())
    ax.plot(grid, dens, color=col)
    ax.axvline(mi, color=col, lw=1.2, ls=":")
    x_lab = 1.55 if arm == 0 else -1.45
    y_lab = kde(x_lab)[0]
    style.label(ax, x_lab + (0.15 if arm == 0 else -0.15), y_lab, f"активные {lab}\nсреднее {style.fmt(mi)}",
                ha="left" if arm == 0 else "right")
ax.set_ylim(0, top * 1.12)
ax.set_xlabel("скрытый интерес к поездкам")
ax.set_yticks([])
ax.set_title("Кто попал в «активные»", fontsize=11)

ax = axes[1]
names = list(res1)
for i, nm in enumerate(names):
    d, lo, hi = res1[nm]
    col = style.GREY if nm == "все пользователи" else style.C2
    ax.plot([100 * lo, 100 * hi], [i, i], color=col, lw=2.5)
    ax.plot(100 * d, i, "o", color=col, markersize=8)
    if i == 0:
        style.label(ax, 100 * hi + 0.1, i, f"{pp(d)} п.п.", ha="left")
    else:
        style.label(ax, 100 * d, i - 0.3, f"{pp(d)} п.п.", ha="center", va="bottom")
ax.axvline(0, color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, 0.06, 2.45, "истина: 0", color=style.INK2, ha="left")
ax.set_yticks(range(len(names)), names)
ax.set_ylim(-0.6, 2.7)
ax.invert_yaxis()
ax.set_xlim(-2.6, 1.6)
ax.set_xlabel("эффект ленты на бронь за 30 дней, п.п.")
ax.set_title("Оценка эффекта и 95%-й интервал", fontsize=11)
fig.suptitle("Фильтр «только активные» в честном A/B-тесте", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"Синтетические данные: n = {N:,}".replace(",", " ") + ", seed 3 и 31. Лента повышает активность, "
           "интерес повышает и активность, и бронь; на бронь лента не влияет.")
style.save(fig, IMG / "c5_active_filter.png")

# %% [markdown]
# Среди активных пользователей с лентой оказались и те, кого «дотянула» до активности сама лента,
# — люди с меньшим интересом к поездкам. Без ленты активными становятся только самые
# заинтересованные. Сравнение «активные с лентой против активных без ленты» — это сравнение
# людей с разным интересом, и лента выглядит вредной. Рандомизация была, но фильтр по
# переменной после воздействия её сломал.
#
# ## 2. Когда фильтр опасен: нужны обе стрелки
#
# Смещение появляется, только если в «активность» ведут обе стрелки: от ленты **и** от того,
# что влияет на исход. Посчитаем ожидаемую оценку среди активных точно (усредняя вероятности
# по пользователям, без случайного шума) при разной силе влияния ленты на активность.

# %%
def expected_rd_active(alpha, delta, beta=0.0, u=interest[:60_000]):
    """Ожидаемая разность долей броней среди активных и истинный эффект при заданных силах стрелок."""
    out = []
    for arm in (0, 1):
        ps = logistic(-0.5 + alpha * arm + GAMMA * u)
        py = logistic(-2.8 + beta * arm + delta * u)
        out.append((ps * py).sum() / ps.sum())
    true = (logistic(-2.8 + beta + delta * u) - logistic(-2.8 + delta * u)).mean()
    return out[1] - out[0], true


alphas = np.linspace(0, 2.5, 26)
curve_09 = np.array([expected_rd_active(al, DELTA)[0] for al in alphas])
curve_00 = np.array([expected_rd_active(al, 0.0)[0] for al in alphas])
print(f"Ожидаемое смещение среди активных при силе ленты 0: {pp(curve_09[0])} п.п.; "
      f"1,2: {pp(expected_rd_active(1.2, DELTA)[0])} п.п.; 2,5: {pp(curve_09[-1])} п.п.")
print(f"Если интерес не влияет на бронь: при силе 2,5 смещение {pp(curve_00[-1])} п.п.")

# Хуже нуля: настоящий положительный эффект может поменять знак
BETA_POS = 0.15
est_pos, true_pos = expected_rd_active(ALPHA, DELTA, beta=BETA_POS)
print(f"Истинный эффект {pp(true_pos)} п.п. → оценка среди активных {pp(est_pos)} п.п.")

# %%
fig, ax = style.figure(size=(8, 4))
ax.plot(alphas, 100 * curve_09, color=style.C1)
ax.plot(alphas, 100 * curve_00, color=style.GREY, lw=5, alpha=0.8)
ax.axhline(0, color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, 2.58, 100 * curve_09[-1], "интерес влияет\nна бронь", ha="left")
style.label(ax, 2.58, 100 * curve_00[-1] - 0.08, "интерес не влияет\nна бронь", ha="left", va="top")
style.label(ax, 0.04, 0.12, "истина: 0", color=style.INK2, ha="left", va="bottom")
ax.set_ylim(-3.8, 0.55)
ax.plot(ALPHA, 100 * expected_rd_active(ALPHA, DELTA)[0], "o", color=style.C1, markersize=7)
style.label(ax, ALPHA + 0.06, 100 * expected_rd_active(ALPHA, DELTA)[0] - 0.15, "наш тест", ha="left", va="top")
ax.set_xlim(0, 3.25)
ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5])
ax.set_xlabel("насколько лента повышает активность (коэффициент на шкале логита)")
ax.set_ylabel("оценка эффекта среди активных, п.п.")
style.title(ax, "Оценка эффекта ленты среди «активных» при разной силе стрелок",
            "ожидаемые значения без шума выборки; истинный эффект ленты на бронь равен нулю")
style.save(fig, IMG / "c5_bias_strength.png")

# %% [markdown]
# Если лента не влияет на активность (левый край), фильтр безвреден: «активность» тогда не
# коллайдер для ленты. Если интерес не влияет на бронь (серая линия), фильтр тоже безвреден:
# путь через коллайдер не доходит до исхода. Смещение — там, где обе стрелки есть, и оно
# растёт с силой каждой. В продукте обе стрелки почти всегда есть: фича делает людей активнее,
# а активные покупают чаще.
#
# ## 3. Исход виден не у всех: где помогают IP-веса
#
# Новый A/B-тест: экран бронирования с понятными условиями отмены (вариант `a`, 50/50).
# Исход — «доволен бронированием» (оценка 9–10 в опросе после поездки). В симуляции мы знаем
# исход **у всех**, а аналитик видит его только у тех, кто попал в данные (`seen`).
# Истинный эффект: +4 п.п. у каждого сегмента.
#
# Три механизма попадания в данные:
#
# - **Опрос: отклик зависит от варианта и сегмента.** Новый экран показывает ссылку на опрос
#   новичкам, и они начинают отвечать чаще. Сегмент мы видим у всех.
# - **Отзывы только от доехавших.** Отзыв оставляют после поездки. Новый экран упрощает отмену,
#   и отменяют чаще те, у кого планы «плавают» — скрытая твёрдость планов влияет и на отмену,
#   и на довольство.
# - **Опрос: отклик зависит от самой оценки.** Недовольные отвечают охотнее, а в новом варианте
#   опрос встроен в экран «Спасибо за бронь», и довольные начинают отвечать чуть чаще.
#
# IP-веса на отбор: каждого, кто попал в данные, взвешиваем на 1 / P(попал в данные | вариант,
# сегмент). Он «представляет» и себя, и похожих на него, кого мы не видим.

# %%
N3 = 200_000
users3 = make_users(N3, seed=55)
reg = (users3["segment"] == "постоянный").to_numpy().astype(int)    # наблюдаемый сегмент
r3 = np.random.default_rng(551)
a3 = (r3.random(N3) < 0.5).astype(int)
firm = r3.normal(0, 1, N3)                                         # скрытая твёрдость планов
TAU = 0.04
p_sat0 = np.clip(0.50 + 0.20 * reg + 0.15 * firm, 0.02, 0.95)       # довольство без нового экрана
sat = (r3.random(N3) < p_sat0 + TAU * a3).astype(int)              # +4 п.п. у каждого
true_rd = TAU
print(f"Истинный эффект экрана на долю довольных: {pp(true_rd)} п.п.")

mech = {}
# 1) отклик на опрос зависит от варианта и сегмента (видим и то и другое)
p_r1 = np.select([(a3 == 0) & (reg == 0), (a3 == 0) & (reg == 1), (a3 == 1) & (reg == 0)],
                 [0.10, 0.40, 0.35], default=0.45)
mech["опрос: отклик зависит\nот варианта и сегмента"] = r3.random(N3) < p_r1
# 2) отзыв только после поездки; отмена зависит от варианта и скрытой твёрдости планов
p_trip = logistic(1.6 - 1.5 * a3 + 1.5 * firm)
mech["отзывы только\nот доехавших"] = r3.random(N3) < p_trip * 0.3
# 3) отклик зависит от самой оценки: недовольные отвечают охотнее (30% против 12%),
#    а в новом варианте опрос встроен в экран «Спасибо за бронь» — довольные отвечают чуть чаще (14%)
p_r3 = np.where(sat == 1, np.where(a3 == 1, 0.14, 0.12), 0.30)
mech["опрос: отклик зависит\nот самой оценки"] = r3.random(N3) < p_r3


def naive_and_ipw(y, a, seg, seen):
    """Наивная разность долей по попавшим в данные и IPW-оценка с весами 1 / P(попал | a, seg)."""
    naive = y[seen & (a == 1)].mean() - y[seen & (a == 0)].mean()
    cell = 2 * a + seg                                             # четыре ячейки «вариант × сегмент»
    p_seen = np.bincount(cell, weights=seen, minlength=4) / np.bincount(cell, minlength=4)
    w = 1 / p_seen[cell]
    m1, m0 = seen & (a == 1), seen & (a == 0)
    ipw = np.average(y[m1], weights=w[m1]) - np.average(y[m0], weights=w[m0])
    return naive, ipw


B = 200
res3 = {}
for name, seen in mech.items():
    est = naive_and_ipw(sat, a3, reg, seen)
    boot = np.empty((B, 2))
    rb = np.random.default_rng(1)
    for b in range(B):
        i = rb.integers(0, N3, N3)
        boot[b] = naive_and_ipw(sat[i], a3[i], reg[i], seen[i])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    res3[name] = (est, lo, hi, seen.mean())
    print(f"{name.replace(chr(10), ' '):<44} видим {style.pct(seen.mean(), 1)}  наивно {pp(est[0])} п.п. "
          f"[{pp(lo[0])}; {pp(hi[0])}]  IPW {pp(est[1])} п.п. [{pp(lo[1])}; {pp(hi[1])}]")

# %%
fig, ax = style.figure(size=(8.6, 4.2))
for i, (name, (est, lo, hi, _)) in enumerate(res3.items()):
    for j, (lab, col, dy) in enumerate([("наивно", style.GREY, -0.16), ("IPW", style.C1, 0.16)]):
        ax.plot([100 * lo[j], 100 * hi[j]], [i + dy, i + dy], color=col, lw=2.5)
        ax.plot(100 * est[j], i + dy, "o", color=col, markersize=7)
        style.label(ax, 100 * hi[j] + 0.25, i + dy, f"{lab} {pp(est[j], 1)}", ha="left")
ax.axvline(100 * true_rd, color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, 100 * true_rd + 0.15, -0.62, "истина: +4 п.п.", color=style.INK2, ha="left")
ax.set_yticks(range(3), list(res3))
ax.set_ylim(-0.8, 2.5)
ax.invert_yaxis()
ax.set_xlim(-3, 10.5)
ax.set_xlabel("эффект экрана на долю довольных, п.п.")
style.title(ax, "Наивная и IPW-оценка при трёх механизмах отбора",
            "IP-веса по наблюдаемым варианту и сегменту; 95%-е бутстрап-интервалы, 200 повторов")
style.note(fig, f"Синтетические данные: n = {N3:,}".replace(",", " ") + ", seed 55 и 551. "
           "Исход известен у всех только в симуляции; аналитик видит его у попавших в данные.")
style.save(fig, IMG / "c5_selection_ipw.png")

# %% [markdown]
# IP-веса спасают, только когда попадание в данные зависит от того, что мы видим у **всех**
# (вариант и сегмент). Если отбор идёт через скрытую переменную или через сам исход, веса по
# наблюдаемому не помогают — честный ответ «на этих данных эффект не оценить» или нужен
# другой дизайн: опрос случайной подвыборки с дозвоном до неответивших, исход из логов
# вместо опроса.
#
# ## 4. Смещение измерения
#
# Новый тест: баннер кэшбэка на главной. Показ случайный (50/50), исход — бронь за 7 дней.
# Истина: 8% без баннера, 10% с баннером, эффект +2 п.п., отношение рисков 1,25.
# Аналитик видит не истинные «видел баннер» и «забронировал», а их **записи в логах**.
#
# - **Недифференциальная ошибка воздействия**: 30% показов не записались (пиксель не сработал),
#   5% непоказов записались как показы (предзагрузка). Ошибка не зависит от брони.
# - **Недифференциальная ошибка исхода**: трекинг теряет 20% броней в обеих группах.
# - **Дифференциальная ошибка исхода**: бронь из баннера открывает веб-вью, где SDK не
#   срабатывает; теряется 30% броней только у тех, кто видел баннер.
# - **Дифференциальная ошибка воздействия**: «видел ли баннер» узнаём из опроса; забронировавшие
#   вспоминают баннер чаще (80%), чем остальные (50%), и 5% «вспоминают» баннер, которого не было.

# %%
N4 = 400_000
r4 = np.random.default_rng(4)
x_true = (r4.random(N4) < 0.5).astype(int)
y_true = (r4.random(N4) < np.where(x_true == 1, 0.10, 0.08)).astype(int)

scen = {}
scen["точные логи"] = (x_true, y_true)
x_nd = np.where(x_true == 1, r4.random(N4) < 0.70, r4.random(N4) < 0.05).astype(int)
scen["воздействие: потеря показов\n(недифференциальная)"] = (x_nd, y_true)
y_nd = (y_true * (r4.random(N4) < 0.80)).astype(int)
scen["исход: потеря 20% броней\n(недифференциальная)"] = (x_true, y_nd)
y_d = (y_true * np.where(x_true == 1, r4.random(N4) < 0.70, True)).astype(int)
scen["исход: веб-вью без трекинга\n(дифференциальная)"] = (x_true, y_d)
recall = np.where(x_true == 1, np.where(y_true == 1, 0.80, 0.50), 0.05)
x_d = (r4.random(N4) < recall).astype(int)
scen["воздействие: опрос «помните?»\n(дифференциальная)"] = (x_d, y_true)

res4 = {}
for name, (x, y) in scen.items():
    d, lo, hi = rd_ci(y, x)
    rr = y[x == 1].mean() / y[x == 0].mean()
    res4[name] = (d, lo, hi, rr)
    print(f"{name.replace(chr(10), ' '):<52} RD {pp(d)} п.п. [{pp(lo)}; {pp(hi)}]  RR {style.fmt(rr)}")

# %%
fig, ax = style.figure(size=(8.6, 4.4))
for i, (name, (d, lo, hi, rr)) in enumerate(res4.items()):
    col = style.GREY if i == 0 else (style.C1 if "недифф" in name else style.C2)
    ax.plot([100 * lo, 100 * hi], [i, i], color=col, lw=2.5)
    ax.plot(100 * d, i, "o", color=col, markersize=8)
    style.label(ax, max(100 * hi, 2) + 0.15, i, f"{pp(d)} п.п.; RR {style.fmt(rr)}", ha="left")
ax.axvline(2, color=style.TRUTH, lw=1.2, ls="--")
style.label(ax, 2.06, -0.62, "истина: +2 п.п.", color=style.INK2, ha="left")
ax.axvline(0, color=style.GREY, lw=0.8)
ax.set_yticks(range(len(res4)), list(res4))
ax.set_ylim(-0.85, len(res4) - 0.4)
ax.invert_yaxis()
ax.set_xlim(-1.6, 11)
ax.set_xlabel("оценка эффекта баннера на бронь за 7 дней, п.п.")
style.title(ax, "Оценка эффекта баннера при разных ошибках в логах",
            "синий — недифференциальные ошибки, оранжевый — дифференциальные; 95%-е интервалы")
style.note(fig, f"Синтетические данные: n = {N4:,}".replace(",", " ") + ", seed 4. "
           "Истина: 8% без баннера, 10% с баннером (RR 1,25).")
style.save(fig, IMG / "c5_measurement.png")

# %% [markdown]
# Недифференциальная ошибка воздействия тянет оценку к нулю: группы «перемешиваются».
# Недифференциальная потеря броней уменьшает разность рисков в той же пропорции, что и сами
# доли, а отношение рисков почти не трогает. Дифференциальные ошибки опаснее: они могут дать
# любой знак — веб-вью без трекинга превращает полезный баннер во «вредный», а опрос
# «помните ли вы баннер?» раздувает эффект в разы. Лечится не статистикой, а проверкой логов:
# сверкой с бэкендом, A/A-тестом трекинга, исходом из независимого источника.

# %% [markdown]
# ## Задания
#
# 1. В разделе 1 поставьте `DELTA = 0` и перезапустите. Что стало с оценкой среди активных и почему?
# 2. В разделе 1 посчитайте эффект ленты на саму активность. Это честная оценка? Почему здесь
#    фильтр не нужен, а для брони — вреден?
# 3. В разделе 3 добавьте в механизм «отзывы только от доехавших» наблюдаемую переменную, которая
#    хорошо предсказывает твёрдость планов (например, `firm + шум`), и используйте её в весах.
#    Насколько IPW приблизится к истине?
# 4. В разделе 4 сделайте потерю броней дифференциальной в другую сторону (теряются брони у
#    не видевших баннер). Какой знак у смещения?
