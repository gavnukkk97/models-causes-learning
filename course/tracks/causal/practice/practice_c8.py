"""Практика П8. Эмуляция целевого испытания и смещение бессмертного времени.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c8.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П8. Эмуляция целевого испытания
#
# В «Чемодане» есть программа лояльности: вступить в неё можно в любой момент. Продакт
# спрашивает: **удерживает ли программа пользователей?** В логах видно, что среди вступивших
# через полгода активны гораздо больше, чем среди не вступивших.
#
# Ловушка: чтобы вступить на десятой неделе, нужно до десятой недели не уйти. Вступившие
# получают «бессмертное время» — недели, когда они уже записаны в группу «вступили», но уйти
# ещё не могли по определению. Наивное сравнение показывает эффект даже там, где его нет.
#
# В этой практике мы:
# 1. смоделируем 26 недель жизни пользователей, где программа **не влияет** на удержание;
# 2. увидим, как наивное сравнение «вступившие против не вступивших» рисует эффект из ничего,
#    и почему поправка на активность не помогает;
# 3. эмулируем целевое испытание: выровняем время ноль, критерии включения и назначение
#    стратегии — последовательными испытаниями по неделям;
# 4. в мире, где эффект есть, оценим эффект намерения (ITT) и эффект соблюдения протокола
#    (per-protocol) с весами за цензурирование;
# 5. построим интервалы бутстрапом по пользователям.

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

from lib import style
from lib.world import logistic, make_users

style.setup()

N = 40_000          # пользователей
T = 26              # недель наблюдения
NEVER = 10 ** 6     # «не вступил» / «не ушёл» за время наблюдения
TRIALS = np.arange(13)   # недели старта последовательных испытаний: 0, 1, …, 12
FOLLOW = 12              # недель наблюдения в каждом испытании
B = 100                  # повторов бутстрапа


def fit_logit(X, y, w=None, b0=None, iters=50, tol=1e-9):
    """Логистическая регрессия методом Ньютона (IRLS); w — веса наблюдений, b0 — старт."""
    w = np.ones(len(y)) if w is None else w
    b = np.zeros(X.shape[1]) if b0 is None else np.array(b0, float)
    for _ in range(iters):
        p = logistic(X @ b)
        step = np.linalg.solve(X.T @ (X * (w * p * (1 - p))[:, None]), X.T @ (w * (y - p)))
        b += step
        if np.abs(step).max() < tol:
            break
    return b


def pp(x, d=2):
    x = round(100 * x, d) + 0.0   # без «−0,00»
    return style.fmt(x, d)


# %% [markdown]
# ## 1. Мир «Чемодана»: 26 недель
#
# Время дискретное, по неделям. В начале каждой недели пользователь, который ещё активен
# и не вступил, может вступить в программу; затем активный пользователь может уйти
# (перестать открывать приложение — отток). Вступление необратимо.
#
# - `act` — активность (стандартизованная), есть в логах;
# - **вступают** чаще активные: недельная вероятность logistic(−3,6 + 1,0·act);
# - **уходят** реже активные: недельная вероятность logistic(−3,0 − 0,9·act + β·вступил).
#
# В нулевом мире β = 0: программа на отток не влияет. Во втором мире β = −0,5: вступление
# снижает шансы ухода.

# %%
users = make_users(N, seed=8)
ACT = ((users["activity"] - users["activity"].mean()) / users["activity"].std()).to_numpy()
J0, J1 = -3.6, 1.0        # вступление
C0, C1 = -3.0, -0.9       # отток


def p_join(act):
    return logistic(J0 + J1 * act)


def p_churn(act, joined, beta):
    return logistic(C0 + C1 * act + beta * joined)


def simulate(beta, seed):
    """Неделя вступления и неделя ухода каждого пользователя (NEVER — не было за 26 недель)."""
    r = np.random.default_rng(seed)   # свой поток: не совпадает с потоком make_users
    join_w = np.full(N, NEVER)
    churn_w = np.full(N, NEVER)
    for t in range(T):
        alive = churn_w == NEVER
        cand = alive & (join_w == NEVER)
        joins = cand & (r.uniform(size=N) < p_join(ACT))
        join_w[joins] = t
        joined = (join_w <= t).astype(float)
        churns = alive & (r.uniform(size=N) < p_churn(ACT, joined, beta))
        churn_w[churns] = t
    return join_w, churn_w


join0, churn0 = simulate(0.0, seed=81)
ever0 = join0 < NEVER
alive26 = churn0 == NEVER
print(f"Пользователей {style.fmt(N, 0)}; за 26 недель вступили {style.pct(ever0.mean(), 1)}; "
      f"активны через 26 недель {style.pct(alive26.mean(), 1)}")
print(f"Медиана недели вступления среди вступивших: {np.median(join0[ever0]):.0f}")

# %% [markdown]
# ## 2. Наивное сравнение: эффект из ничего
#
# Сравним удержание на 26-й неделе у тех, кто когда-либо вступил, и у тех, кто не вступил.
# Затем «поправим на активность» — взвесим группы так, чтобы активность в них совпала
# (IP-веса из П7).

# %%
def ipw_diff(a, y, act, w_user=None):
    """Разница долей с IP-весами по активности (модель пропенсити — логистическая по act)."""
    w_user = np.ones(len(a)) if w_user is None else w_user
    X = np.column_stack([np.ones(len(a)), act])
    e = logistic(X @ fit_logit(X, a.astype(float), w_user))
    w = w_user * np.where(a, 1 / e, 1 / (1 - e))
    return np.sum(w * a * y) / np.sum(w * a) - np.sum(w * (~a) * y) / np.sum(w * (~a))


naive_raw = alive26[ever0].mean() - alive26[~ever0].mean()
naive_adj = ipw_diff(ever0, alive26, ACT)
print(f"Активны через 26 недель: вступившие {style.pct(alive26[ever0].mean(), 1)}, "
      f"не вступившие {style.pct(alive26[~ever0].mean(), 1)}")
print(f"Наивный «эффект» программы: {pp(naive_raw, 1)} п.п.; с поправкой на активность: {pp(naive_adj, 1)} п.п. "
      f"(истина 0)")
print(f"Активность: вступившие {style.fmt(ACT[ever0].mean())}, не вступившие {style.fmt(ACT[~ever0].mean())}")

# Сколько «бессмертного времени» у вступивших
print(f"Средняя неделя вступления у вступивших: {style.fmt(join0[ever0].mean(), 1)} — "
      f"столько недель они не могли уйти, будучи записаны во «вступившие»")
gone_early = (churn0 < 4) & ~ever0
print(f"Ушли в первые 4 недели: {style.pct((churn0 < 4).mean(), 1)} всех; все они — в группе «не вступили»")

# %% [markdown]
# ### Рисунок: дорожки пользователей
#
# Возьмём несколько пользователей и нарисуем их жизнь по неделям. У вступивших отрезок до
# вступления — «бессмертное время»: в наивном анализе он засчитан программе.

# %%
r_pick = np.random.default_rng(82)
pick_j = r_pick.choice(np.where(ever0 & (join0 >= 4) & (join0 <= 18))[0], 5, replace=False)
pick_n = np.concatenate([
    r_pick.choice(np.where(~ever0 & (churn0 < 8))[0], 3, replace=False),
    r_pick.choice(np.where(~ever0 & (churn0 >= 8))[0], 2, replace=False),
])
lanes = list(pick_j[np.argsort(join0[pick_j])]) + list(pick_n[np.argsort(-churn0[pick_n])])

fig, ax = style.figure(size=(9, 4.6))
for k, i in enumerate(lanes):
    y = len(lanes) - k
    end = T if churn0[i] == NEVER else churn0[i] + 1
    if join0[i] < NEVER:
        ax.plot([0, join0[i]], [y, y], color=style.C2, lw=6, solid_capstyle="butt", alpha=0.45)
        ax.plot([join0[i], end], [y, y], color=style.C1, lw=6, solid_capstyle="butt")
        ax.plot(join0[i], y, marker="|", color=style.INK, ms=14, mew=2)
    else:
        ax.plot([0, end], [y, y], color=style.GREY, lw=6, solid_capstyle="butt")
    if churn0[i] != NEVER:
        ax.plot(end, y, marker="x", color=style.INK, ms=8, mew=2)
ax.axhline(5.5, color=style.GREY, lw=0.8)
style.label(ax, T + 0.4, 8, "вступили —\nв наивном\nанализе «в\nпрограмме»\nс недели 0", fontsize=9)
style.label(ax, T + 0.4, 3, "не вступили —\nсюда попали\nвсе, кто ушёл\nрано", fontsize=9)
ax.set_xlim(0, T + 6)
ax.set_xticks([0, 5, 10, 15, 20, 26])
ax.set_yticks([])
ax.set_xlabel("неделя наблюдения")
ax.grid(axis="y", visible=False)
for x, txt, col in [(0.5, "бессмертное время", style.C2), (9.5, "в программе", style.C1), (16.5, "без программы", style.GREY)]:
    ax.plot([x, x + 1.2], [11.2, 11.2], color=col, lw=6, alpha=0.45 if col == style.C2 else 1)
    style.label(ax, x + 1.6, 11.2, txt, fontsize=9)
ax.plot(23.3, 11.2, marker="x", color=style.INK, ms=7, mew=2)
style.label(ax, 23.8, 11.2, "ушёл", fontsize=9)
ax.set_ylim(0.3, 11.8)
style.title(ax, "Дорожки десяти пользователей: вступление и уход по неделям",
            "| — неделя вступления; программа на отток не влияет")
style.note(fig, "Синтетические данные: n = 40 000, seed 8 и 81; пользователи выбраны случайно (seed 82).")
style.save(fig, IMG / "c8_timeline.png")

# %% [markdown]
# ## 3. Эмуляция целевого испытания: время ноль
#
# Какое испытание мы хотели бы провести? «Возьмём активных пользователей, ещё не вступивших
# в программу; случайно половину запишем в программу сейчас, половину — нет; сравним, кто
# останется активен через 12 недель». У такого испытания одно время ноль: момент, когда
# человек **подходит под критерии**, получает стратегию и начинает наблюдаться.
#
# В логах такой момент есть каждую неделю. Поэтому эмулируем **последовательность испытаний**:
# для каждой недели w = 0, …, 12
#
# - **включаем** тех, кто в начале недели w активен и ещё не вступил;
# - «**назначение**» — вступил на неделе w (против «не вступил на неделе w»);
# - **исход** — активен ли через 12 недель (к концу недели w + 11);
# - вместо рандомизации — IP-веса по активности: вероятность вступить на неделе w
#   оцениваем логистической моделью по активности и номеру недели.
#
# Один пользователь может попасть в несколько испытаний как контрольный и в одно — как
# вступивший. Это нормально: интервалы строим бутстрапом **по пользователям**.

# %%
def prepare(join_w, churn_w):
    """Всё, что не зависит от весов: строки «пользователь × неделя» и состав испытаний.

    Испытания складываем друг под другом: строка — «пользователь × испытание»."""
    pw_i, pw_t = [], []
    for t in range(T):
        at = np.where((churn_w >= t) & (join_w >= t))[0]   # активен в начале недели, ещё не вступил
        pw_i.append(at)
        pw_t.append(np.full(len(at), t))
    i, t = np.concatenate(pw_i), np.concatenate(pw_t)
    X = np.column_stack([np.ones(len(i)), ACT[i], t / 10])
    y = (join_w[i] == t).astype(float)
    # Испытание w: включаем тех, кто активен в начале недели w и ещё не вступил (это те же строки)
    keep = t <= TRIALS.max()
    el, w = i[keep], t[keep]
    a = join_w[el] == w                                       # «назначение»: вступил на неделе w
    weeks = w[:, None] + np.arange(FOLLOW)[None, :]           # недели наблюдения w, …, w + 11
    alive = churn_w[el][:, None] > weeks                      # активен к концу недели
    # Контрольные: под наблюдением, пока активны и не вступили; событие — уход до вступления
    wc_, jc, cc = w[~a], join_w[el][~a], churn_w[el][~a]
    kmax = np.minimum(np.minimum(cc, jc - 1) - wc_, FOLLOW - 1)   # последняя неделя под наблюдением
    has_ev = (cc - wc_ <= FOLLOW - 1) & (jc > cc)
    return {
        "pw_i": i, "pw_X": X, "pw_y": y, "b": fit_logit(X, y),
        "el": el, "w": w, "a": a, "x": ACT[el], "xc": ACT[el][~a],
        "w0c": wc_,
        "alive1": alive[a].astype(float), "alive0": alive[~a].astype(float),
        "risk": (np.arange(FOLLOW)[None, :] <= kmax[:, None]).astype(float),
        "cell_risk": wc_ * FOLLOW + kmax, "ev_rows": np.where(has_ev)[0],
        "ev_k": (cc - wc_)[has_ev], "cell_ev": (wc_ * FOLLOW + cc - wc_)[has_ev],
        "off1": np.searchsorted(w[a], TRIALS), "off0": np.searchsorted(w[~a], TRIALS),
    }


def trials(prep, wu=None, curves=False):
    """Последовательные испытания: ITT, per-protocol без и с весами за цензурирование."""
    if wu is None:
        b, wu = prep["b"], np.ones(N)
    else:   # модель вступления заново на бутстрап-выборке
        b = fit_logit(prep["pw_X"], prep["pw_y"], wu[prep["pw_i"]], b0=prep["b"], tol=1e-6)
    a, K, nT = prep["a"], FOLLOW, len(TRIALS)
    e = logistic(b[0] + b[1] * prep["x"] + b[2] * prep["w"] / 10)
    base = wu[prep["el"]] * np.where(a, 1 / e, 1 / (1 - e))  # IP-веса за «назначение»
    b1, b0_ = base[a], base[~a]
    by1 = lambda v: np.add.reduceat(v, prep["off1"])
    by0 = lambda v: np.add.reduceat(v, prep["off0"])
    if curves:
        S1 = by1(b1[:, None] * prep["alive1"]) / by1(b1)[:, None]
        S0 = by0(b0_[:, None] * prep["alive0"]) / by0(b0_)[:, None]
    else:   # для бутстрапа хватает последней недели
        S1 = (by1(b1 * prep["alive1"][:, -1]) / by1(b1))[:, None]
        S0 = (by0(b0_ * prep["alive0"][:, -1]) / by0(b0_))[:, None]
    # Per-protocol: контрольных цензурируем, когда они вступают; IPCW = 1 / P(ещё не вступил).
    # 1 / (1 − P(вступит на неделе s)) = 1 + exp(η_s), накапливаем по неделям после времени ноль
    # exp(η) для недели w + k раскладывается в произведение «строка × столбец» — так быстрее
    row = np.exp(b[0] + b[1] * prep["xc"] + b[2] * prep["w0c"] / 10)
    col = np.exp(b[2] * np.arange(1, K) / 10)
    wc = np.empty((len(b0_), K))
    wc[:, 0] = 1
    np.multiply.outer(row, col, out=wc[:, 1:])
    wc[:, 1:] += 1
    np.cumprod(wc[:, 1:], axis=1, out=wc[:, 1:])
    wc *= b0_[:, None]
    r, k = prep["ev_rows"], prep["ev_k"]
    ev_n = np.bincount(prep["cell_ev"], b0_[r], nT * K).reshape(nT, K)
    ev_w = np.bincount(prep["cell_ev"], wc[r, k], nT * K).reshape(nT, K)
    risk_n = np.bincount(prep["cell_risk"], b0_, nT * K).reshape(nT, K)[:, ::-1].cumsum(1)[:, ::-1]
    wc *= prep["risk"]
    risk_w = by0(wc)
    S0n, S0pp = np.cumprod(1 - ev_n / risk_n, axis=1), np.cumprod(1 - ev_w / risk_w, axis=1)
    n = np.add.reduceat(wu[prep["el"]], np.searchsorted(prep["w"], TRIALS))   # размер испытания
    pool = lambda v: n @ v / n.sum()
    return {
        "itt": pool(S1[:, -1] - S0[:, -1]), "pp_naive": pool(S1[:, -1] - S0n[:, -1]),
        "pp_ipcw": pool(S1[:, -1] - S0pp[:, -1]),
        "S1": pool(S1), "S0": pool(S0), "S0pp": pool(S0pp), "n": n,
    }


def truth(join_w, churn_w, beta):
    """Истинные эффекты для тех же испытаний: считаем по механизму данных, без случайности."""
    itt, ppt, n = [], [], []
    for w in TRIALS:
        el = np.where((churn_w >= w) & (join_w >= w))[0]
        x = ACT[el]
        h0, h1, pj = p_churn(x, 0, beta), p_churn(x, 1, beta), p_join(x)
        S1 = (1 - h1) ** FOLLOW                      # вступил сейчас
        S_never = (1 - h0) ** FOLLOW                 # не вступает все 12 недель
        # «Не вступил сейчас», дальше как обычно: состояния «не вступил» и «вступил»
        not_j, j = 1 - h0, np.zeros_like(x)          # неделя 0: не вступил, пережил неделю
        for _ in range(1, FOLLOW):
            new_j = not_j * pj
            not_j, j = (not_j - new_j) * (1 - h0), (j + new_j) * (1 - h1)
        itt.append(np.mean(S1 - (not_j + j)))
        ppt.append(np.mean(S1 - S_never))
        n.append(len(el))
    n = np.array(n, float)
    return np.sum(n * itt) / n.sum(), np.sum(n * ppt) / n.sum()


prep0 = prepare(join0, churn0)
tr0 = trials(prep0, curves=True)
t0_itt, t0_pp = truth(join0, churn0, 0.0)
print(f"Испытаний: {len(TRIALS)}; включений (пользователь × испытание): {style.fmt(tr0['n'].sum(), 0)}")
print(f"Нулевой мир. Последовательные испытания, ITT: {pp(tr0['itt'])} п.п. (истина {pp(t0_itt)})")
print(f"Нулевой мир. Per-protocol с весами за цензурирование: {pp(tr0['pp_ipcw'])} п.п. (истина {pp(t0_pp)})")

# %% [markdown]
# ### Рисунок: одни логи, два выбора времени ноль

# %%
wk = np.arange(T + 1)
S_ever = np.array([1.0] + [np.mean(churn0[ever0] > t) for t in range(T)])
S_never = np.array([1.0] + [np.mean(churn0[~ever0] > t) for t in range(T)])
fig, axes = style.figure(1, 2, size=(10, 4.4), sharey=True)
ax = axes[0]
ax.plot(wk, S_ever, color=style.C1)
ax.plot(wk, S_never, color=style.GREY)
style.label(ax, 9, S_ever[9] + 0.07, f"вступили когда-либо: к 26-й неделе {style.pct(S_ever[-1])}")
style.label(ax, 0.5, 0.08, f"не вступили: к 26-й неделе {style.pct(S_never[-1])}")
ax.set_xlabel("неделя от начала наблюдения")
ax.set_ylabel("доля ещё активных")
ax.set_ylim(0, 1.02)
ax.set_title("Наивно: время ноль — начало логов", fontsize=11)
ax = axes[1]
k = np.arange(FOLLOW + 1)
S1c = np.concatenate([[1], tr0["S1"]])
S0c = np.concatenate([[1], tr0["S0"]])
ax.plot(k, S1c, color=style.C1, label=f"вступили в неделю ноль: к 12-й неделе {style.pct(S1c[-1])}")
ax.plot(k, S0c, color=style.GREY, ls="--", label=f"не вступили в неделю ноль: {style.pct(S0c[-1])}")
ax.legend(loc="lower left")
ax.set_xlabel("неделя от времени ноль испытания")
ax.set_title("Эмуляция: время ноль — момент выбора", fontsize=11)
fig.suptitle("Удержание при программе без эффекта: два способа выбрать время ноль",
             x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Справа — 13 последовательных испытаний (недели 0–12) с IP-весами по активности, кривые усреднены. "
                "Синтетические данные: n = 40 000, seed 8 и 81.")
style.save(fig, IMG / "c8_zero.png")

# %% [markdown]
# ## 4. Чем шире окно «вступил», тем больше ложный эффект
#
# Наивный анализ часто выглядит так: «вступил в первые K недель» против «не вступил за K
# недель», исход — активен ли на 26-й неделе, отсчёт — от начала логов. При K = 1 время ноль
# совпадает с моментом выбора. Чем больше K, тем больше бессмертного времени у вступивших.
#
# **Лэндмарк**: берём только тех, кто активен в начале недели K, и сравниваем «вступил до K»
# против «не вступил до K» — время ноль сдвинуто к концу окна, бессмертного времени нет.

# %%
Ks = np.arange(1, 21)
bias_raw, bias_adj, land = [], [], []
for K in Ks:
    a = join0 < K
    bias_raw.append(alive26[a].mean() - alive26[~a].mean())
    bias_adj.append(ipw_diff(a, alive26, ACT))
    at = churn0 >= K
    land.append(ipw_diff(a[at], alive26[at], ACT[at]))
for K in [1, 4, 13]:
    i = K - 1
    print(f"Окно K = {K:2d}: наивно {pp(bias_raw[i], 1)} п.п., с поправкой на активность {pp(bias_adj[i], 1)}, "
          f"лэндмарк {pp(land[i], 1)} (истина 0)")

fig, ax = style.figure(size=(9, 4.6))
ax.plot(Ks, 100 * np.array(bias_raw), color=style.GREY, marker="o", ms=4)
ax.plot(Ks, 100 * np.array(bias_adj), color=style.C2, marker="o", ms=4)
ax.plot(Ks, 100 * np.array(land), color=style.C1, marker="o", ms=4)
ax.axhline(0, color=style.TRUTH, ls="--", lw=1.5)
style.label(ax, Ks[-1] + 0.4, 100 * bias_raw[-1], "наивно", fontsize=9.5)
style.label(ax, Ks[-1] + 0.4, 100 * bias_adj[-1], "наивно +\nпоправка на\nактивность", fontsize=9.5)
style.label(ax, Ks[-1] + 0.4, 100 * land[-1] + 1.5, "лэндмарк", fontsize=9.5)
style.label(ax, 11, -3.4, "истина: эффекта нет", fontsize=9.5, color=style.INK2)
ax.set_ylim(-5, None)
ax.set_xlim(0, 24.5)
ax.set_xlabel("окно K: «вступил в первые K недель»")
ax.set_ylabel("оценка эффекта на удержание, п.п.")
style.title(ax, "Оценка эффекта программы в зависимости от окна классификации",
            "программа на отток не влияет; исход — активен на 26-й неделе")
style.note(fig, "Синтетические данные: n = 40 000, seed 8 и 81. Поправка — IP-веса по активности.")
style.save(fig, IMG / "c8_window.png")

# %% [markdown]
# ## 5. Мир, где программа работает: ITT и per-protocol
#
# Теперь β = −0,5: вступление снижает шансы уйти. В последовательных испытаниях есть два
# эффекта:
#
# - **ITT** (эффект намерения) — «вступить сейчас» против «не вступать сейчас», а дальше как
#   пойдёт: часть контрольных вступит позже, и эффект разбавится;
# - **per-protocol** — «вступить сейчас» против «не вступать все 12 недель». Контрольных, кто
#   вступил позже, **цензурируем** в момент вступления. Но вступают активные, а они реже уходят:
#   цензурирование информативно, и его надо компенсировать весами 1 / P(ещё не вступил).

# %%
join1, churn1 = simulate(-0.5, seed=86)
ever1 = join1 < NEVER
alive1 = churn1 == NEVER
naive1 = alive1[ever1].mean() - alive1[~ever1].mean()
prep1 = prepare(join1, churn1)
tr1 = trials(prep1, curves=True)
t1_itt, t1_pp = truth(join1, churn1, -0.5)
print(f"Мир с эффектом: вступили {style.pct(ever1.mean(), 1)}, активны через 26 недель {style.pct(alive1.mean(), 1)}")
print(f"Истина: ITT {pp(t1_itt)} п.п., per-protocol {pp(t1_pp)} п.п.")
print(f"Наивно (когда-либо против никогда): {pp(naive1, 1)} п.п.")
print(f"ITT: {pp(tr1['itt'])}; per-protocol без весов: {pp(tr1['pp_naive'])}; с весами: {pp(tr1['pp_ipcw'])} п.п.")

# %% [markdown]
# ### Бутстрап по пользователям
#
# Один пользователь входит в несколько испытаний, поэтому перевыбираем **пользователей**, а не
# строки. Удобный приём — пуассоновский бутстрап: каждому пользователю вес ~ Poisson(1), и вся
# процедура (модель вступления, веса, испытания) повторяется с этими весами.

# %%
rb = np.random.default_rng(84)
boot = {"null_itt": [], "null_pp": [], "naive": [], "itt": [], "pp_naive": [], "pp_ipcw": []}
for _ in range(B):
    wu = rb.poisson(1.0, N).astype(float)
    r0 = trials(prep0, wu)
    r1 = trials(prep1, wu)
    boot["null_itt"].append(r0["itt"])
    boot["null_pp"].append(r0["pp_ipcw"])
    boot["naive"].append(np.sum(wu * ever1 * alive1) / np.sum(wu * ever1) - np.sum(wu * ~ever1 * alive1) / np.sum(wu * ~ever1))
    for k in ["itt", "pp_naive", "pp_ipcw"]:
        boot[k].append(r1[k])
ci = {k: np.percentile(v, [2.5, 97.5]) for k, v in boot.items()}


def show(name, est, key, true):
    lo, hi = ci[key]
    print(f"{name:<44}{pp(est):>8}   [{pp(lo)}; {pp(hi)}]   истина {pp(true)}")


print(f"{'':<44}{'п.п.':>8}   95%-й бутстрап-интервал ({B} повторов)")
show("нулевой мир: ITT", tr0["itt"], "null_itt", t0_itt)
show("нулевой мир: per-protocol с весами", tr0["pp_ipcw"], "null_pp", t0_pp)
show("мир с эффектом: наивно", naive1, "naive", t1_pp)
show("мир с эффектом: ITT", tr1["itt"], "itt", t1_itt)
show("мир с эффектом: per-protocol без весов", tr1["pp_naive"], "pp_naive", t1_pp)
show("мир с эффектом: per-protocol с весами", tr1["pp_ipcw"], "pp_ipcw", t1_pp)
print(f"Смещение per-protocol без весов: {pp(tr1['pp_naive'] - t1_pp)} п.п.; с весами: {pp(tr1['pp_ipcw'] - t1_pp)} п.п.")

# %%
rows = [
    ("нулевой мир: ITT", tr0["itt"], "null_itt", t0_itt, style.C1),
    ("нулевой мир: per-protocol", tr0["pp_ipcw"], "null_pp", t0_pp, style.C1),
    ("наивно: когда-либо против никогда", naive1, "naive", None, style.GREY),
    ("ITT", tr1["itt"], "itt", t1_itt, style.C1),
    ("per-protocol без весов", tr1["pp_naive"], "pp_naive", t1_pp, style.C2),
    ("per-protocol с весами", tr1["pp_ipcw"], "pp_ipcw", t1_pp, style.C1),
]
fig, ax = style.figure(size=(10, 4.6))
for j, (name, est, key, true, col) in enumerate(rows):
    y = len(rows) - j
    lo, hi = ci[key]
    ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=3, solid_capstyle="round")
    ax.plot(100 * est, y, "o", color=col, ms=8)
    if true is not None:
        ax.plot(100 * true, y, marker="|", color=style.TRUTH, ms=16, mew=2)
    style.label(ax, 100 * max(hi, est) + 0.6, y, pp(est, 1))
ax.axhline(4.5, color=style.GREY, lw=0.8)
ax.axvline(0, color=style.INK2, lw=0.8)
ax.set_yticks(range(len(rows), 0, -1))
ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("эффект на удержание через 12 недель, п.п. (наивно — через 26 недель)")
style.title(ax, "Оценки эффекта программы лояльности: нулевой мир и мир с эффектом",
            f"точка — оценка, линия — 95%-й бутстрап-интервал по пользователям ({B} повторов), | — истина")
style.note(fig, "Синтетические данные: n = 40 000, seed 8, 81 и 86; бутстрап seed 84.")
style.save(fig, IMG / "c8_itt_pp.png")

# %% [markdown]
# ### Что вышло
#
# - В нулевом мире наивное сравнение рисует большой эффект, а поправка на активность его не
#   убирает: проблема не в конфаундере, а во времени ноль.
# - Последовательные испытания с правильным временем ноль дают оценку около нуля.
# - В мире с эффектом ITT меньше per-protocol: часть контрольных вступает позже.
# - Per-protocol без весов смещён: цензурируем тех, кто вступает, а вступают активные.
#   Веса за цензурирование возвращают оценку к истине.
#
# Альтернатива последовательным испытаниям — **клонирование с цензурированием**: каждого
# пользователя «клонируют» в обе стратегии («вступить в течение льготного периода» и «не
# вступать»), клона цензурируют, когда поведение перестаёт соответствовать стратегии,
# и компенсируют цензурирование весами. Так время ноль одно для всех, а стратегия может
# допускать льготный период.
#
# ## Задания
#
# 1. Сделайте вступление независимым от активности (`J1 = 0`). Что стало с наивным «эффектом»
#    и с оценкой per-protocol без весов? Почему одно смещение осталось, а другое ушло?
# 2. Увеличьте `FOLLOW` до 20 недель. Как изменились ITT и per-protocol в мире с эффектом и
#    разница между ними?
# 3. Посчитайте наивное сравнение «когда-либо против никогда» с исходом через 12 недель от
#    начала логов. Смещение больше или меньше, чем через 26 недель?
# 4. Оставьте только испытание с w = 0. Как изменилась ширина интервала ITT по сравнению
#    с 13 испытаниями?
