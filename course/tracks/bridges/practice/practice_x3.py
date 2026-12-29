"""Практика Х3. От бандита к политике: цепочка решений вместо одного касания.

Запуск из корня репозитория: python course/tracks/bridges/practice/practice_x3.py
Рисунки сохраняются в course/tracks/bridges/images/.
"""

# %% [markdown]
# # Х3. От бандита к политике
#
# CRM «Чемодана» каждую неделю решает про каждого клиента: промолчать, послать пуш или послать
# промокод. Бандит выбирает то, что выгоднее **сегодня**. Но сообщение меняет самого клиента:
# он устаёт, отписывается, привыкает ждать скидку. Значит, сегодняшнее решение стоит оценивать
# вместе с тем, что оно оставит на завтра.
#
# В этой практике мы:
# 1. опишем клиента состояниями, а CRM — действиями;
# 2. посмотрим, что выбирает жадное правило и чем это кончается через полгода;
# 3. найдём лучшую политику итерацией по ценности — десять строк кода;
# 4. посчитаем, когда разницу увидит эксперимент и сколько клиентов в нём нужно;
# 5. найдём политику по логам, не зная устройства мира: через модель и Q-обучением;
# 6. увидим, что найденная политика обещает больше, чем даёт, и что бывает, если забыть
#    важную часть состояния.
#
# Мир синтетический: все вероятности заданы ниже, поэтому каждую политику можно оценить точно.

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
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import ListedColormap

from lib import style

style.setup()
JOBS = 4                                             # сколько ядер занимать

# %% [markdown]
# ## 1. Мир: состояния, действия, переходы
#
# **Состояние** клиента — три вещи: активность (активен, остывает, спит), усталость от
# сообщений (0, 1, 2) и привычка ждать скидку (нет, есть). Всего 3 · 3 · 2 = 18 состояний и
# девятнадцатое — «отписался», из него не возвращаются.
#
# **Действия** — молчать, пуш, промокод на 600 ₽. **Награда** — прибыль за неделю: покупка
# приносит 3 000 ₽, с промокодом 2 400 ₽, сообщение стоит 3 ₽.

# %%
ACTIVITY = ["активен", "остывает", "спит"]
ACTIONS = ["молчать", "пуш", "промокод"]
MARGIN, PROMO, COST = 3000, 600, 3
WAIT, PUSH, DEAL = 0, 1, 2

STATES = [(a, f, h) for a in range(3) for f in range(3) for h in range(2)]     # активность, усталость, привычка
INDEX = {s: i for i, s in enumerate(STATES)}
N_S, OUT = len(STATES) + 1, len(STATES)

BASE = [0.10, 0.04, 0.01]                            # покупка за неделю без сообщений
LIFT = {PUSH: [0.02, 0.02, 0.012], DEAL: [0.055, 0.05, 0.03]}  # прибавка от сообщения, если клиент не устал
FRESH = [1.0, 0.7, 0.4]                              # усталость ослабляет любое сообщение
UNSUB = [0.002, 0.010, 0.030]                        # отписка в ответ на сообщение
WAKE = {PUSH: 0.15, DEAL: 0.20}                      # сообщение поднимает активность на ступень
UP, DOWN = [0.0, 0.12, 0.04], [0.35, 0.35, 0.0]      # как активность меняется сама
HABIT = 0.5                                          # кто привык к скидке, без неё покупает вдвое реже
HABIT_ON, HABIT_OFF = 0.5, 0.1                       # промокод создаёт привычку, без него она выветривается
OUT_BUY = 0.02                                       # отписавшийся изредка покупает сам


def build_world():
    """P[u, s, s'] — вероятность перехода, R[u, s] — средняя прибыль недели, B[u, s] — вероятность покупки."""
    P, R, B = np.zeros((3, N_S, N_S)), np.zeros((3, N_S)), np.zeros((3, N_S))
    for (a, f, h), i in INDEX.items():
        for u in (WAIT, PUSH, DEAL):
            power = 0 if u == WAIT else FRESH[f]
            B[u, i] = BASE[a] * (HABIT if h and u != DEAL else 1) + (LIFT[u][a] * power if u else 0)
            R[u, i] = B[u, i] * (MARGIN - (PROMO if u == DEAL else 0)) - (COST if u else 0)
            leave = UNSUB[f] if u else 0
            wake = WAKE[u] * power if u else 0
            up = UP[a] + wake if a > 0 else 0
            down = DOWN[a] * (1 - wake) * (1 - up)
            habit = (HABIT_ON if not h else 1) if u == DEAL else (1 - HABIT_OFF if h else 0)
            tired = min(2, f + 1) if u else max(0, f - 1)
            for a2, pa in ((a - 1, up), (a + 1, down), (a, 1 - up - down)):
                for h2, ph in ((1, habit), (0, 1 - habit)):
                    if pa * ph > 0:
                        P[u, i, INDEX[(a2, tired, h2)]] += (1 - leave) * pa * ph
            P[u, i, OUT] = leave
    P[:, OUT, OUT], B[:, OUT], R[:, OUT] = 1, OUT_BUY, OUT_BUY * MARGIN
    return P, R, B


P, R, B = build_world()
assert np.allclose(P.sum(axis=2), 1)
START = np.zeros(N_S)                                # с кем CRM начинает: никто не устал и не привык к скидкам
for a, share in enumerate([0.3, 0.3, 0.4]):
    START[INDEX[(a, 0, 0)]] = share
print(f"состояний {N_S}, действий {len(ACTIONS)}, вероятностей перехода больше нуля: {(P > 0).sum()}")
show = [(0, 0, 0), (0, 2, 0), (2, 0, 0), (2, 0, 1)]
print("прибыль недели, ₽ (активность, усталость, привычка):")
for s in show:
    print(f"  {ACTIVITY[s[0]]:9s} усталость {s[1]}, привычка {s[2]}: " +
          ", ".join(f"{ACTIONS[u]} {R[u, INDEX[s]]:.0f}" for u in range(3)))

# %% [markdown]
# ## 2. Жадное правило: лучшее действие этой недели
#
# Так думает бандит, даже если он видит состояние клиента: в каждом состоянии взять действие с
# самой большой прибылью недели. Проиграем полгода и сравним с простыми правилами. Раз мир
# известен, симуляция не нужна: умножаем распределение клиентов на матрицу переходов.

# %%
WEEKS = 26
S_ALL = np.arange(N_S)


def play(pi, weeks=WEEKS, P=P, R=R):
    """Прибыль на клиента по неделям, доля отписавшихся по неделям."""
    d, profit, gone = START.copy(), [], []
    for _ in range(weeks):
        profit.append(d @ R[pi, S_ALL])
        d = d @ P[pi, S_ALL]
        gone.append(d[OUT])
    return np.array(profit), np.array(gone)


def rule(f):
    return np.array([f(*s) for s in STATES] + [WAIT])


greedy = R.argmax(axis=0)
policies = {
    "всегда молчать": rule(lambda a, f, h: WAIT),
    "пуш спящим каждую неделю": rule(lambda a, f, h: PUSH if a == 2 else WAIT),
    "пуш всем каждую неделю": rule(lambda a, f, h: PUSH),
    "жадное: лучшее действие недели": greedy,
    "пуш всем через неделю": rule(lambda a, f, h: PUSH if f == 0 else WAIT),
}

# %% [markdown]
# ## 3. Лучшая политика: итерация по ценности
#
# **Ценность состояния** V(s) — сколько прибыли клиент принесёт, начиная с этого состояния, если
# дальше действовать наилучшим образом. Прибыль следующей недели берём с весом γ = 0,96: это
# примерно 1 / (1 − γ) = 25 недель вперёд.
#
# Уравнение Беллмана: ценность = лучшее из «прибыль недели + γ · средняя ценность того
# состояния, куда попадём». Подставляем справа старое V, получаем новое — и так, пока не
# перестанет меняться.

# %%
GAMMA = 0.96


def value_iteration(P, R, gamma=GAMMA, tol=0.01, steps=5000):
    V, trace = np.zeros(P.shape[1]), []
    for _ in range(steps):
        Q = R + gamma * P @ V                        # Q[u, s] — прибыль недели и всё, что будет потом
        new = Q.max(axis=0)
        trace.append(np.abs(new - V).max())
        V = new
        if trace[-1] < tol:
            break
    return Q.argmax(axis=0), V, Q, trace


best, V, Q, trace = value_iteration(P, R)
policies["лучшая политика"] = best
print(f"итераций {len(trace)}, изменение за шаг: первый {trace[0]:.0f} ₽, 50-й {trace[49]:.0f} ₽, 100-й {trace[99]:.1f} ₽; "
      f"отношение соседних {trace[99] / trace[98]:.3f}")
s0 = INDEX[(0, 0, 0)]
print("активный, не устал, без привычки: прибыль недели " + ", ".join(f"{ACTIONS[u]} {R[u, s0]:.0f}" for u in range(3)) +
      "; вместе с будущим " + ", ".join(f"{ACTIONS[u]} {Q[u, s0]:.0f}" for u in range(3)))
print(f"ценность: активный {V[s0]:.0f}, спящий {V[INDEX[(2, 0, 0)]]:.0f}, активный уставший с привычкой {V[INDEX[(0, 2, 1)]]:.0f}, отписавшийся {V[OUT]:.0f}")

rows = []
for name, pi in policies.items():
    profit, gone = play(pi)
    rows.append([name, *profit.cumsum()[[1, 3, 12, 25]], gone[-1]])
table = pd.DataFrame(rows, columns=["политика", "2 недели", "4", "13", "26", "отписались"]).set_index("политика")
print(table.round({"2 недели": 0, "4": 0, "13": 0, "26": 0, "отписались": 3}).to_string())
cg, cb = play(greedy)[0].cumsum(), play(best)[0].cumsum()
d = START.copy()
for _ in range(WEEKS):
    d = d @ P[greedy, S_ALL]
waiting = sum(d[i] for (a, f, h), i in INDEX.items() if h) / (1 - d[OUT])
print(f"жадное правило, 26-я неделя: среди неотписавшихся ждут скидку {waiting:.3f}")
print(f"накопленная прибыль лучшей политики впервые выше жадной на неделе {int(np.argmax(cb > cg)) + 1}, "
      f"насовсем — с недели {int(np.flatnonzero(cb <= cg)[-1]) + 2}; к 26-й: {cb[-1] / cg[-1] - 1:+.3f}; "
      f"доля выигрыша у «пуша через неделю»: {(table.loc['пуш всем через неделю', '26'] - cg[-1]) / (cb[-1] - cg[-1]):.2f}")
for g in (0.0, 0.5, 0.8, 0.9, 0.96, 0.99):
    pi = value_iteration(P, R, g)[0]
    print(f"γ = {g:.2f} (~{1 / (1 - g):.0f} нед.): прибыль за 26 недель {play(pi)[0].sum():.0f} ₽, сообщений в 18 состояниях {(pi[:-1] > 0).sum()}")

CMAP = ListedColormap([style.GRID, style.C1, style.C2])
fig, axes = style.figure(2, 2, size=(9.6, 6.6), sharex=True, sharey=True)
for col, (name, pi) in enumerate([("Жадное правило", greedy), ("Лучшая политика", best)]):
    for row, h in enumerate((0, 1)):
        ax = axes[row, col]
        grid = np.array([[pi[INDEX[(a, f, h)]] for f in range(3)] for a in range(3)])
        ax.imshow(grid, cmap=CMAP, vmin=0, vmax=2, aspect="auto")
        for a in range(3):
            for f in range(3):
                ax.text(f, a, ACTIONS[grid[a, f]], ha="center", va="center", fontsize=10.5,
                        color=style.INK if grid[a, f] == WAIT else "white", fontweight="bold")
        ax.set_xticks(range(3), ["не устал", "немного", "устал"]), ax.set_yticks(range(3), ACTIVITY)
        ax.set_xticks(np.arange(-0.5, 3), minor=True), ax.set_yticks(np.arange(-0.5, 3), minor=True)
        ax.grid(False), ax.grid(which="minor", color="white", lw=3)
        ax.tick_params(length=0, which="both")
        for sp in ax.spines.values():
            sp.set_visible(False)
        style.title(ax, name if row == 0 else "", "без привычки к скидке" if h == 0 else "ждёт скидку")
for ax in axes[1]:
    ax.set_xlabel("усталость от сообщений")
style.note(fig, "Мир синтетический, вероятности заданы в практике. Горизонт лучшей политики — около 25 недель (γ = 0,96).")
style.save(fig, IMG / "x3_policy.png")

# %% [markdown]
# ## 4. Когда это увидит эксперимент
#
# Политики сравнивают экспериментом, где случайно назначают **клиента на политику**, а не
# сообщение на клиента. Разыграем 60 000 клиентов на каждую и посмотрим на разницу по неделям.


# %%
def simulate(pi, n, weeks, seed, P=P, B=B):
    """Клиенты живут по политике pi: прибыль каждого по неделям."""
    r = np.random.default_rng(seed)
    cum = P.cumsum(axis=2)
    s = r.choice(N_S, size=n, p=START)
    out = np.zeros((weeks, n))
    for t in range(weeks):
        u = pi[s]
        buy = r.random(n) < B[u, s]
        out[t] = buy * (MARGIN - PROMO * (u == DEAL)) - COST * ((u > 0) & (s != OUT))
        s = np.minimum((r.random(n)[:, None] > cum[u, s]).sum(axis=1), N_S - 1)
    return out


sim_g, sim_b = simulate(greedy, 60_000, WEEKS, 1), simulate(best, 60_000, WEEKS, 2)
tot_g, tot_b = sim_g.cumsum(axis=0), sim_b.cumsum(axis=0)
print(f"симуляция против точного счёта, 26 недель: жадное {tot_g[-1].mean():.0f} и {cg[-1]:.0f}, лучшая {tot_b[-1].mean():.0f} и {cb[-1]:.0f}")
for w in (2, 4, 13, 26):
    diff = cb[w - 1] - cg[w - 1]
    sd = np.sqrt((tot_g[w - 1].var() + tot_b[w - 1].var()) / 2)
    n = 2 * (1.96 + 0.84) ** 2 * sd ** 2 / diff ** 2
    print(f"{w:2d} нед.: разница {diff:+7.0f} ₽ на клиента, разброс {sd:.0f} ₽, для мощности 80% нужно {style.fmt(n, 0)} клиентов в группе")

fig, axes = style.figure(1, 2, size=(11.5, 4.5))
wk = np.arange(1, WEEKS + 1)
lines = [("лучшая политика", best, style.C1), ("жадное правило", greedy, style.C2), ("всегда молчать", policies["всегда молчать"], style.GREY)]
for name, pi, color in lines:
    profit, gone = play(pi)
    axes[0].plot(wk, profit.cumsum(), color=color)
    axes[1].plot(wk, gone, color=color)
    style.label(axes[0], WEEKS + 0.5, profit.sum(), name, va="center")
axes[0].set_xlim(0, WEEKS + 9), axes[0].set_ylim(0)
axes[0].set_xticks([1, 5, 10, 15, 20, 26])
axes[0].yaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
axes[0].set_xlabel("неделя"), axes[0].set_ylabel("прибыль на клиента, ₽, накопленная")
axes[1].set_ylim(0, 0.6), axes[1].set_xticks([1, 5, 10, 15, 20, 26])
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[1].set_xlabel("неделя"), axes[1].set_ylabel("доля отписавшихся")
style.title(axes[0], "Накопленная прибыль на клиента", "все клиенты начинают неуставшими")
style.title(axes[1], "Отписавшиеся", "те же три политики")
style.note(fig, "Точный расчёт по вероятностям мира, без симуляции. Данные синтетические.")
style.save(fig, IMG / "x3_weeks.png")

# %% [markdown]
# ## 5. Политика по логам
#
# В жизни вероятностей никто не выдаёт. Зато есть логи, где действия выбирались **случайно**:
# половина недель — молчание, четверть — пуш, четверть — промокод. Из одних и тех же логов
# политику ищем двумя способами.
#
# - **Через модель:** посчитать доли переходов и среднюю прибыль в каждой ячейке «состояние ×
#   действие», а потом та же итерация по ценности.
# - **Q-обучение:** модели нет, есть таблица Q. На каждой строке лога сдвигаем Q(s, u) к
#   «прибыль + γ · лучшая Q следующего состояния».


# %%
def make_logs(n_clients, seed, weeks=WEEKS):
    """Строки лога: состояние, действие, прибыль, следующее состояние. Действия случайные."""
    r = np.random.default_rng(seed)
    cum = P.cumsum(axis=2)
    s = r.choice(N_S, size=n_clients, p=START)
    rows = []
    for _ in range(weeks):
        u = r.choice(3, size=n_clients, p=[0.5, 0.25, 0.25])
        buy = r.random(n_clients) < B[u, s]
        gain = buy * (MARGIN - PROMO * (u == DEAL)) - COST * ((u > 0) & (s != OUT))
        nxt = np.minimum((r.random(n_clients)[:, None] > cum[u, s]).sum(axis=1), N_S - 1)
        rows.append(np.column_stack([s, u, gain, nxt]))
        s = nxt
    return np.concatenate(rows)                      # порядок по неделям сохранён


def fit_model(logs, prior=1.0):
    """Доли переходов и средняя прибыль по ячейкам. Пустая ячейка: остаёмся на месте, прибыль ноль."""
    s, u, gain, nxt = logs[:, 0].astype(int), logs[:, 1].astype(int), logs[:, 2], logs[:, 3].astype(int)
    count, total = np.zeros((3, N_S, N_S)), np.zeros((3, N_S))
    np.add.at(count, (u, s, nxt), 1)
    np.add.at(total, (u, s), gain)
    n = count.sum(axis=2)
    stay = np.eye(N_S)[None] * prior
    return (count + stay) / (n + prior)[:, :, None], total / (n + prior), n


def q_learning(logs, gamma=GAMMA):
    """Один проход по логу; шаг тем меньше, чем чаще ячейка встречалась."""
    q, seen = [[0.0] * 3 for _ in range(N_S)], [[0] * 3 for _ in range(N_S)]
    for s, u, gain, nxt in zip(logs[:, 0].astype(int).tolist(), logs[:, 1].astype(int).tolist(), logs[:, 2].tolist(), logs[:, 3].astype(int).tolist()):
        seen[s][u] += 1
        q[s][u] += (gain + gamma * max(q[nxt]) - q[s][u]) / seen[s][u] ** 0.6
    return np.array(q).argmax(axis=1)


def learn(n_clients, seed):
    logs = make_logs(n_clients, seed)
    P_hat, R_hat, n = fit_model(logs)
    pi = value_iteration(P_hat, R_hat, tol=0.5)[0]
    return [play(pi)[0].sum(), play(pi, P=P_hat, R=R_hat)[0].sum(), play(q_learning(logs))[0].sum(), play(R_hat.argmax(axis=0))[0].sum()]


SIZES = [40, 100, 300, 1000, 3000, 10_000]
REPS = [40, 40, 40, 40, 20, 8]
par = Parallel(n_jobs=JOBS)
res = par(delayed(learn)(n, 1000 * i + s) for i, n in enumerate(SIZES) for s in range(REPS[i]))
res = np.split(np.array(res), np.cumsum(REPS)[:-1])
learned = pd.DataFrame([x.mean(axis=0) for x in res], columns=["через модель", "обещано моделью", "Q-обучение", "жадное по логам"], index=SIZES)
low = pd.DataFrame([np.quantile(x, 0.1, axis=0) for x in res], columns=learned.columns, index=SIZES)
print("прибыль за 26 недель, среднее по повторам; строки — клиентов в логе:")
print(learned.round(0).to_string())
print("нижние 10% повторов:")
print(low.round(0).to_string())

fig, axes = style.figure(1, 2, size=(11.5, 4.5))
ax = axes[0]
ax.plot(SIZES, learned["через модель"], "o-", color=style.C1, label="через модель")
ax.plot(SIZES, learned["Q-обучение"], "o-", color=style.C2, label="Q-обучение, один проход")
ax = axes[1]
ax.plot(SIZES, learned["обещано моделью"], "o-", color=style.C3, label="обещала модель")
ax.plot(SIZES, learned["через модель"], "o-", color=style.C1, label="дала на деле")
for ax in axes:
    ax.axhline(cb[-1], color=style.TRUTH, ls="--", lw=1.3)
    ax.axhline(cg[-1], color=style.GREY, ls="--", lw=1.3)
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [style.fmt(v, 0) for v in SIZES]), ax.minorticks_off()
    ax.set_xlabel("клиентов в логе, по 26 недель")
    ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 0))
axes[0].set_ylim(2500, 3600), axes[1].set_ylim(2000, 9000)
axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.72)), axes[1].legend(loc="upper right")
style.label(axes[0], SIZES[0], cb[-1] + 15, "лучшая политика", va="bottom")
style.label(axes[0], SIZES[-1], cg[-1] - 15, "жадное правило", va="top", ha="right")
axes[0].set_ylabel("прибыль на клиента за 26 недель, ₽")
style.title(axes[0], "Два способа учиться на одних логах", "средняя прибыль найденной политики")
style.title(axes[1], "Обещание и результат", "политика через модель, шкала другая")
style.note(fig, "Среднее по 8–40 независимым логам. Данные синтетические.")
style.save(fig, IMG / "x3_learning.png")

# %% [markdown]
# ## 6. Забытая часть состояния
#
# Что если CRM не знает об усталости и привычке к скидкам — их просто нет в выгрузке? Склеим
# состояния, которые для CRM выглядят одинаково, и найдём «лучшую» политику для такого взгляда.
# Чтобы не путать нехватку данных с нехваткой признаков, возьмём лог бесконечного размера:
# частоты в нём известны точно.

# %%
mix, d, visits = np.array([0.5, 0.25, 0.25]), START.copy(), np.zeros(N_S)
for _ in range(WEEKS):                               # где бывают клиенты, пока действия случайные
    visits += d
    d = np.einsum("u,s,usn->n", mix, d, P)


def blind_policy(key):
    """key(a, f, h) → что видит CRM. Политика одна для всех состояний, которые выглядят одинаково."""
    groups = {}
    code = np.array([groups.setdefault(key(*s), len(groups)) for s in STATES] + [len(set(key(*s) for s in STATES))])
    member = np.eye(code.max() + 1)[code]            # строка — состояние, столбец — группа
    size = visits @ member
    P_seen = np.einsum("s,usn,sg,nk->ugk", visits, P, member, member) / size[None, :, None]
    R_seen = np.einsum("s,us,sg->ug", visits, R, member) / size
    return value_iteration(P_seen, R_seen)[0][code]


views = {
    "всё состояние": lambda a, f, h: (a, f, h),
    "без привычки к скидке": lambda a, f, h: (a, f),
    "без усталости": lambda a, f, h: (a, h),
    "только активность": lambda a, f, h: a,
}
for name, key in views.items():
    pi = blind_policy(key)
    print(f"CRM видит: {name:22s}: прибыль {play(pi)[0].sum():.0f} ₽, отписались {play(pi)[1][-1]:.3f}, "
          f"не уставшим: " + ", ".join(f"{ACTIVITY[a]} — {ACTIONS[pi[INDEX[(a, 0, 0)]]]}" for a in range(3)))

# %% [markdown]
# ## Задания
#
# 1. Поставьте отписку в ноль (`UNSUB = [0, 0, 0]`) и пересчитайте мир. Станет ли лучшая политика
#    жадной? Что ещё удерживает её от сообщений каждую неделю?
# 2. Уберите привычку к скидке (`HABIT = 1.0`). Кому теперь лучшая политика шлёт промокод вместо
#    пуша и почему?
# 3. Сообщения в «Чемодане» ограничены: их место в неделе делят несколько команд. Введите «цену
#    места» — вычтите из `R` за каждое сообщение 50, 100, 150, 200 ₽ — и постройте кривую
#    «сообщений на клиента за полгода — прибыль». Кому перестают писать первым и почему?
# 4. Сделайте логи неслучайными: пусть CRM в `make_logs` шлёт пуш только спящим, а промокод —
#    только активным. Что найдёт `fit_model` и чему равна прибыль такой политики? Чего не хватает логам?
