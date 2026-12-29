"""Практика П4. DAG и хорошие и плохие контроли.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c4.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П4. DAG и хорошие и плохие контроли
#
# Руководитель просит «факторный анализ»: насколько подписка «Чемодан Плюс» увеличивает
# траты клиента за полгода? В хранилище десяток признаков, и соблазн — положить в регрессию
# всё. В этой практике мы:
# 1. посмотрим на четыре элементарные структуры DAG — вилку, трубу, коллайдер и потомка;
# 2. напишем проверку путей в DAG (d-разделение и критерий закрытых путей) своими руками;
# 3. создадим мир, где эффект подписки известен, и сравним регрессии с разными контролями;
# 4. увидим, какие контроли убирают смещение, какие создают его, а какие только меняют точность.

# %%
import sys
from itertools import chain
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

from lib import style
from lib.world import logistic

style.setup()

# %% [markdown]
# ## 1. Четыре элементарные структуры
#
# Каждая структура — три переменные. Смотрим на связь двух крайних переменных во всех
# данных и **внутри среза** по средней переменной (это и есть «контроль»).

# %%
r = np.random.default_rng(48)
n = 4_000
panels = []

# Вилка: вовлечённость → открытия пушей, вовлечённость → брони
eng = r.normal(size=n)
pushes = 0.8 * eng + r.normal(scale=0.6, size=n)
books = 0.8 * eng + r.normal(scale=0.6, size=n)
panels.append(("вилка", "открытия пушей", "брони", pushes, books, np.abs(eng) < 0.15,
               "вовлечённость → обе", "срез: вовлечённость ≈ 0"))

# Труба: просмотры отеля → добавления в избранное → брони
views = r.normal(size=n)
fav = 0.9 * views + r.normal(scale=0.45, size=n)
books2 = 0.9 * fav + r.normal(scale=0.45, size=n)
panels.append(("труба", "просмотры отеля", "брони", views, books2, np.abs(fav) < 0.1,
               "просмотры → избранное → брони", "срез: избранное ≈ 0"))

# Коллайдер: рейтинг отеля и размер скидки независимы; в топ выдачи попадают по сумме
rating = r.normal(size=n)
disc = r.normal(size=n)
score = rating + disc + r.normal(scale=0.3, size=n)
top = score > 1.2
panels.append(("коллайдер", "рейтинг отеля", "скидка", rating, disc, top,
               "рейтинг → топ выдачи ← скидка", "срез: только отели из топа"))

# Потомок коллайдера: клик по отелю зависит от попадания в топ (шумно)
click = (score + r.normal(scale=1.0, size=n)) > 1.2
panels.append(("потомок", "рейтинг отеля", "скидка", rating, disc, click,
               "топ выдачи → клик", "срез: только кликнутые отели"))

fig, axes = style.figure(1, 4, size=(12, 3.6))
for ax, (name, xl, yl, x, y, m, how, cut) in zip(axes, panels):
    r_all = np.corrcoef(x, y)[0, 1]
    r_cut = np.corrcoef(x[m], y[m])[0, 1]
    ax.scatter(x[~m], y[~m], s=3, color=style.GREY, alpha=0.35, lw=0)
    ax.scatter(x[m], y[m], s=5, color=style.C1, alpha=0.8, lw=0)
    for xx, yy, c in [(x, y, style.INK2), (x[m], y[m], style.C1)]:
        b = np.polyfit(xx, yy, 1)
        g = np.linspace(-3, 3, 10)
        ax.plot(g, np.polyval(b, g), color=c, lw=1.6)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(f"{name}\n{how}", fontsize=10)
    f2 = lambda v: style.fmt(0.0 if abs(v) < 0.005 else v)
    style.label(ax, -3.0, 2.9, f"r все = {f2(r_all)}\nr в срезе = {f2(r_cut)}", va="top", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.85, lw=0, pad=1.5))
    style.label(ax, -3.0, -2.9, cut, va="bottom", fontsize=8.5, color=style.INK2)
    print(f"{name:<10} r во всех данных {r_all:+.2f}, в срезе {r_cut:+.2f}  ({cut}, n среза = {m.sum()})")
fig.suptitle("Связь двух переменных во всех данных и внутри среза по третьей", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, f"Синтетические данные, n = {n:,} на панель. Серые точки и линия — все данные; синие — срез.".replace(f"{n:,}", f"{n:,}".replace(",", " ")))
style.save(fig, IMG / "c4_structures.png")

# %% [markdown]
# Вилка и труба: связь есть, контроль по средней переменной её **закрывает**.
# Коллайдер: связи нет, контроль её **создаёт**. Контроль по потомку коллайдера — тоже,
# только слабее.
#
# ## 2. Проверка путей своими руками
#
# DAG — словарь «откуда → куда». Путь между A и Y — любая цепочка рёбер без повторов,
# направление рёбер не важно. Путь **закрыт**, если на нём есть не-коллайдер из набора
# контролей или коллайдер, который сам и все его потомки не в наборе.
#
# Мир «Чемодана» для этой практики:
#
# - X — вовлечённость; A — подписка «Чемодан Плюс»; Y — траты за полгода, тыс. ₽;
# - M — брони со скидкой Плюса (подписка → брони → траты);
# - C — VIP-статус: дают подписчикам и тем, кто много тратит;
# - D — число отзывов: чем больше поездок и трат, тем больше отзывов;
# - Z — размер семьи: влияет только на траты; W — баннер подписки в iOS: влияет только на подписку;
# - B — пришёл по приглашению друга; U1 — друзья с подпиской, U2 — любит ездить компанией
#   (U1 и U2 в логах нет).

# %%
EDGES = [("X", "A"), ("X", "M"), ("X", "Y"), ("W", "A"), ("U1", "A"), ("U1", "B"), ("U2", "B"),
         ("U2", "Y"), ("A", "M"), ("M", "Y"), ("A", "Y"), ("Z", "Y"), ("A", "C"), ("Y", "C"), ("Y", "D")]
CHILDREN = {}
for a, b in EDGES:
    CHILDREN.setdefault(a, set()).add(b)
NODES = sorted(set(chain.from_iterable(EDGES)))


def descendants(v):
    out, stack = set(), [v]
    while stack:
        for c in CHILDREN.get(stack.pop(), ()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def paths(src, dst):
    """Все простые пути src … dst в неориентированном скелете графа."""
    nbr = {v: set() for v in NODES}
    for a, b in EDGES:
        nbr[a].add(b)
        nbr[b].add(a)
    out, stack = [], [[src]]
    while stack:
        p = stack.pop()
        for nx in sorted(nbr[p[-1]]):
            if nx in p:
                continue
            if nx == dst:
                out.append(p + [nx])
            else:
                stack.append(p + [nx])
    return out


def edge(a, b):
    return (a, b) in EDGES


def is_open(path, given):
    for i in range(1, len(path) - 1):
        prev, v, nxt = path[i - 1], path[i], path[i + 1]
        collider = edge(prev, v) and edge(nxt, v)
        if collider:
            if v not in given and not (descendants(v) & given):
                return False
        elif v in given:
            return False
    return True


def show(path):
    s = path[0]
    for a, b in zip(path, path[1:]):
        s += (" → " if edge(a, b) else " ← ") + b
    return s


ALL_PATHS = paths("A", "Y")
CAUSAL = [p for p in ALL_PATHS if all(edge(a, b) for a, b in zip(p, p[1:]))]
print(f"Путей между A и Y: {len(ALL_PATHS)}, из них причинных: {len(CAUSAL)}")
for p in sorted(ALL_PATHS, key=lambda p: (len(p), show(p))):
    kind = "причинный" if p in CAUSAL else ("бэкдор" if edge(p[1], "A") else "некаузальный")
    print(f"  {show(p):<32} {kind}")


def diagnose(given):
    given = set(given)
    bad_desc = sorted(given & descendants("A"))
    open_nc = [show(p) for p in ALL_PATHS if p not in CAUSAL and is_open(p, given)]
    closed_causal = [show(p) for p in CAUSAL if not is_open(p, given)]
    return bad_desc, open_nc, closed_causal


# %% [markdown]
# ## 3. Мир, где ответ известен
#
# Подписка увеличивает траты на 5 тыс. ₽ напрямую и ещё на 2 · 1,5 = 3 тыс. ₽ через
# брони со скидкой Плюса. **Полный эффект — 8 тыс. ₽**, прямой — 5. Руководитель спрашивает
# про полный: «что даст подписка».

# %%
TOTAL, DIRECT = 8.0, 5.0


def simulate(n, seed, effect_direct=DIRECT):
    r = np.random.default_rng(seed)
    X = r.normal(size=n)                                    # вовлечённость
    W = (r.random(n) < 0.4).astype(float)                   # видел баннер подписки (iOS)
    U1, U2 = r.normal(size=n), r.normal(size=n)              # скрытые: друзья с подпиской, любит компанию
    Z = r.normal(size=n)                                    # размер семьи (стандартизованный)
    A = (r.random(n) < logistic(-1.5 + 1.0 * X + 3.0 * W + 1.5 * U1)).astype(float)
    M = 2.0 * A + 0.5 * X + r.normal(size=n)                # брони со скидкой Плюса
    Y = 30 + effect_direct * A + 1.5 * M + 4.0 * X + 6.0 * Z + 4.0 * U2 + r.normal(scale=4, size=n)
    C = ((3.0 * A + 0.3 * (Y - 30) + r.normal(scale=2, size=n)) > 4).astype(float)   # VIP-статус
    D = 0.3 * Y + r.normal(scale=2, size=n)                 # число отзывов
    B = ((U1 + U2 + r.normal(scale=0.5, size=n)) > 1).astype(float)                  # пришёл по приглашению
    return pd.DataFrame(dict(X=X, W=W, Z=Z, A=A, M=M, Y=Y, C=C, D=D, B=B))


def ols_A(df, controls):
    X = np.column_stack([np.ones(len(df)), df["A"]] + [df[c] for c in controls])
    beta, *_ = np.linalg.lstsq(X, df["Y"].to_numpy(), rcond=None)
    resid = df["Y"].to_numpy() - X @ beta
    s2 = resid @ resid / (len(df) - X.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return beta[1], se


SETS = [
    ("без контролей", []),
    ("X", ["X"]),
    ("X + Z (семья)", ["X", "Z"]),
    ("X + W (баннер)", ["X", "W"]),
    ("X + B (приглашение)", ["X", "B"]),
    ("X + M (брони Плюса)", ["X", "M"]),
    ("X + D (отзывы)", ["X", "D"]),
    ("X + C (VIP)", ["X", "C"]),
    ("всё сразу", ["X", "Z", "W", "B", "M", "D", "C"]),
]

df = simulate(5_000, seed=42)
print(f"Доля подписчиков: {df.A.mean():.1%}; средние траты {df.Y.mean():.1f} тыс. ₽")
res = []
for name, ctrl in SETS:
    b, se = ols_A(df, ctrl)
    bad_desc, open_nc, closed_causal = diagnose(ctrl)
    res.append((name, b, se))
    print(f"\n{name:<22} оценка {b:6.2f} ± {1.96 * se:.2f}")
    if bad_desc:
        print("   в наборе потомки подписки:", ", ".join(bad_desc))
    if open_nc:
        print("   открытые некаузальные пути:", "; ".join(open_nc))
    if closed_causal:
        print("   закрытые причинные пути:", "; ".join(closed_causal))
res = pd.DataFrame(res, columns=["набор", "оценка", "se"])

# %%
VERDICT = {"без контролей": "плохо", "X": "хорошо", "X + Z (семья)": "хорошо", "X + W (баннер)": "хорошо",
           "X + B (приглашение)": "плохо", "X + M (брони Плюса)": "плохо", "X + D (отзывы)": "плохо",
           "X + C (VIP)": "плохо", "всё сразу": "плохо"}
fig, ax = style.figure(size=(8.5, 4.8))
ys = np.arange(len(res))[::-1]
for y, (_, row) in zip(ys, res.iterrows()):
    c = style.C1 if VERDICT[row["набор"]] == "хорошо" else style.C2
    ax.errorbar(row["оценка"], y, xerr=1.96 * row.se, fmt="o", color=c, ms=6, capsize=0, lw=2)
    style.label(ax, row["оценка"] + 1.96 * row.se + 0.25, y, style.fmt(row["оценка"], 1), ha="left")
ax.axvline(TOTAL, color=style.TRUTH, ls="--", lw=1.2)
ax.axvline(DIRECT, color=style.GREY, ls=":", lw=1.4)
style.label(ax, TOTAL + 0.15, len(res) - 0.35, "полный эффект 8", ha="left", va="center")
style.label(ax, DIRECT - 0.15, len(res) - 0.35, "прямой 5", ha="right", va="center", color=style.INK2)
ax.set_yticks(ys, res["набор"])
ax.set_ylim(-0.7, len(res) + 0.1)
ax.set_xlabel("коэффициент при подписке в регрессии трат, тыс. ₽")
style.title(ax, "Эффект подписки при разных наборах контролей",
            "одна выборка, n = 5 000, seed 42; точка — оценка, линия — 95%-й интервал")
style.note(fig, "Синий — наборы, которые закрывают все некаузальные пути и не трогают потомков подписки; оранжевый — остальные.")
style.save(fig, IMG / "c4_controls.png")

# %% [markdown]
# ## 4. Точность: «нейтральные» контроли
#
# Z (размер семьи) и W (баннер) не нужны для закрытия путей. Но они меняют **точность**:
# Z объясняет часть разброса трат и сужает интервал, W объясняет часть разброса подписки
# и расширяет его. Повторим симуляцию 500 раз.

# %%
reps = []
for s in range(500):
    d = simulate(2_000, seed=1_000 + s)
    reps.append([ols_A(d, c)[0] for c in (["X"], ["X", "Z"], ["X", "W"], ["X", "B"])])
reps = pd.DataFrame(reps, columns=["X", "X + Z", "X + W", "X + B"])
print(reps.agg(["mean", "std"]).round(3).to_string())
print(f"M-смещение не случайность: среднее X + B по 500 симуляциям {reps['X + B'].mean():.2f} при истине {TOTAL:.0f}")
print(f"Разброс X + Z меньше, чем у X, в {reps['X'].std() / reps['X + Z'].std():.2f} раза;"
      f" X + W больше в {reps['X + W'].std() / reps['X'].std():.2f} раза")

# %%
fig, ax = style.figure(size=(8, 3.8))
bins = np.linspace(4.5, 11.5, 60)
for col, c in [("X + W", style.C2), ("X", style.GREY), ("X + Z", style.C1)]:
    ax.hist(reps[col], bins=bins, histtype="stepfilled" if col == "X + Z" else "step",
            color=c, alpha=0.55 if col == "X + Z" else 1, lw=1.8)
ax.axvline(TOTAL, color=style.TRUTH, ls="--", lw=1.2)
ymax = ax.get_ylim()[1]
style.label(ax, TOTAL + 0.1, ymax * 0.95, "истина 8", ha="left", va="top")
style.label(ax, 4.6, ymax * 0.95, f"sd оценки:\nX + Z — {style.fmt(reps['X + Z'].std())}\nX — {style.fmt(reps['X'].std())}\n"
            f"X + W — {style.fmt(reps['X + W'].std())}", ha="left", va="top")
ax.set_xlabel("оценка эффекта подписки, тыс. ₽")
ax.set_ylabel("число симуляций")
style.title(ax, "Оценки с минимальным набором и с «нейтральными» контролями",
            "500 симуляций по 2 000 клиентов; синий — X + Z, серый — X, оранжевый — X + W")
style.save(fig, IMG / "c4_precision.png")

# %% [markdown]
# ## 5. Ложная связь через коллайдер
#
# Самый наглядный случай: пусть подписка **вообще не влияет** на траты, а подписку
# раздают случайно. VIP-статус по-прежнему дают подписчикам и тем, кто много тратит.
# Сравним траты подписчиков и остальных во всех данных и внутри VIP / не-VIP.

# %%
r = np.random.default_rng(43)
n0 = 20_000
A0 = (r.random(n0) < 0.5).astype(float)                    # подписка по монетке
Y0 = 30 + 6 * r.normal(size=n0)                            # траты от подписки не зависят
C0 = ((3.0 * A0 + 0.3 * (Y0 - 30) + r.normal(scale=2, size=n0)) > 4)
groups = {"все клиенты": np.ones(n0, bool), "VIP": C0, "не VIP": ~C0}
coll = []
for g, m in groups.items():
    y1, y0 = Y0[m & (A0 == 1)].mean(), Y0[m & (A0 == 0)].mean()
    coll.append((g, y0, y1, y1 - y0, m.sum()))
    print(f"{g:<12} без подписки {y0:5.1f}, с подпиской {y1:5.1f}, разница {y1 - y0:+.1f} тыс. ₽ (n = {m.sum()})")
coll = pd.DataFrame(coll, columns=["группа", "без", "с", "разница", "n"])
b_c, _ = ols_A(pd.DataFrame(dict(A=A0, Y=Y0, C=C0.astype(float))), ["C"])
print(f"Регрессия траты ~ подписка + VIP: {b_c:+.2f} тыс. ₽ при истинном эффекте 0")

# %%
fig, ax = style.figure(size=(8, 3.8))
x = np.arange(3)
ax.bar(x - 0.18, coll["без"], width=0.34, color=style.GREY)
ax.bar(x + 0.18, coll["с"], width=0.34, color=style.C1)
for xi, row in coll.iterrows():
    style.label(ax, xi - 0.18, row["без"] + 0.5, style.fmt(row["без"], 1), ha="center", va="bottom", color=style.INK2)
    style.label(ax, xi + 0.18, row["с"] + 0.5, style.fmt(row["с"], 1), ha="center", va="bottom")
    style.label(ax, xi, max(row["без"], row["с"]) + 4.2, f"разница {style.fmt(row['разница'], 1)}", ha="center",
                va="bottom", weight="bold")
ax.set_xticks(x, coll["группа"])
ax.set_ylim(0, coll[["без", "с"]].max().max() * 1.3)
ax.set_ylabel("средние траты, тыс. ₽")
style.label(ax, -0.18, coll["без"].iloc[0] * 0.5, "без\nподписки", ha="center", fontsize=9, color="white", weight="bold")
style.label(ax, 0.18, coll["с"].iloc[0] * 0.5, "с\nподпиской", ha="center", fontsize=9, color="white", weight="bold")
ax.set_xlim(-0.6, 2.6)
style.title(ax, "Траты подписчиков и остальных: все клиенты, VIP и не VIP",
            "подписка по монетке и не влияет на траты; VIP дают подписчикам и тем, кто много тратит")
style.note(fig, "Синтетические данные, n = " + f"{n0:,}".replace(",", " ") + ". Истинный эффект подписки — ноль.")
style.save(fig, IMG / "c4_collider.png")

# %% [markdown]
# Во всех данных разницы нет — подписка не работает. Внутри VIP и внутри не-VIP
# подписчики тратят **меньше**. Это не эффект: среди VIP неподписчики попали в статус
# только благодаря большим тратам, а подписчикам хватило подписки.
#
# ## Задания
#
# 1. Найдите в выводе раздела 3 путь A → M ← X → Y. Почему контроль только по M (без X)
#    открывает его? Проверьте `diagnose(["M"])` и регрессию с одним M.
# 2. Сделайте связь U1 → A и U2 → Y слабее (например, 0,5 и 1,0). Как изменится смещение
#    от контроля B? Почему M-смещение часто небольшое — и почему его всё равно стоит знать?
# 3. Добавьте скрытый конфаундер U3 → A, U3 → Y и сравните смещение наборов X и X + W.
#    Почему «нейтральный» W теперь вреден?
# 4. Руководитель спрашивает уже про прямой эффект подписки, без броней Плюса. Какой
#    набор контролей подходит и почему VIP-статус всё равно нельзя добавлять?
