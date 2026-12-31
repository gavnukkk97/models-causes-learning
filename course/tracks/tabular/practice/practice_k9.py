"""Практика К9. Рекомендации: популярное, соседи, скрытые вкусы, метрики порядка, смещение показов.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k9.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К9. Рекомендации: что показать на главном экране
#
# На главном экране «Чемодана» пять карточек с направлениями. Сейчас там пять самых популярных, одинаковых
# для всех. Команда хочет «как в кино»: каждому своё.
#
# В этой практике мы:
# 1. создадим клиентов, вкусы которых знаем, и историю их поездок;
# 2. соберём три рекомендателя: популярное, соседи, скрытые вкусы (матричное разложение);
# 3. измерим не точность чисел, а порядок: попадание в пятёрку и NDCG;
# 4. посмотрим, что делать с новичками;
# 5. увидим, как место в списке притворяется качеством;
# 6. поймаем офлайн-проверку на любви к старому списку;
# 7. запустим петлю «показали — кликнули — показали снова» и разорвём её;
# 8. отделим покупки из списка от покупок благодаря списку.
#
# Данные синтетические: названия городов настоящие, популярность и вкусы придуманы.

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
IMG = ROOT / "course" / "tracks" / "tabular" / "images"

import numpy as np

from lib import style
from lib.world import logistic

style.setup()

# %% [markdown]
# ## 1. Клиенты, направления и вкусы
#
# У каждого клиента своя смесь четырёх вкусов, у каждого направления — свой профиль. Интерес к направлению
# складывается из его общей популярности и совпадения профиля со вкусом. В данных ничего этого нет: видна
# только история — куда человек уже ездил.

# %%
PLACES = {                                                   # внутри темы — от известных к редким
    "море": "Сочи Анталья Калининград Геленджик Анапа Дубай Батуми Шарм-эль-Шейх Хургада Пхукет Владивосток Бодрум Дербент Нячанг Гоа Мале Светлогорск Зеленоградск",
    "горы": "Красная_Поляна Горно-Алтайск Архыз Домбай Шерегеш Эльбрус Алматы Гудаури Кировск Байкальск Петропавловск-Камчатский Белокуриха Бишкек Шымбулак",
    "города": "Москва Санкт-Петербург Казань Стамбул Нижний_Новгород Екатеринбург Ереван Тбилиси Минск Новосибирск Ташкент Баку Пекин Шанхай Гонконг Астана",
    "история": "Ярославль Великий_Новгород Суздаль Каир Псков Самарканд Выборг Кострома Бухара Луксор Тобольск Хива",
}
NAMES = [n.replace("_", " ") for v in PLACES.values() for n in v.split()]
THEME = np.repeat(range(4), [len(v.split()) for v in PLACES.values()])
M, TOP = len(NAMES), 5


def make_world(n_users, seed):
    """Интерес клиента к направлению (score) и история поездок. Последняя поездка отложена для проверки."""
    r, w = np.random.default_rng(seed), np.random.default_rng(1)              # направления одни и те же, клиенты разные
    profile = 0.7 * np.eye(4)[THEME] + 0.3 * w.dirichlet(np.ones(4), M)
    fame = np.concatenate([np.linspace(1.5, -1.3, n) for n in np.bincount(THEME)]) + w.normal(0, 0.3, M)
    taste = r.dirichlet(np.full(4, 0.35), n_users)
    score = fame + 4.5 * taste @ profile.T
    trips = 1 + r.negative_binomial(1.2, 0.17, n_users)                         # у многих одна-две поездки, у немногих десятки
    trips = np.minimum(trips, 30)
    order = np.argsort(-(score + r.gumbel(size=score.shape)), axis=1)           # поездки без повторов, вероятность ~ exp(score)
    rank = np.argsort(order, axis=1)
    seen = rank < trips[:, None]
    nxt = order[np.arange(n_users), trips]                                      # следующая поездка — её и надо угадать
    return dict(score=score, seen=seen, next=nxt, trips=trips, fame=fame, taste=taste)


W = make_world(6000, 2)
seen, nxt, trips, score = W["seen"], W["next"], W["trips"], W["score"]
R = seen.astype(np.float64)
pop = R.sum(0)
print(f"клиентов {len(R)}, направлений {M}, поездок {int(R.sum())}; заполнено {R.mean():.3f} таблицы; у {np.mean(trips <= 2):.2f} клиентов одна-две поездки")
print("самые популярные:", ", ".join(f"{NAMES[i]} ({int(pop[i])})" for i in np.argsort(-pop)[:TOP]))

# %% [markdown]
# ## 2. Три рекомендателя
#
# Каждый выдаёт клиенту балл для каждого направления. Дальше одно и то же: убрать места, где клиент уже
# был, и взять пять первых.


# %%
def neighbours(R, shrink=20):
    """Сходство направлений: как часто туда ездят одни и те же люди. shrink гасит случайные совпадения."""
    n = R.sum(0)
    S = (R.T @ R) / (np.sqrt(np.outer(n, n)) + shrink)
    np.fill_diagonal(S, 0)
    return S


def tastes(R, k=6, alpha=1.0, lam=40.0, steps=10, seed=0):
    """Скрытые вкусы (ALS для неявных сигналов): R ≈ U·V, поездкам верим сильнее, чем пустым клеткам."""
    r = np.random.default_rng(seed)
    V = r.normal(0, 0.1, (R.shape[1], k))
    solve = lambda R, V: np.linalg.solve(V.T @ V + lam * np.eye(k) + alpha * np.einsum("ui,ik,il->ukl", R, V, V, optimize=True), ((1 + alpha) * R @ V)[:, :, None])[:, :, 0]
    for _ in range(steps):
        U = solve(R, V)                                                          # вкусы клиентов при известных направлениях
        V = solve(R.T, U)                                                        # направления при известных вкусах
    return solve(R, V), V


def lists(points, seen, k=TOP):
    return np.argsort(-np.where(seen, -np.inf, points), axis=1, kind="stable")[:, :k]


S = neighbours(R)
U, V = tastes(R)
r0 = np.random.default_rng(0)
POINTS = {"случайные": r0.random(R.shape), "популярное": np.tile(pop, (len(R), 1)), "соседи": R @ S, "скрытые вкусы": U @ V.T, "вкусы известны": score}
L = {k: lists(v, seen) for k, v in POINTS.items()}
i = NAMES.index("Самарканд")
print("соседи Самарканда:", ", ".join(NAMES[j] for j in np.argsort(-S[i])[:5]))

# %% [markdown]
# ## 3. Меряем порядок
#
# Прячем последнюю поездку и смотрим, попала ли она в пятёрку (hit rate) и насколько высоко (NDCG: первое
# место даёт 1, второе 0,63, пятое 0,39, мимо — 0).


# %%
def quality(L, nxt):
    hit = L == nxt[:, None]
    return hit.any(1), (hit / np.log2(np.arange(2, L.shape[1] + 2))).sum(1)


for k, v in L.items():
    h, g = quality(v, nxt)
    print(f"{k:<16} попадание {h.mean():.3f}, NDCG {g.mean():.3f}; разных направлений в списках {len(np.unique(v))} из {M}; доля показов у пяти самых частых {np.sort(np.bincount(v.ravel(), minlength=M))[-5:].sum() / v.size:.2f}")
# настройки разложения подбираем на других клиентах, чтобы не выбирать победителя на проверке (К7)
T = make_world(6000, 5)
for k in (4, 6, 10):
    q = [quality(lists((lambda u, v: u @ v.T)(*tastes(T["seen"] * 1.0, k=k, lam=lam)), T["seen"]), T["next"])[0].mean() for lam in (3, 12, 40, 120)]
    print(f"подбор на других клиентах, вкусов {k:>2}: попадание при штрафе 3, 12, 40, 120 —", " ".join(f"{v:.3f}" for v in q))
gap = quality(L["скрытые вкусы"], nxt)[0].astype(float) - quality(L["популярное"], nxt)[0]
b = np.random.default_rng(1).choice(gap, (2000, len(gap))).mean(1)
print(f"скрытые вкусы минус популярное: {gap.mean():.3f}, 95% бутстреп-интервал от {np.quantile(b, 0.025):.3f} до {np.quantile(b, 0.975):.3f}")
gap = quality(L["скрытые вкусы"], nxt)[0].astype(float) - quality(L["соседи"], nxt)[0]
b = np.random.default_rng(1).choice(gap, (2000, len(gap))).mean(1)
print(f"скрытые вкусы минус соседи: {gap.mean():.3f}, 95% бутстреп-интервал от {np.quantile(b, 0.025):.3f} до {np.quantile(b, 0.975):.3f}")
# тот же порядок — та же метрика: точность самих чисел не важна
odd = np.exp(3 * POINTS["скрытые вкусы"]) + 100
print(f"баллы исказили, порядок сохранили: попадание {quality(lists(odd, seen), nxt)[0].mean():.3f}")

# %% [markdown]
# ## 4. Новички
#
# Вкус по одной поездке не виден. Смотрим качество отдельно для клиентов с разной историей.

# %%
BINS = [(1, 1), (2, 3), (4, 7), (8, 14), (15, 30)]
NAMES_B = ["1", "2–3", "4–7", "8–14", "15+"]
by = {}
for k in ("популярное", "соседи", "скрытые вкусы", "вкусы известны"):
    h = quality(L[k], nxt)[0]
    by[k] = [h[(trips >= a) & (trips <= z)].mean() for a, z in BINS]
    print(f"{k:<16}", "; ".join(f"{b} поездок: {v:.3f}" for b, v in zip(NAMES_B, by[k])))
print("клиентов в группах:", [int(((trips >= a) & (trips <= z)).sum()) for a, z in BINS])
# новичок ответил на один вопрос: «что вам ближе — море, горы, города или история?»
answer = np.eye(4)[W["taste"].argmax(1)]
theme_pop = np.array([[pop[j] if THEME[j] == t else 0 for j in range(M)] for t in range(4)])
asked = lists(answer @ theme_pop, seen)
new = trips == 1
print(f"одна поездка: популярное {quality(L['популярное'], nxt)[0][new].mean():.3f}, популярное внутри выбранной темы {quality(asked, nxt)[0][new].mean():.3f}")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.4))
ax = axes[0]
order = ["случайные", "популярное", "соседи", "скрытые вкусы", "вкусы известны"]
val = [quality(L[k], nxt)[0].mean() for k in order]
ax.barh(range(5), val, height=0.6, color=[style.GREY, style.C2, style.C3, style.C1, style.GREY])
for j, v in enumerate(val):
    style.label(ax, v + 0.006, j, style.pct(v, 1))
ax.set_yticks(range(5), order)
ax.invert_yaxis()
ax.set_xlim(0, max(val) * 1.17)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("следующая поездка попала в пятёрку")
ax.grid(axis="y", visible=False)
style.title(ax, "Попадание в пять карточек", f"{style.fmt(len(R), 0)} клиентов, {M} направлений")
ax = axes[1]
for k, c in [("популярное", style.C2), ("соседи", style.C3), ("скрытые вкусы", style.C1)]:
    ax.plot(range(5), by[k], "o-", color=c, label=k)
ax.plot(range(5), by["вкусы известны"], color=style.TRUTH, ls="--", lw=1.4, label="вкусы известны")
ax.set_xticks(range(5), NAMES_B)
ax.set_ylim(0)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("поездок в истории клиента")
ax.set_ylabel("попадание в пятёрку")
ax.legend(loc="lower left")
style.title(ax, "Качество и длина истории", "те же клиенты, разбиты по числу поездок")
style.save(fig, IMG / "k9_quality.png")

# %%
# что нашли скрытые вкусы: направления на плоскости двух главных осей разложения
Vc = V - V.mean(0)
size, axis = np.linalg.svd(Vc, full_matrices=False)[1:]
xy = Vc @ axis[:2].T
for name, Z in [("две оси рисунка", xy), ("все шесть вкусов", Vc)]:
    near_ = np.argsort(((Z[:, None] - Z[None]) ** 2).sum(-1) + np.where(np.eye(M) > 0, np.inf, 0), 1)[:, 0]
    print(f"{name}: ближайший сосед из той же темы у {np.mean(THEME[near_] == THEME):.0%} направлений")
print(f"две оси дают {(size[:2] ** 2).sum() / (size ** 2).sum():.0%} разброса")
fig, ax = style.figure(size=(8.6, 5.6))
for t, (name, c, mark) in enumerate(zip(PLACES, [style.C1, style.C3, style.C2, style.C4], "o^sD")):
    q = THEME == t
    ax.plot(xy[q, 0], xy[q, 1], mark, color=c, ms=8, label=name)
for n in ["Сочи", "Пхукет", "Анталья", "Самарканд", "Суздаль", "Красная Поляна", "Шымбулак", "Москва"]:
    j = NAMES.index(n)
    dx, dy = {"Красная Поляна": (0.04, 0.035), "Самарканд": (0, 0.05)}.get(n, (0, 0.035))
    style.label(ax, xy[j, 0] + dx * np.ptp(xy[:, 0]), xy[j, 1] + dy * np.ptp(xy[:, 1]), n, ha="center")
ax.set_xticks([])
ax.set_yticks([])
ax.grid(visible=False)
ax.legend(loc="best")
style.title(ax, "Направления в пространстве скрытых вкусов", "разложение видело только поездки; цвет — тема, которую оно не знало")
style.save(fig, IMG / "k9_map.png")

# %% [markdown]
# ## 5. Место в списке притворяется качеством
#
# Клик требует двух событий: карточку заметили и она понравилась. Верхнюю замечают почти все, пятую —
# немногие. Если сравнивать CTR карточек, стоявших на разных местах, мы меряем внимание, а не интерес.

# %%
LOOK = np.array([1.0, 0.62, 0.42, 0.31, 0.24])                                 # вероятность заметить карточку на месте 1…5
like = logistic(score - 5.2)                                                    # вероятность кликнуть, если заметил


def clicks(shown, like, r):
    """Лог показов: списки shown и клики по ним."""
    return r.random(shown.shape) < LOOK * np.take_along_axis(like, shown, 1)


r = np.random.default_rng(3)
who = r.integers(0, len(R), 200_000)
old = L["популярное"][who]
c_old = clicks(old, like[who], r)
print("CTR по местам, старый список:", " ".join(f"{v:.3f}" for v in c_old.mean(0)))
mixed = np.take_along_axis(old, np.argsort(r.random(old.shape), 1), 1)          # тем же людям — те же карточки в случайном порядке
c_mix = clicks(mixed, like[who], r)
look_hat = c_mix.mean(0) / c_mix.mean(0)[0]
print("CTR по местам, карточки перемешаны:", " ".join(f"{v:.3f}" for v in c_mix.mean(0)), "→ внимание относительно первого места", " ".join(f"{v:.2f}" for v in look_hat), "; в мире", LOOK)
five = np.argsort(-pop)[:TOP]
truth = np.array([like[~seen[:, j], j].mean() for j in five])
raw = np.array([c_old[old == j].mean() for j in five])
fixed = np.array([c_old[old == j].sum() / look_hat[np.where(old == j)[1]].sum() for j in five])
for j, a, b_, t in zip(five, raw, fixed, truth):
    print(f"{NAMES[j]:<16} CTR в логе {a:.3f}, с поправкой на место {b_:.3f}, интерес среди тех, кто там не был {t:.3f}")

# %% [markdown]
# ## 6. Офлайн-проверка любит старый список
#
# Берём клики из лога старого списка и спрашиваем: сколько из них угадал бы каждый рекомендатель? Старый
# список угадает все — кликать можно было только по нему.

# %%
expected = lambda Lk: (LOOK * np.take_along_axis(like, Lk, 1)).sum(1).mean()      # клики на показ списка: настоящий ответ
rows, cols = np.where(c_old)
clicked = old[rows, cols]
for k in ("популярное", "соседи", "скрытые вкусы"):
    share = (L[k][who[rows]] == clicked[:, None]).any(1).mean()
    print(f"{k:<16} угадано кликов из старого лога {share:.3f}; настоящих кликов на 100 показов списка {100 * expected(L[k]):.1f}")

# честная проверка по логам: 5% трафика видит случайные карточки
r = np.random.default_rng(4)
m = 20_000
wr = r.integers(0, len(R), m)
rnd = lists(r.random((m, M)), seen[wr])
c_rnd = clicks(rnd, like[wr], r)
free = M - trips[wr]                                                             # из скольких направлений выбирали случайные
est = {}
for k in ("популярное", "соседи", "скрытые вкусы"):
    place = (L[k][wr][:, None, :] == rnd[:, :, None])                            # совпала ли случайная карточка с карточкой нового списка
    want = (place * look_hat).sum(2)                                             # внимание на её месте в новом списке
    val = (c_rnd / look_hat * want).sum(1) * free / TOP                          # вес = 1 / вероятность показа
    est[k] = val
    print(f"{k:<16} оценка по {m} случайным спискам: {100 * val.mean():.1f} ± {100 * 1.96 * val.std() / np.sqrt(m):.1f} клика на 100 показов")

d = est["соседи"] - est["популярное"]
print(f"соседи минус популярное по тем же спискам: {100 * d.mean():.1f} ± {100 * 1.96 * d.std() / np.sqrt(m):.1f}")

# %%
fig, axes = style.figure(1, 2, size=(11, 3.9))
ks = ["популярное", "соседи", "скрытые вкусы"]
col = [style.C2, style.C3, style.C1]
share = [(L[k][who[rows]] == clicked[:, None]).any(1).mean() for k in ks]
real = [100 * expected(L[k]) for k in ks]
for ax, v, f, xl in [(axes[0], share, lambda x: f"{x:.0%}", "доля угаданных кликов из лога"), (axes[1], real, lambda x: style.fmt(x, 1), "кликов на 100 показов списка")]:
    ax.barh(range(3), v, height=0.55, color=col)
    for j, x in enumerate(v):
        style.label(ax, x + max(v) * 0.02, j, f(x))
    ax.set_yticks(range(3), ks)
    ax.invert_yaxis()
    ax.set_xlim(0, max(v) * 1.15)
    ax.set_xlabel(xl)
    ax.grid(axis="y", visible=False)
axes[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
style.title(axes[0], "Проверка по старому логу", "лог собран, когда всем показывали популярное")
style.title(axes[1], "Что будет на самом деле", "ожидаемые клики в этом синтетическом мире")
style.save(fig, IMG / "k9_offline.png")

# %% [markdown]
# ## 7. Петля и разведка
#
# Общий список собирают по продажам за последние восемь недель. Раз в четыре недели в каталоге появляется
# новое направление. Продаж у него нет, поэтому его не показывают, поэтому продаж и не будет. Сравним три
# правила для пятого места:
#
# - **по продажам** — пятое место, как и остальные, занимает лидер продаж;
# - **случайное** — пятое место каждый раз у случайного направления из всего каталога;
# - **полка новинок** — четыре недели пятое место у новинки, дальше она соревнуется на равных.
#
# Во втором и третьем правиле список упорядочен не по продажам, а по доле кликов с поправкой на место
# (раздел 5). У стартовой пятёрки эта доля измерена заранее: неделю её показывали вперемешку.

# %%
find = logistic(-0.6 + (W["fame"] - W["fame"].mean()) / W["fame"].std())        # вероятность найти направление самому, без карточки
interest = like.mean(0)
WEEKS, VIEWS, EVERY, SHELF = 60, 3000, 4, 4
N_NEW = WEEKS // EVERY
BORN = np.r_[np.full(M, -99), np.arange(N_NEW) * EVERY]                          # неделя появления


def loop(rule, seed):
    r = np.random.default_rng(seed)
    appeal = np.r_[interest, r.choice(interest, N_NEW) * np.exp(r.normal(0, 0.3, N_NEW))]   # новинки в среднем такие же, как старые
    own = lambda week: r.binomial(VIEWS, 0.15 * np.r_[find, np.full(N_NEW, 0.03)] * appeal) * (BORN <= week)   # 15% гостей ищут сами
    sales = [own(-1) for _ in range(8)]                                          # восемь недель до запуска списка
    shows, got, value, best = np.zeros(M + N_NEW), np.zeros(M + N_NEW), [], []
    top = np.argsort(-np.sum(sales, 0), kind="stable")[:TOP]
    shows[top] = VIEWS * LOOK.mean()
    got[top] = r.binomial(int(VIEWS * LOOK.mean()), appeal[top])
    for week in range(WEEKS):
        live = np.where(BORN <= week)[0]
        rate = np.where((BORN <= week) & (shows >= 300), got / np.maximum(shows, 1), -1)   # доля кликов на одно внимание
        young = np.where((BORN <= week) & (BORN > week - SHELF))[0]
        if rule == "по продажам":
            top = np.argsort(-np.sum(sales[-8:], 0), kind="stable")[:TOP]
        elif week:
            top = np.argsort(-rate, kind="stable")[:TOP]
        week_sales, total = own(week), 0
        for _ in range(20):                                                       # двадцать порций гостей
            cards = top.copy()
            if rule == "случайное":
                cards[-1] = r.choice(np.setdiff1d(live, top[:-1]))
            if rule == "полка новинок":
                cards = np.r_[top[top != young[-1]][:TOP - 1], young[-1]]
            k = r.binomial(VIEWS // 20, LOOK * appeal[cards])
            shows[cards] += VIEWS // 20 * LOOK
            got[cards] += k
            week_sales[cards] += k
            total += k.sum()
        sales.append(week_sales)
        value.append(total / VIEWS)
        best.append((LOOK * np.sort(appeal[live])[::-1][:TOP]).sum())
    return np.array(value), np.array(best), np.sum(top >= M)


RULES = ["по продажам", "случайное", "полка новинок"]
runs = {e: [loop(e, s) for s in range(150)] for e in RULES}
for e in RULES:
    v = 100 * np.array([x[0] for x in runs[e]])
    print(f"{e:<14} кликов на 100 показов — недели 1–4 {v[:, :4].mean():.1f}, все 60 недель {v.mean():.2f}, последние десять {v[:, -10:].mean():.1f}; новинок в последней пятёрке {np.mean([x[2] for x in runs[e]]):.2f}")
BESTV = 100 * np.mean([x[1] for x in runs[RULES[0]]], 0)
print(f"лучший возможный общий список: неделя 1 {BESTV[0]:.1f}, последние десять {BESTV[-10:].mean():.1f}")
a, b = (np.array([x[0].mean() for x in runs[e]]) for e in ("полка новинок", "по продажам"))
d = 100 * (a - b)
print(f"полка минус продажи, среднее за 60 недель по запускам: {d.mean():.2f} ± {1.96 * d.std() / np.sqrt(len(d)):.2f}; полка впереди в {np.mean(d > 0):.0%} запусков")

fig, ax = style.figure(size=(8.6, 4.4))
x = np.arange(1, WEEKS + 1)
for e, c in zip(RULES, [style.C2, style.C3, style.C1]):
    ax.plot(x, 100 * np.mean([q[0] for q in runs[e]], 0), color=c, label=e)
ax.plot(x, BESTV, color=style.TRUTH, ls="--", lw=1.4, label="лучший возможный список")
ax.set_xlabel("неделя")
ax.set_ylabel("кликов на 100 показов списка")
ax.legend(loc="upper left", ncols=2)
lo_, hi_ = ax.get_ylim()
ax.set_ylim(lo_, hi_ + 0.28 * (hi_ - lo_))
style.title(ax, "Кому отдать пятое место", "среднее по 150 запускам; новое направление — раз в четыре недели; ось не от нуля")
style.save(fig, IMG / "k9_loop.png")

# %% [markdown]
# ## 8. Покупки из списка и покупки благодаря списку
#
# Москву клиент нашёл бы и сам. Допустим, без подсказки человек находит направление тем чаще, чем оно
# популярнее. Прирост от показа = интерес × вероятность, что сам не нашёл бы.

# %%
gain = like * (1 - find)                                                         # здесь интерес известен: мир синтетический
print(f"находят сами: {NAMES[int(np.argmax(find))]} {find.max():.2f}, {NAMES[int(np.argmin(find))]} {find.min():.2f}")
for name, p in [("популярное", POINTS["популярное"]), ("самый вероятный интерес", like), ("самый большой прирост", gain)]:
    q = lists(p, seen)
    a, g = (LOOK * np.take_along_axis(like, q, 1)).sum(1).mean(), (LOOK * np.take_along_axis(gain, q, 1)).sum(1).mean()
    print(f"{name:<24} кликов на 100 показов {100 * a:.1f}, из них новых {100 * g:.1f} — {g / a:.0%}")

# %% [markdown]
# ## Задания
#
# 1. Поставьте `shrink=0` в `neighbours`. Что станет с качеством и какие соседи появятся у редких направлений?
# 2. Меняйте число скрытых вкусов `k`: 1, 2, 4, 6, 12, 30. Где качество перестаёт расти и где начинает падать?
# 3. Постройте NDCG и попадание не для пяти карточек, а для двадцати. Кто выигрывает теперь и почему?
# 4. В разделе 6 соберите 1 000 случайных показов вместо 20 000. Хватает ли их, чтобы отличить скрытые вкусы от
#    популярного?
