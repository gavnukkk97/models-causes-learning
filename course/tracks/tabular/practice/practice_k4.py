"""Практика К4. Сегменты: k-средних, смеси и кластеры в чистом шуме.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k4.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К4. Сегменты: k-средних и смеси
#
# Маркетинг «Чемодана» просит: «Разбейте клиентов на 3–5 типов, под каждый сделаем свои
# рассылки». Ответа «правильно — неправильно» в таких данных нет: типы никто не размечал.
# Поэтому легко выдать за сегменты то, что нарезал алгоритм.
#
# В этой практике мы:
# 1. напишем k-средних в несколько строк и посмотрим на его шаги;
# 2. увидим, как результат зависит от масштаба признаков и от случайного старта;
# 3. выберем число сегментов тремя способами и сравним клиентов с облаком без сегментов;
# 4. получим «сегменты» с красивыми портретами из чистого шума;
# 5. заменим жёсткое деление мягким — смесью распределений и EM-алгоритмом;
# 6. проверим, помогают ли сегменты решить, кому давать скидку.
#
# Данные синтетические. У каждого клиента есть скрытый тип, поэтому результат можно проверить.
# В жизни такой проверки нет — тем важнее увидеть её здесь.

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
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.patches import Ellipse
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from lib import style
from lib.clients import TRAVEL, TRAVEL_RU, TYPES, make_travelers, one_cloud, promo_test

style.setup()
JOBS = 4                                             # сколько ядер занимать
COLORS = np.array([style.C1, style.C2, style.C3])

# %% [markdown]
# ## 1. Данные: привычки клиентов
#
# 4 000 клиентов, у каждого четыре числа за год: за сколько дней обычно бронирует, на сколько
# ночей ездит, сколько платит за ночь, сколько раз в год. Все четыре скошены вправо, поэтому
# берём логарифмы и приводим к одному масштабу: среднее 0, разброс 1.

# %%
d = make_travelers(4000, seed=1)
true_type = d["type"].to_numpy()
raw = d[TRAVEL].to_numpy()
MU, SD = np.log(raw).mean(axis=0), np.log(raw).std(axis=0)


def scale(x):
    """Логарифм и стандартизация — всегда по средним и разбросам первой выгрузки."""
    return (np.log(np.asarray(x, dtype=float)) - MU) / SD


Z = scale(raw)
print("Медианы по скрытым типам (в жизни этой таблицы нет):")
print(d.groupby("type")[TRAVEL].median().round(1).set_axis(TYPES).to_string())
print("Доли типов:", dict(zip(TYPES, (np.bincount(true_type) / len(d)).round(3).tolist())))


def match(a, b):
    """Доля клиентов, у которых два деления совпали, при лучшем сопоставлении номеров групп."""
    k = max(a.max(), b.max()) + 1
    table = np.zeros((k, k))
    np.add.at(table, (a, b), 1)
    i, j = linear_sum_assignment(-table)
    return table[i, j].sum() / len(a)


def by_lead(labels, lead):
    """Номера групп по возрастанию медианной глубины брони, чтобы цвета не прыгали."""
    order = np.argsort([np.median(lead[labels == j]) for j in range(labels.max() + 1)])
    return np.argsort(order)[labels]


# %% [markdown]
# ## 2. k-средних своими руками
#
# Алгоритм повторяет два шага: отнести каждого клиента к ближайшему центру; передвинуть
# каждый центр в середину своих клиентов. Сумма квадратов расстояний до своих центров при
# этом только падает, поэтому алгоритм всегда останавливается.


# %%
def kmeans(X, k, r, steps=100):
    """Возвращает номера групп, центры и историю: (центры, номера, сумма квадратов) на каждом шаге."""
    centers = X[r.choice(len(X), k, replace=False)]                     # старт: k случайных клиентов
    history = []
    for _ in range(steps):
        dist = ((X[:, None, :] - centers[None]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)
        history.append((centers.copy(), labels, dist.min(axis=1).sum()))
        new = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return labels, centers, history


# Для картинки — только два признака: глубина и число ночей
Z2 = Z[:, :2]
_, _, hist = kmeans(Z2, 3, np.random.default_rng(12))
print("сумма квадратов по шагам:", " ".join(f"{h[2]:.0f}" for h in hist), f"| шагов: {len(hist)}")

fig, axes = style.figure(1, 4, size=(12.5, 3.7), sharex=True, sharey=True)
show = np.random.default_rng(0).choice(len(Z2), 900, replace=False)
shown_steps = [0, 1, 3, len(hist) - 1]
final_order = np.argsort(np.argsort(hist[-1][0][:, 0]))               # цвет — по конечному месту центра
for ax, s in zip(axes, shown_steps):
    c, lab, sse = hist[s]
    ax.scatter(d["lead"].iloc[show], d["nights"].iloc[show], s=7, alpha=0.55, lw=0, color=COLORS[final_order[lab[show]]])
    cx, cy = np.exp(c[:, 0] * SD[0] + MU[0]), np.exp(c[:, 1] * SD[1] + MU[1])
    ax.scatter(cx, cy, s=150, color=COLORS[final_order], edgecolor="white", linewidth=2, zorder=5)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xticks([1, 10, 100], ["1", "10", "100"]), ax.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlabel("глубина брони, дней")
    ax.set_title(("старт" if s == 0 else f"шаг {s}") + f": сумма {style.fmt(sse, 0)}", fontsize=11)
axes[0].set_ylabel("ночей в поездке")
style.note(fig, "Большие точки — центры групп. Показаны 900 из 4 000 клиентов, оси логарифмические. Данные синтетические.")
style.save(fig, IMG / "k4_steps.png")

own = min((kmeans(Z, 3, np.random.default_rng(s)) for s in range(10)), key=lambda t: t[2][-1][2])
sk = KMeans(3, n_init=10, random_state=0).fit(Z)
print(f"четыре признака, лучший из 10 стартов: свой код {own[2][-1][2]:.1f}, scikit-learn {sk.inertia_:.1f}; "
      f"деления совпали у {match(own[0], sk.labels_):.3f} клиентов")

# %% [markdown]
# ## 3. Масштаб и старт
#
# k-средних меряет расстояния. Цена за ночь — тысячи рублей, поездок в год — единицы: без
# приведения к одному масштабу расстояние — это почти целиком цена. А ещё алгоритм спускается
# в ближайшую яму: от случайного старта зависит, в какую.

# %%
variants = {
    "как есть": raw,
    "стандартизация без логарифма": (raw - raw.mean(axis=0)) / raw.std(axis=0),
    "логарифм и стандартизация": Z,
}
fits = {name: KMeans(3, n_init=20, random_state=0).fit(X) for name, X in variants.items()}
print(f"всех в самую большую группу: угадано {np.bincount(true_type).max() / len(d):.3f}")
for name, km in fits.items():
    print(f"{name:30s}: в свой тип попало {match(km.labels_, true_type):.3f}; "
          f"размеры групп {np.sort(np.bincount(km.labels_) / len(d)).round(3)}")
price_share = raw.var(axis=0) / raw.var(axis=0).sum()
print(f"доля цены в разбросе расстояний без масштаба: {price_share[2]:.6f}")

starts = [KMeans(3, n_init=1, init="random", random_state=s).fit(Z) for s in range(200)]
sse = np.array([k.inertia_ for k in starts])
good = sse < sse.min() * 1.01
print(f"200 одиночных случайных стартов: в лучшее решение (сумма {sse.min():.0f}) пришли {good.mean():.3f}, "
      f"остальные остановились на {sse[~good].min():.0f}–{sse[~good].max():.0f}")
bad = starts[int(np.flatnonzero(~good)[0])]
print(f"неудачный старт: в свой тип попало {match(bad.labels_, true_type):.3f}, лучший: {match(starts[int(sse.argmin())].labels_, true_type):.3f}")
print(f"шанс, что хотя бы один из 10 стартов удачный: {1 - (1 - good.mean()) ** 10:.5f}")

seg = by_lead(fits["логарифм и стандартизация"].labels_, d["lead"].to_numpy())
panels = [("Рубли как есть", by_lead(fits["как есть"].labels_, d["price"].to_numpy())),
          ("Логарифм, неудачный старт", by_lead(bad.labels_, d["lead"].to_numpy())),
          ("Логарифм, лучший из 20 стартов", seg)]
fig, axes = style.figure(1, 3, size=(12, 4.1), sharex=True, sharey=True)
for ax, (name, lab) in zip(axes, panels):
    ax.scatter(d["lead"].iloc[show], d["nights"].iloc[show], s=9, alpha=0.6, lw=0, color=COLORS[lab[show]])
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xticks([1, 10, 100], ["1", "10", "100"]), ax.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlabel("глубина брони, дней")
    style.title(ax, name, f"в свой тип попало {style.pct(match(lab, true_type), 0)} клиентов")
axes[0].set_ylabel("ночей в поездке")
style.note(fig, "Цвет — номер группы k-средних, три группы, четыре признака. Скрытый тип известен только в симуляции. Данные синтетические.")
style.save(fig, IMG / "k4_scale.png")

# %% [markdown]
# Портреты сегментов лучшего решения — таблица, которую увидит маркетинг.

# %%
portrait = d.assign(seg=seg).groupby("seg")[TRAVEL].median().round(1)
portrait["доля"] = (np.bincount(seg) / len(d)).round(3)
print(portrait.to_string())
print("Состав сегментов по скрытым типам:")
print(pd.crosstab(seg, true_type, normalize="index").round(3).set_axis(TYPES, axis=1).to_string())

# %% [markdown]
# ## 4. Сколько сегментов
#
# Сумма квадратов с ростом k только падает, поэтому сама по себе число групп не выберет.
# Смотрим на три другие меры и на двух «мирах»: настоящие клиенты и **облако без сегментов** —
# те же средние, разбросы и связи признаков, но никаких типов.
#
# - **Силуэт**: насколько клиент ближе к своей группе, чем к соседней (от −1 до 1).
# - **Устойчивость**: делим две независимые выгрузки, применяем оба деления к третьей. Какая
#   доля клиентов попала в одни и те же группы?
# - **BIC смеси** (о смесях — в разделе 6): насколько хорошо модель описывает данные за вычетом
#   платы за каждый лишний параметр. Чем меньше, тем лучше.

# %%
KS = np.arange(2, 8)
cloud = one_cloud(d, 4000, seed=5)
ZC = scale(cloud[TRAVEL])


def draw(world, n, seed):
    return scale((make_travelers(n, seed) if world == "клиенты" else one_cloud(d, n, seed))[TRAVEL])


def agreement(world, k, s):
    """Две выгрузки по 1 500 клиентов → два деления → согласие на третьей."""
    with threadpool_limits(1):
        a, b, c = (draw(world, 1500, 100 + 3 * s + j) for j in range(3))
        one = KMeans(k, n_init=10, random_state=0).fit(a).predict(c)
        two = KMeans(k, n_init=10, random_state=1).fit(b).predict(c)
    return match(one, two)


def bic(X, k):
    with threadpool_limits(1):
        return GaussianMixture(k, n_init=8, init_params="k-means++", tol=1e-4, max_iter=500, random_state=0).fit(X).bic(X)


REPS = 12
worlds = {"клиенты": Z, "облако": ZC}
par = Parallel(n_jobs=JOBS)
agree = np.array(par(delayed(agreement)(w, k, s) for w in worlds for k in KS for s in range(REPS)))
agree = agree.reshape(2, len(KS), REPS).mean(axis=2)
bics = np.array(par(delayed(bic)(X, k) for X in worlds.values() for k in [1, *KS])).reshape(2, -1)
sil, inertia = np.zeros((2, len(KS))), np.zeros((2, len(KS)))
for i, X in enumerate(worlds.values()):
    for j, k in enumerate(KS):
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        sil[i, j] = silhouette_score(X, km.labels_, sample_size=2000, random_state=0)
        inertia[i, j] = km.inertia_ / len(X)
extra = 1 + 4 + 4 * 5 // 2                              # лишняя группа: доля, центр (4) и форма (10)
print(f"плата BIC за лишнюю группу: {extra} параметров × ln {len(Z)} = {extra * np.log(len(Z)):.0f}")
for i, w in enumerate(worlds):
    print(f"{w}: BIC при k = 1: {bics[i, 0]:.0f}")
    for j, k in enumerate(KS):
        print(f"  k = {k}: сумма квадратов на клиента {inertia[i, j]:.3f}, силуэт {sil[i, j]:.3f}, "
              f"устойчивость {agree[i, j]:.3f}, BIC {bics[i, j + 1]:.0f} (к k = 1: {bics[i, j + 1] - bics[i, 0]:+.0f})")
    print(f"  лучшее k по силуэту {KS[sil[i].argmax()]}, по BIC {[1, *KS][bics[i].argmin()]}")

fig, axes = style.figure(1, 3, size=(12, 4.0))
for i, (w, color) in enumerate(zip(worlds, [style.C1, style.GREY])):
    axes[0].plot(KS, sil[i], "o-", color=color, label="клиенты «Чемодана»" if i == 0 else "облако без сегментов")
    axes[1].plot(KS, agree[i], "o-", color=color)
    axes[2].plot([1, *KS], bics[i] - bics[i, 0], "o-", color=color)
axes[0].set_ylim(0, 0.5), axes[1].set_ylim(0.5, 1.01)
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
for ax in axes:
    ax.set_xlabel("число групп k")
axes[0].legend(loc="upper right")
style.title(axes[0], "Силуэт", "больше — группы обособленнее")
style.title(axes[1], "Устойчивость", "согласие делений двух выгрузок")
style.title(axes[2], "BIC смеси", "разница с одной группой; меньше — лучше")
style.note(fig, f"Устойчивость — среднее по {REPS} тройкам выгрузок по 1 500 клиентов. Данные синтетические.")
style.save(fig, IMG / "k4_choose.png")

# %% [markdown]
# ## 5. «Сегменты» в чистом шуме
#
# Просим k-средних разделить на три группы облако, в котором никаких типов нет.

# %%
segc = by_lead(KMeans(3, n_init=20, random_state=0).fit_predict(ZC), cloud["lead"].to_numpy())
pc = cloud.assign(seg=segc).groupby("seg")[TRAVEL].median().round(1)
pc["доля"] = (np.bincount(segc) / len(cloud)).round(3)
print("Портреты «сегментов» в облаке без сегментов:")
print(pc.to_string())

fig, axes = style.figure(1, 2, size=(11, 4.4), width_ratios=[1, 1.15])
ax = axes[0]
ax.scatter(cloud["lead"].iloc[show], cloud["nights"].iloc[show], s=9, alpha=0.6, lw=0, color=COLORS[segc[show]])
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xticks([1, 10, 100], ["1", "10", "100"]), ax.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
ax.minorticks_off()
ax.set_xlabel("глубина брони, дней"), ax.set_ylabel("ночей в поездке")
style.title(ax, "Облако без сегментов, k = 3", "одно распределение на всех клиентов")
ax = axes[1]
means = np.array([ZC[segc == j].mean(axis=0) for j in range(3)])
for j in range(3):
    ax.barh(np.arange(4) + (j - 1) * 0.26, means[j], height=0.23, color=COLORS[j], label=f"группа {j + 1}")
ax.set_yticks(range(4), [TRAVEL_RU[c] for c in TRAVEL])
ax.invert_yaxis()
ax.axvline(0, color=style.INK2, lw=0.8)
ax.set_xlabel("отличие от среднего клиента, в разбросах")
ax.grid(axis="y", visible=False)
ax.set_xlim(-1.35, 2.0)
ax.legend(loc="center right")
style.title(ax, "«Портреты» этих групп", "средние по группе на логарифмической шкале")
style.note(fig, "Все 4 000 точек созданы одним многомерным нормальным распределением логарифмов. Данные синтетические.")
style.save(fig, IMG / "k4_noise.png")

# %% [markdown]
# ## 6. Мягкие сегменты: смесь распределений и EM
#
# k-средних отвечает «этот клиент — отпускник», даже если тот стоит ровно на границе. Смесь
# говорит иначе: клиенты приходят из нескольких нормальных распределений, у каждого своя доля,
# центр и форма. Тогда у клиента — не номер группы, а вероятность каждого типа.
#
# EM-алгоритм похож на k-средних, но мягче. **E-шаг**: по текущим параметрам посчитать
# вероятности типов у каждого клиента (это формула Байеса из Б1). **M-шаг**: пересчитать доли,
# центры и формы, взвешивая клиентов этими вероятностями.


# %%
def log_normal(X, m, C):
    """Логарифм плотности многомерного нормального распределения."""
    L = np.linalg.cholesky(C)
    u = np.linalg.solve(L, (X - m).T)
    return -0.5 * (u ** 2).sum(axis=0) - np.log(np.diag(L)).sum() - 0.5 * X.shape[1] * np.log(2 * np.pi)


def em(X, start, steps=500, tol=1e-7):
    """Смесь нормальных распределений. start — начальные номера групп (например, от k-средних)."""
    k = start.max() + 1
    R = np.eye(k)[start]                                                 # вероятности типов у каждого клиента
    trace = []
    for _ in range(steps):
        n = R.sum(axis=0)                                                # M-шаг: доли, центры, формы
        w, m = n / len(X), (R.T @ X) / n[:, None]
        C = [((X - m[j]).T * R[:, j]) @ (X - m[j]) / n[j] for j in range(k)]
        logp = np.column_stack([np.log(w[j]) + log_normal(X, m[j], C[j]) for j in range(k)])   # E-шаг
        total = logsumexp(logp, axis=1)
        R = np.exp(logp - total[:, None])
        trace.append(total.mean())
        if len(trace) > 1 and trace[-1] - trace[-2] < tol:
            break
    return R, w, m, C, trace


R, w, m, C, trace = em(Z, seg)
soft = R.argmax(axis=1)
gm = GaussianMixture(3, n_init=8, init_params="k-means++", random_state=0, tol=1e-6, max_iter=1000).fit(Z)
print(f"EM: шагов {len(trace)}, средний логарифм правдоподобия {trace[0]:.4f} → {trace[-1]:.4f}; scikit-learn {gm.score(Z):.4f}")
print(f"в свой тип попало: k-средних {match(seg, true_type):.3f}, смесь {match(soft, true_type):.3f}")
print("доли типов: истина", (np.bincount(true_type) / len(d)).round(3), "| k-средних", (np.bincount(seg) / len(d)).round(3),
      "| смесь", w.round(3))
top = R.max(axis=1)
print(f"уверенность смеси: выше 95% у {(top > 0.95).mean():.3f} клиентов, ниже 80% у {(top < 0.8).mean():.3f}")
right = soft == true_type
for lo, hi in [(0, 0.8), (0.8, 0.95), (0.95, 1.01)]:
    q = (top >= lo) & (top < hi)
    print(f"  обещано {top[q].mean():.3f} → верный тип у {right[q].mean():.3f} (клиентов {q.sum()})")
km_wrong = seg != true_type
print(f"из ошибок k-средних смесь сомневается (ниже 95%) или исправляет: {((top < 0.95) | right)[km_wrong].mean():.3f}")

fig, axes = style.figure(1, 2, size=(11.5, 4.7), sharex=True, sharey=True)
doubt = top < 0.8
for ax, lab, name in zip(axes, [seg, soft], ["k-средних", "Смесь трёх распределений"]):
    ax.scatter(Z[show, 0], Z[show, 1], s=10, alpha=0.55, lw=0, color=COLORS[lab[show]])
    ax.set_xlabel("глубина брони, логарифм, в разбросах")
    style.title(ax, name, f"в свой тип попало {style.pct(match(lab, true_type), 0)} клиентов")
s_d = show[doubt[show]]
axes[1].scatter(Z[s_d, 0], Z[s_d, 1], s=34, facecolor="none", edgecolor=style.INK, linewidth=1.1)
for j in range(3):
    val, vec = np.linalg.eigh(C[j][:2, :2])
    axes[1].add_patch(Ellipse(m[j][:2], *(2 * 2.146 * np.sqrt(val)), angle=np.degrees(np.arctan2(vec[1, 0], vec[0, 0])),
                              fill=False, ec=style.INK, lw=1.4))
axes[0].set_ylabel("ночей в поездке, логарифм, в разбросах")
style.note(fig, "Эллипсы — 90% клиентов каждого типа по модели. Обведены клиенты, у которых ни один тип не набрал 80%. Данные синтетические.")
style.save(fig, IMG / "k4_soft.png")

# %% [markdown]
# ## 7. Кому давать скидку: сегмент против эксперимента
#
# Скидка 600 ₽ на отель, комиссия с покупки — 3 000 ₽. Провели эксперимент: 120 000 клиентов,
# случайной половине — промокод. Посмотрим на эффект по сегментам и по признаку, которого в
# сегментации не было: заходил ли клиент за последние два месяца.

# %%
FEE, PROMO = 3000, 600
centers = KMeans(3, n_init=20, random_state=0).fit(Z)
order = np.argsort(np.argsort([np.median(d["lead"][centers.labels_ == j]) for j in range(3)]))
test = promo_test(make_travelers(120_000, seed=7), seed=8)
test["seg"] = order[centers.predict(scale(test[TRAVEL]))]


def effect(g):
    a, b = g.loc[g["promo"] == 1, "buy"], g.loc[g["promo"] == 0, "buy"]
    return pd.Series({"без скидки": b.mean(), "эффект": a.mean() - b.mean(),
                      "±": 1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b)),
                      "₽ на клиента": (FEE - PROMO) * a.mean() - FEE * b.mean(), "клиентов": len(g)})


by_seg = pd.DataFrame({j: effect(g) for j, g in test.groupby("seg")}).T
by_sleep = pd.DataFrame({j: effect(g) for j, g in test.groupby("sleeping")}).T
print("Все:", effect(test).round(4).to_dict())
print("По сегментам:"), print(by_seg.round(4).to_string())
print("Заходил недавно (0) или спит (1):"), print(by_sleep.round(4).to_string())
print("Доля спящих по сегментам:", test.groupby("seg")["sleeping"].mean().round(3).to_dict())

future = promo_test(make_travelers(200_000, seed=17), seed=18)            # новые клиенты, вероятности известны
future["seg"] = order[centers.predict(scale(future[TRAVEL]))]
gain = (FEE - PROMO) * future["p1"] - FEE * future["p0"]
rules = {
    "никому": np.zeros(len(future), bool),
    "всем": np.ones(len(future), bool),
    "сегментам, где эксперимент показал плюс": future["seg"].map(by_seg["₽ на клиента"] > 0).to_numpy(),
    "сегменту, который покупает чаще всех": (future["seg"] == by_seg["без скидки"].idxmax()).to_numpy(),
    "спящим": (future["sleeping"] == 1).to_numpy(),
}
both = test.groupby(["seg", "sleeping"]).apply(lambda g: effect(g)["₽ на клиента"], include_groups=False)
print("₽ на клиента по сегменту и сну:"), print(both.round(1).unstack().to_string())
rules["по сегменту и сну вместе"] = np.array([both[(a, b)] > 0 for a, b in zip(future["seg"], future["sleeping"])])
for name, r_ in rules.items():
    print(f"{name:42s}: скидка у {r_.mean():.3f} клиентов, прибыль {1000 * (gain * r_).mean():8.0f} ₽ на 1 000 клиентов")

fig, axes = style.figure(1, 2, size=(11, 4.2), sharey=True)
names = ["короткие\nближние", "средние", "длинные\nдальние"]
for ax, tab, lab in zip(axes, [by_seg, by_sleep], [names, ["заходил\nнедавно", "спит больше\nдвух месяцев"]]):
    x = np.arange(len(tab))
    ax.bar(x - 0.19, 100 * tab["без скидки"], width=0.34, color=style.GREY, label="покупают без скидки, %")
    ax.bar(x + 0.19, 100 * tab["эффект"], width=0.34, color=style.C1, label="скидка добавляет, п.п.")
    ax.errorbar(x + 0.19, 100 * tab["эффект"], yerr=100 * tab["±"], fmt="none", ecolor=style.INK, lw=1.3, capsize=3)
    for i in x:
        style.label(ax, i - 0.19, 100 * tab["без скидки"].iloc[i] + 0.6, style.fmt(100 * tab["без скидки"].iloc[i], 1), ha="center", va="bottom")
        style.label(ax, i + 0.19, 100 * (tab["эффект"] + tab["±"]).iloc[i] + 0.6, style.fmt(100 * tab["эффект"].iloc[i], 1), ha="center", va="bottom")
    ax.set_xticks(x, lab)
    ax.grid(axis="x", visible=False)
axes[0].set_ylim(0, 29)
axes[0].set_ylabel("доля купивших отель, %")
axes[0].legend(loc="upper right")
style.title(axes[0], "По сегментам", "сегменты k-средних из раздела 3")
style.title(axes[1], "По давности захода", "этого признака в сегментации не было")
style.note(fig, "Эксперимент: 120 000 клиентов, случайной половине — промокод. Чёрточки — 95% интервал. Данные синтетические.")
style.save(fig, IMG / "k4_effect.png")

# %% [markdown]
# ## Задания
#
# 1. Уберите логарифм, оставьте стандартизацию (`variants` в разделе 3) и посмотрите на портреты
#    групп. Кого k-средних поделил, а кого смешал? Почему?
# 2. Сделайте отпускников большинством, разным внутри себя: в `lib/clients.py` поставьте доли
#    0,16, 0,22 и 0,62 и последнюю строку разбросов 0,80, 0,45, 0,50, 0,45. Как изменится доля
#    угаданных у k-средних и у смеси? Что сделал k-средних с большой группой?
# 3. Добавьте к четырём признакам десять столбцов чистого шума (`rng.normal`) и повторите
#    k-средних. Сколько клиентов попадёт в свой тип? А если шумовых столбцов шестьдесят?
# 4. Обучите смесь на 300 клиентах вместо 4 000 и выберите число групп по BIC. Повторите на
#    десяти разных выгрузках. Как часто BIC находит три типа?
