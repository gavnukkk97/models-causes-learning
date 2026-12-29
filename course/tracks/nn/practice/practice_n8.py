"""Практика Н8. Как обучаются модели: выборки, кривые обучения, переобучение, утечки.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n8.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н8. Как обучаются модели
#
# В Н7 сеть угадывала тип поездки — деловая, выходные или отпуск — по глубине бронирования
# и числу ночей, и у нас было 3000 размеченных броней. В жизни тип поездки «Чемодан» знает
# только из анкеты после поездки: ответили 1200 клиентов. Коллега выгрузил по этим броням
# все поля, обучил большую сеть и докладывает: «точность 100%». Можно ли этому верить?
#
# В этой практике мы:
# 1. разделим анкеты на обучающую, валидационную и тестовую выборки;
# 2. посмотрим на кривые обучения и увидим, как сеть начинает запоминать шум;
# 3. сравним сети разной ширины и разное число эпох — недообучение и переобучение;
# 4. добавим раннюю остановку и L2-регуляризацию;
# 5. разложим ошибку на шум, систематический промах и разброс;
# 6. подберём ширину и силу L2 по валидации на небольшой сетке;
# 7. найдём утечки, которые завышают качество, и посмотрим, насколько;
# 8. один раз оценим выбранную модель на тесте.
#
# Данные синтетические, поэтому у нас есть роскошь, которой нет в жизни: 20 000 новых броней
# из того же механизма. На них мы проверяем, какая оценка качества была честной.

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
IMG = ROOT / "course" / "tracks" / "nn" / "images"

import numpy as np
from scipy import stats

from lib import style
from lib.nn import Adam, Dense, ReLU, Sequential, batches, softmax_ce

style.setup()

# %% [markdown]
# ## 1. Данные: анкеты после поездки
#
# Механизм типа поездки и двух полезных признаков — тот же, что в Н7: деловые поездки
# бронируют за пару дней на 1–3 ночи, выходные — за две-три недели, отпуск — либо за
# два-три месяца, либо «горящий», но надолго. К ним добавлены поля, которые бывают в
# реальной выгрузке:
#
# - **10 посторонних полей** (минута бронирования, последние цифры номера заказа и т. п.):
#   в симуляции это чистый шум, с типом поездки они не связаны — но модель этого не знает;
# - **отель** — один из 1000; в симуляции тип поездки от отеля не зависит;
# - **«запросил закрывающие документы»** — деловые клиенты просят документы для бухгалтерии
#   (в 90% случаев), остальные — редко (5%). Но просят их **после** поездки: в момент брони,
#   когда модель должна выбрать допродажу, этого поля ещё нет.

# %%
CLASSES = ["деловая", "выходные", "отпуск"]
PRIOR = np.array([0.30, 0.30, 0.40])
P_LAST = 0.45                       # доля «горящих» отпусков среди отпусков
NIGHTS = np.arange(1, 22)
N_JUNK = 10                         # посторонних полей в выгрузке
N_HOTELS = 1000


def nights_pmf(kind):
    k = NIGHTS
    p = {
        "biz": stats.poisson.pmf(k - 1, 1.3),
        "wkd": np.select([k == 1, k == 2, k == 3], [0.2, 0.5, 0.3], 0.0),
        "plan": stats.poisson.pmf(k - 2, 2.0),
        "last": stats.poisson.pmf(k - 5, 3.0),
    }[kind]
    return p / p.sum()


# компоненты: (класс, вес внутри класса, медиана глубины в днях, разброс логарифма, ночи) — как в Н7
COMP = [(0, 1.0, 3.0, 0.60, "biz"), (1, 1.0, 16.0, 0.45, "wkd"),
        (2, 1 - P_LAST, 80.0, 0.35, "plan"), (2, P_LAST, 5.0, 0.60, "last")]


def sample(n, seed):
    """n броней: словарь полей и тип поездки y."""
    r = np.random.default_rng(seed)
    y = r.choice(3, size=n, p=PRIOR)
    comp = np.where(y == 0, 0, np.where(y == 1, 1, np.where(r.random(n) < P_LAST, 3, 2)))
    depth, nights = np.empty(n), np.empty(n, dtype=int)
    for j, (_, _, med, sd, kind) in enumerate(COMP):
        m = comp == j
        depth[m] = np.exp(r.normal(np.log(med), sd, m.sum()))
        nights[m] = r.choice(NIGHTS, size=m.sum(), p=nights_pmf(kind))
    return {
        "log_depth": np.log(np.clip(depth, 0.5, 365)),
        "nights": nights.astype(float),
        "junk": r.normal(size=(n, N_JUNK)),                     # посторонние поля: шум
        "hotel": r.integers(0, N_HOTELS, n),                    # отель: с типом не связан
        "docs": (r.random(n) < np.where(y == 0, 0.90, 0.05)).astype(float),   # после поездки!
    }, y


def posterior(log_depth, nights):
    """Истинные вероятности типов по двум полезным полям — потолок качества."""
    like = np.zeros((len(log_depth), 3))
    for cl, w, med, sd, kind in COMP:
        like[:, cl] += w * stats.norm.pdf(log_depth, np.log(med), sd) * nights_pmf(kind)[np.clip(nights.astype(int), 1, 21) - 1]
    post = like * PRIOR
    return post / post.sum(axis=1, keepdims=True)


survey, y_all = sample(1200, seed=8)                  # анкеты: тип поездки известен
new, y_new = sample(20_000, seed=9)                   # новые брони: «будущее», есть только в симуляции
new["docs"][:] = 0.0                                  # в момент брони документы ещё никто не запрашивал

post_new = posterior(new["log_depth"], new["nights"])
ACC_CEIL = float((post_new.argmax(1) == y_new).mean())
CE_CEIL = float(-np.mean(np.log(post_new[np.arange(len(y_new)), y_new])))
print(f"Анкет: {len(y_all)}; доли типов: " + ", ".join(f"{c} {v:.0%}" for c, v in zip(CLASSES, np.bincount(y_all) / len(y_all))))
print(f"Потолок на новых бронях (истинные вероятности): точность {ACC_CEIL:.3f}, кросс-энтропия {CE_CEIL:.3f}")
print(f"«Всегда отпуск» на новых бронях: точность {(y_new == 2).mean():.3f}")

# %% [markdown]
# ### Разбиение: обучающая, валидационная, тестовая
#
# Перемешиваем анкеты и делим 600 / 300 / 300. **Обучающая** выборка — чтобы подбирать веса,
# **валидационная** — чтобы выбирать настройки (ширину сети, число эпох, силу L2),
# **тестовая** — запечатанный конверт: открываем один раз в самом конце.
#
# Стандартизация (Н4) — по **обучающей** части: среднее и разброс валидации и теста модель
# знать не должна, ведь у новых клиентов их тоже никто заранее не знает.

# %%
perm = np.random.default_rng(0).permutation(len(y_all))
TR, VA, TE = perm[:600], perm[600:900], perm[900:]
print(f"Обучение {len(TR)}, валидация {len(VA)}, тест {len(TE)}")


def raw_features(d, docs=False, hotel_share=None):
    cols = [d["log_depth"], d["nights"], d["junk"]]
    if docs:
        cols.append(d["docs"])
    if hotel_share is not None:
        cols.append(hotel_share)
    return np.column_stack(cols)


F_all, F_new = raw_features(survey), raw_features(new)
MU, SD = F_all[TR].mean(axis=0), F_all[TR].std(axis=0)
X = (F_all - MU) / SD                  # все анкеты, нормированные по обучающей части
X_new = (F_new - MU) / SD
X_tr, y_tr, X_va, y_va, X_te, y_te = X[TR], y_all[TR], X[VA], y_all[VA], X[TE], y_all[TE]
print(f"Признаков: {X.shape[1]} (глубина, ночи и {N_JUNK} посторонних полей)")

# %% [markdown]
# ## 2. Обучение с записью кривых
#
# Сеть — как в Н7: два блока «плотный слой + ReLU» одинаковой ширины и выходной слой на три
# класса; Adam, пакеты по 64. После каждой эпохи записываем кросс-энтропию на обучении и на
# валидации — это и есть **кривые обучения**. Заодно запоминаем веса в эпоху с лучшей
# валидацией: пригодится для ранней остановки.
#
# **L2-регуляризация** добавляет к потерям штраф λ/2 · (сумма квадратов весов). Его градиент —
# λ · W, поэтому в коде это одна строка: прибавить λ · W к градиенту весов перед шагом
# оптимизатора. Смещения не штрафуем.

# %%
EPOCHS, BATCH, LR = 200, 64, 0.003


def lam_str(lam):
    """Сила L2 по-русски: 0; 0,001; 0,01; 0,1."""
    return "0" if lam == 0 else style.fmt(lam, 3).rstrip("0")


def make_net(width, n_in, seed, depth=2):
    rng = np.random.default_rng(seed)
    layers, n = [], n_in
    for _ in range(depth):
        layers += [Dense(n, width, rng), ReLU()]
        n = width
    layers.append(Dense(n, 3, rng))
    return Sequential(*layers)


class WithL2:
    """Оборачивает оптимизатор: к градиенту весов добавляется λ·W — градиент штрафа λ/2·‖W‖²."""

    def __init__(self, opt, lam):
        self.opt, self.lam = opt, lam

    def step(self, params):
        if self.lam:
            for p, g in params:
                g["W"] = g["W"] + self.lam * p["W"]
        self.opt.step(params)


def dense_layers(net):
    return [layer for layer in net.layers if isinstance(layer, Dense)]


def snapshot(net):
    return [{k: v.copy() for k, v in layer.p.items()} for layer in dense_layers(net)]


def restore(net, snap):
    for layer, p in zip(dense_layers(net), snap):
        for k in p:
            layer.p[k][...] = p[k]


def score(net, X_, y_):
    """Кросс-энтропия и точность."""
    out = net.forward(X_)
    return softmax_ce(out, y_)[0], float((out.argmax(axis=1) == y_).mean())


def train(width, lam=0.0, epochs=EPOCHS, seed=0, depth=2, data=None):
    """Обучение с кривыми. data = (X_tr, y_tr, X_va, y_va); по умолчанию — честные признаки."""
    Xt, yt, Xv, yv = data if data is not None else (X_tr, y_tr, X_va, y_va)
    net = make_net(width, Xt.shape[1], seed, depth)
    opt = WithL2(Adam(LR), lam)
    rng = np.random.default_rng(seed + 1000)
    hist = {"train": [], "val": [], "acc_train": [], "acc_val": []}
    best_val, best_epoch, best_snap = np.inf, 0, None
    for epoch in range(1, epochs + 1):
        for b in batches(len(Xt), BATCH, rng):
            _, g = softmax_ce(net.forward(Xt[b]), yt[b])
            net.backward(g)
            opt.step(net.params())
        ce_t, acc_t = score(net, Xt, yt)
        ce_v, acc_v = score(net, Xv, yv)
        for k, v in zip(hist, (ce_t, ce_v, acc_t, acc_v)):
            hist[k].append(v)
        if ce_v < best_val:
            best_val, best_epoch, best_snap = ce_v, epoch, snapshot(net)
    final_snap = snapshot(net)
    return {"net": net, "hist": {k: np.array(v) for k, v in hist.items()}, "best_epoch": best_epoch,
            "best_snap": best_snap, "final_snap": final_snap, "width": width, "lam": lam}


def at(run, which, X_, y_):
    """Качество сети из прогона в эпоху which: «final» (последняя) или «best» (лучшая валидация)."""
    restore(run["net"], run[which + "_snap"])
    return score(run["net"], X_, y_)


# %% [markdown]
# ## 3. Ошибка на обучении врёт
#
# Обучим сеть пошире — два блока по 64 нейрона, 200 эпох — и сравним качество на обучающих
# анкетах, на валидации и на 20 000 новых бронях.

# %%
big = train(64)
for name, (X_, y_) in {"обучение": (X_tr, y_tr), "валидация": (X_va, y_va), "новые брони": (X_new, y_new)}.items():
    ce, acc = at(big, "final", X_, y_)
    print(f"Сеть 64 × 64, эпоха {EPOCHS}, {name:11s}: кросс-энтропия {ce:.3f}, точность {acc:.3f}")
print(f"Параметров: {sum(p[k].size for p in (l.p for l in dense_layers(big['net'])) for k in p)}")

# %% [markdown]
# ## 4. Кривые обучения: недообучение и переобучение
#
# Три сети: линейный классификатор (без скрытых блоков), узкая сеть 4 × 4 и широкая 64 × 64.

# %%
lin = train(0, depth=0)
small = train(4)
curves = [("линейный классификатор", lin), ("сеть 4 × 4", small), ("сеть 64 × 64", big)]
for name, run in curves:
    h = run["hist"]
    b = run["best_epoch"]
    print(f"{name:24s}: обучение {h['train'][-1]:.3f}, валидация в конце {h['val'][-1]:.3f}; "
          f"лучшая валидация {h['val'][b - 1]:.3f} на эпохе {b}")

ep = np.arange(1, EPOCHS + 1)
fig, axes = style.figure(1, 3, size=(12, 4.2), sharey=True)
for ax, (name, run) in zip(axes, curves):
    h, b = run["hist"], run["best_epoch"]
    ax.plot(ep, h["train"], color=style.C1)
    ax.plot(ep, h["val"], color=style.C2)
    ax.axhline(CE_CEIL, color=style.TRUTH, ls=":", lw=1)
    ax.plot([b], [h["val"][b - 1]], "o", color=style.C2, ms=6)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3)
    ax.set_xlabel("эпоха")
    ax.set_title(name, fontsize=11, loc="left")
    style.label(ax, EPOCHS, h["train"][-1] * 0.8, "обучение", ha="right", va="top")
    style.label(ax, EPOCHS, h["val"][-1] * 1.2, "валидация", ha="right", va="bottom")
axes[0].set_ylabel("кросс-энтропия (логарифмическая шкала)")
style.label(axes[0], 3, CE_CEIL * 0.85, "потолок", va="top", color=style.INK2)
fig.suptitle("Кривые обучения трёх моделей на одних и тех же анкетах", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "600 анкет для обучения, 300 для валидации; Adam, шаг 0,003, пакеты по 64. Точка — эпоха с лучшей "
                "валидацией. Пунктир — потолок по истинным вероятностям. Данные синтетические.")
style.save(fig, IMG / "n8_curves.png")

# %% [markdown]
# ## 5. Ширина сети и число эпох
#
# Обучаем сети ширины от 2 до 64 и для каждой смотрим три числа: потери на обучении в конце,
# на валидации в конце и на валидации в лучшую эпоху. Последнее — то, что дала бы ранняя
# остановка.

# %%
WIDTHS = [2, 4, 8, 16, 32, 64]
runs = {w: (big if w == 64 else small if w == 4 else train(w)) for w in WIDTHS}
rows = []
for w in WIDTHS:
    r_ = runs[w]
    h, b = r_["hist"], r_["best_epoch"]
    ce_new_final, acc_new_final = at(r_, "final", X_new, y_new)
    ce_new_best, acc_new_best = at(r_, "best", X_new, y_new)
    rows.append((w, h["train"][-1], h["val"][-1], h["val"][b - 1], b, acc_new_final, acc_new_best))
    print(f"ширина {w:3d}: обучение {h['train'][-1]:.4f} | валидация в конце {h['val'][-1]:.3f}, "
          f"лучшая {h['val'][b - 1]:.3f} (эпоха {b:3d}) | новые брони в конце: CE {ce_new_final:.3f}, "
          f"точность {acc_new_final:.3f}; в лучшую эпоху: CE {ce_new_best:.3f}, точность {acc_new_best:.3f}")
rows = np.array(rows)

fig, ax = style.figure(size=(9, 4.6))
ax.plot(rows[:, 0], rows[:, 1], "o-", color=style.C1, ms=5)
ax.plot(rows[:, 0], rows[:, 2], "o-", color=style.C2, ms=5)
ax.plot(rows[:, 0], rows[:, 3], "o-", color=style.C3, ms=5)
ax.axhline(CE_CEIL, color=style.TRUTH, ls=":", lw=1)
ax.set_xscale("log", base=2)
ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
ax.set_yscale("log")
ax.set_xlim(1.6, 120)
style.label(ax, 70, rows[-1, 1], "обучение,\nэпоха 200")
style.label(ax, 70, rows[-1, 2], "валидация,\nэпоха 200")
style.label(ax, 70, rows[-1, 3], "валидация в лучшую\nэпоху (ранняя остановка)")
style.label(ax, 1.7, CE_CEIL * 0.85, "потолок", va="top", color=style.INK2)
ax.set_xlabel("нейронов в каждом из двух скрытых слоёв")
ax.set_ylabel("кросс-энтропия (логарифмическая шкала)")
style.title(ax, "Потери на обучении и валидации в зависимости от ширины сети",
            "600 анкет для обучения, 300 для валидации; 200 эпох Adam")
style.note(fig, "Данные синтетические.")
style.save(fig, IMG / "n8_capacity.png")

# %% [markdown]
# ## 6. Ранняя остановка и L2
#
# **Ранняя остановка**: следим за валидацией и останавливаемся, когда она не улучшалась
# `patience` эпох подряд; веса берём из лучшей эпохи. **L2** штрафует большие веса — сеть
# не может «вывернуться» под каждую обучающую анкету.

# %%
PATIENCE = 20
for w in (8, 64):
    v = runs[w]["hist"]["val"]
    best_so_far = np.minimum.accumulate(v)
    stale = 0
    for e in range(1, len(v)):
        stale = 0 if v[e] < best_so_far[e - 1] else stale + 1
        if stale >= PATIENCE:
            break
    print(f"ширина {w}: с терпением {PATIENCE} эпох обучение остановилось бы на эпохе {e + 1}, "
          f"лучшая эпоха {runs[w]['best_epoch']}")

LAMS = [0.0, 0.001, 0.01, 0.1]
reg = {(64, 0.0): big}
for lam in LAMS[1:]:
    reg[(64, lam)] = train(64, lam=lam)
for lam in LAMS:
    r_ = reg[(64, lam)]
    h, b = r_["hist"], r_["best_epoch"]
    ce_f, acc_f = at(r_, "final", X_new, y_new)
    print(f"64 × 64, λ = {lam:<6}: обучение {h['train'][-1]:.3f}, валидация в конце {h['val'][-1]:.3f}, "
          f"лучшая {h['val'][b - 1]:.3f} (эпоха {b}); новые брони в конце: CE {ce_f:.3f}, точность {acc_f:.3f}")

fig, axes = style.figure(1, 3, size=(12, 4.0), sharey=True)
for ax, lam in zip(axes, [0.0, 0.01, 0.1]):
    h, b = reg[(64, lam)]["hist"], reg[(64, lam)]["best_epoch"]
    ax.plot(ep, h["train"], color=style.C1)
    ax.plot(ep, h["val"], color=style.C2)
    ax.plot([b], [h["val"][b - 1]], "o", color=style.C2, ms=6)
    ax.axhline(CE_CEIL, color=style.TRUTH, ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3)
    ax.set_xlabel("эпоха")
    ax.set_title(f"λ = {lam_str(lam)}" + (" (без L2)" if not lam else ""), fontsize=11, loc="left")
    style.label(ax, EPOCHS, h["train"][-1] * 0.8, "обучение", ha="right", va="top")
    style.label(ax, EPOCHS, h["val"][-1] * 1.2, "валидация", ha="right", va="bottom")
axes[0].set_ylabel("кросс-энтропия (логарифмическая шкала)")
fig.suptitle("Сеть 64 × 64 с L2-регуляризацией разной силы", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Точка — эпоха с лучшей валидацией (там остановила бы ранняя остановка). Пунктир — потолок. Данные синтетические.")
style.save(fig, IMG / "n8_regularization.png")

# %% [markdown]
# ## 7. Из чего складывается ошибка
#
# Почему L2 помогает, а слишком сильный L2 — вредит? Представим, что анкеты собрали не один
# раз, а десять: каждый раз 600 других клиентов. Обучим на каждом наборе такую же сеть и для
# каждой новой брони посмотрим на десять её прогнозов. Ошибка раскладывается на три части:
#
# - **шум** — даже истинная вероятность не угадывает исход каждой брони;
# - **систематический промах** — насколько средний из десяти прогнозов далёк от истины;
# - **разброс** — насколько прогнозы скачут от набора к набору.
#
# Меряем средним квадратом разницы между обещанной вероятностью и исходом (0 или 1), сложенным
# по трём классам: для него три части складываются ровно в сумму. Считаем в четырёх процессах.

# %%
from joblib import Parallel, delayed

N_SETS, N_EVAL = 10, 4000


def refit(lam, s):
    """Прогнозы сети 64 × 64, обученной на s-м наборе анкет, для первых N_EVAL новых броней."""
    d, y = sample(900, seed=5000 + s)
    F = raw_features(d)
    mu, sd = F[:600].mean(axis=0), F[:600].std(axis=0)
    Xs, Xn = (F - mu) / sd, (F_new[:N_EVAL] - mu) / sd
    run = train(64, lam=lam, seed=s, data=(Xs[:600], y[:600], Xs[600:], y[600:]))
    out = run["net"].forward(Xn)
    e = np.exp(out - out.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


P = post_new[:N_EVAL]                                              # истинные вероятности
Y = np.eye(3)[y_new[:N_EVAL]]                                      # что случилось
jobs = [(lam, s) for lam in LAMS for s in range(N_SETS)]
fits = np.stack(Parallel(n_jobs=4)(delayed(refit)(lam, s) for lam, s in jobs)).reshape(len(LAMS), N_SETS, N_EVAL, 3)

noise = float((P * (1 - P)).sum(axis=1).mean())
parts = []
for lam, Q in zip(LAMS, fits):
    var = float(Q.var(axis=0, ddof=1).sum(axis=1).mean())
    miss = float(((Q.mean(axis=0) - P) ** 2).sum(axis=1).mean()) - var / N_SETS   # поправка на конечное число наборов
    fact = float(((Q - Y) ** 2).sum(axis=2).mean())
    parts.append((noise, miss, var))
    print(f"λ = {lam:<6}: шум {noise:.3f} + систематический промах {miss:.3f} + разброс {var:.3f} = {noise + miss + var:.3f}; "
          f"ошибка по фактическим исходам {fact:.3f}")
parts = np.array(parts)

fig, ax = style.figure(size=(9, 4.4))
xx, bottom = np.arange(len(LAMS)), np.zeros(len(LAMS))
for k, (name, color) in enumerate([("шум", style.GREY), ("систематический промах", style.C2), ("разброс", style.C1)]):
    ax.bar(xx, parts[:, k], bottom=bottom, width=0.56, color=color, edgecolor="white", linewidth=1.5, label=name)
    for x_, v, b in zip(xx, parts[:, k], bottom):
        if v > 0.012:
            style.label(ax, x_, b + v / 2, style.fmt(v, 3), color=style.INK if k == 0 else "white", ha="center", va="center")
    bottom += parts[:, k]
for x_, t in zip(xx, bottom):
    style.label(ax, x_, t + 0.004, style.fmt(t, 3), ha="center", va="bottom", weight="bold")
ax.set_xticks(xx, [f"λ = {lam_str(lam)}" + (" (без L2)" if not lam else "") for lam in LAMS])
ax.set_ylim(0, bottom.max() * 1.32)
ax.set_ylabel("ошибка вероятностей")
ax.legend(loc="upper center", ncol=3, frameon=False, reverse=False)
style.title(ax, "Из чего складывается ошибка сети 64 × 64 на новых бронях",
            f"{N_SETS} независимых наборов по 600 анкет, 200 эпох, без ранней остановки")
style.note(fig, "Ошибка — средний квадрат разницы между вероятностью и исходом, сумма по трём классам. Данные синтетические.")
style.save(fig, IMG / "n8_parts.png")

# %% [markdown]
# ## 8. Подбор гиперпараметров по валидации
#
# Небольшая сетка: ширина × сила L2; число эпох для каждой клетки выбирает ранняя остановка.
# Победитель — клетка с наименьшей кросс-энтропией на валидации. Тест не трогаем.

# %%
GRID_W = [4, 16, 64]
grid = {}
for w in GRID_W:
    for lam in LAMS:
        if (w, lam) in reg:
            grid[(w, lam)] = reg[(w, lam)]
        elif lam == 0.0:
            grid[(w, lam)] = runs[w]
        else:
            grid[(w, lam)] = train(w, lam=lam)
val_ce = np.array([[grid[(w, lam)]["hist"]["val"][grid[(w, lam)]["best_epoch"] - 1] for w in GRID_W] for lam in LAMS])
best_ep = np.array([[grid[(w, lam)]["best_epoch"] for w in GRID_W] for lam in LAMS])
new_ce = np.array([[at(grid[(w, lam)], "best", X_new, y_new)[0] for w in GRID_W] for lam in LAMS])
i, j = np.unravel_index(val_ce.argmin(), val_ce.shape)
W_BEST, L_BEST = GRID_W[j], LAMS[i]
winner = grid[(W_BEST, L_BEST)]
print("Кросс-энтропия на валидации в лучшую эпоху (строки — λ, столбцы — ширина):")
for lam, row, er, nr in zip(LAMS, val_ce, best_ep, new_ce):
    print(f"  λ = {lam:<6}: " + "  ".join(f"{v:.3f} (эп. {e:3d}; новые {n:.3f})" for v, e, n in zip(row, er, nr)))
ce_w_val, acc_w_val = at(winner, "best", X_va, y_va)
ce_w_new, acc_w_new = at(winner, "best", X_new, y_new)
print(f"Победитель: ширина {W_BEST}, λ = {L_BEST}, эпоха {winner['best_epoch']}; "
      f"валидация CE {ce_w_val:.3f}, точность {acc_w_val:.3f}")
print(f"Он же на новых бронях: CE {ce_w_new:.3f}, точность {acc_w_new:.3f}")
k_true = np.unravel_index(new_ce.argmin(), new_ce.shape)
print(f"Лучшая клетка по новым броням (знаем только в симуляции): ширина {GRID_W[k_true[1]]}, λ = {LAMS[k_true[0]]}, "
      f"CE {new_ce.min():.3f}")

fig, ax = style.figure(size=(8, 4.4))
im = ax.imshow(val_ce, cmap=style.SEQ.reversed(), aspect="auto")
ax.grid(False)
for a in range(len(LAMS)):
    for c in range(len(GRID_W)):
        dark = (val_ce[a, c] - val_ce.min()) / (val_ce.max() - val_ce.min()) < 0.6
        ax.text(c, a, f"{style.fmt(val_ce[a, c], 3)}\nэпоха {best_ep[a, c]}", ha="center", va="center", fontsize=9.5,
                color="white" if dark else style.INK, weight="bold" if (a, c) == (i, j) else "normal")
ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=style.C2, lw=2.5))
ax.set_xticks(range(len(GRID_W)), [f"{w} × {w}" for w in GRID_W])
ax.set_yticks(range(len(LAMS)), [lam_str(l) for l in LAMS])
ax.set_xlabel("ширина сети (два скрытых слоя)")
ax.set_ylabel("сила L2, λ")
style.title(ax, "Кросс-энтропия на валидации в лучшую эпоху",
            "сетка 3 × 4; эпоху выбирает ранняя остановка; рамка — победитель")
style.note(fig, "Чем темнее клетка, тем лучше. 300 анкет валидации. Данные синтетические.")
style.save(fig, IMG / "n8_grid.png")

# %% [markdown]
# ## 9. Утечки
#
# Утечка — информация, которой у модели не будет в момент прогноза, но которая попала в
# обучение или в оценку. Сравним честную модель (победителя) с тремя вариантами, обученными
# с теми же настройками:
#
# 1. **поле из будущего** — «запросил закрывающие документы»;
# 2. **доля типов поездок по отелю**, посчитанная по всем 1200 анкетам до разбиения —
#    в неё входит и тип поездки самой анкеты;
# 3. **нормировка по всем анкетам** до разбиения вместо обучающей части.
#
# «Валидация» — что увидел бы аналитик; «новые брони» — что будет на деле, в момент брони.

# %%
def hotel_share(hotels_rows, hotels_src, y_src):
    """Доля каждого типа поездки среди анкет того же отеля (по источнику src)."""
    counts = np.zeros((N_HOTELS, 3))
    np.add.at(counts, (hotels_src, y_src), 1)
    n = counts.sum(axis=1, keepdims=True)
    share = np.where(n > 0, counts / np.maximum(n, 1), PRIOR)
    return share[hotels_rows]


def variant(F_s, F_n, norm_rows):
    mu, sd = F_s[norm_rows].mean(axis=0), F_s[norm_rows].std(axis=0)
    Xs, Xn = (F_s - mu) / sd, (F_n - mu) / sd
    run = train(W_BEST, lam=L_BEST, data=(Xs[TR], y_tr, Xs[VA], y_va))
    return at(run, "best", Xs[VA], y_va), at(run, "best", Xn, y_new), biz_recall(run["net"], Xn)


def biz_recall(net, X_):
    """Доля деловых поездок среди новых броней, которые модель узнаёт."""
    return float((net.forward(X_).argmax(axis=1)[y_new == 0] == 0).mean())


hs_all = hotel_share(survey["hotel"], survey["hotel"], y_all)          # по всем анкетам — утечка
hs_new = hotel_share(new["hotel"], survey["hotel"], y_all)             # новым броням — по анкетам
leaks = {
    "честная модель": ((ce_w_val, acc_w_val), (ce_w_new, acc_w_new), biz_recall(winner["net"], X_new)),
    "+ поле из будущего": variant(raw_features(survey, docs=True), raw_features(new, docs=True), TR),
    "+ доля типов по отелю,\nпосчитанная до разбиения": variant(raw_features(survey, hotel_share=hs_all),
                                                              raw_features(new, hotel_share=hs_new), TR),
    "нормировка по всем\nанкетам до разбиения": variant(F_all, F_new, np.arange(len(y_all))),
}
for name, ((cv, av), (cn, an), br) in leaks.items():
    print(f"{name.replace(chr(10), ' '):48s}: валидация точность {av:.3f} (CE {cv:.3f}) | "
          f"новые брони точность {an:.3f} (CE {cn:.3f}), деловых узнаёт {br:.3f}")
seen = np.isin(new["hotel"], survey["hotel"])
print(f"Новых броней в отелях, где есть анкеты: {seen.mean():.3f}; "
      f"анкет в отелях с единственной анкетой: {(np.bincount(survey['hotel'], minlength=N_HOTELS)[survey['hotel']] == 1).mean():.3f}")

fig, ax = style.figure(size=(9, 4.6))
names = list(leaks)
yy = np.arange(len(names))[::-1]
va_acc = [leaks[n][0][1] for n in names]
nw_acc = [leaks[n][1][1] for n in names]
ax.barh(yy + 0.19, va_acc, height=0.36, color=style.C1)
ax.barh(yy - 0.19, nw_acc, height=0.36, color=style.C2)
for y_, a, b in zip(yy, va_acc, nw_acc):
    style.label(ax, a - 0.012, y_ + 0.19, style.pct(a, 1), color="white", ha="right", weight="bold")
    style.label(ax, b - 0.012, y_ - 0.19, style.pct(b, 1), color="white", ha="right", weight="bold")
ax.axvline(ACC_CEIL, color=style.TRUTH, ls=":", lw=1)
style.label(ax, ACC_CEIL - 0.004, len(names) - 0.45, f"потолок {style.pct(ACC_CEIL, 1)}", ha="right", color=style.INK2)
ax.set_yticks(yy, names)
ax.set_xlim(0, 1.1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("точность")
style.label(ax, 0.015, yy[0] + 0.19, "на валидации — видит аналитик", color="white", weight="bold")
style.label(ax, 0.015, yy[0] - 0.19, "на новых бронях — будет на деле", color="white", weight="bold")
style.title(ax, "Точность на валидации и на новых бронях: честная модель и три утечки",
            f"одни и те же настройки: ширина {W_BEST}, λ = {lam_str(L_BEST)}, ранняя остановка")
style.note(fig, "Новые брони — 20 000 бронирований в момент брони (документов ещё нет); есть только в симуляции. Данные синтетические.")
style.save(fig, IMG / "n8_leak.png")

# %% [markdown]
# ## 10. Финальная оценка на тесте — один раз
#
# Модель выбрана, утечки убраны. Открываем тестовый конверт — один раз — и отдаём это число
# заказчику вместе с погрешностью. Больше по тесту ничего не выбираем.

# %%
ce_test, acc_test = at(winner, "best", X_te, y_te)
half = 1.96 * np.sqrt(acc_test * (1 - acc_test) / len(TE))
print(f"Тест ({len(TE)} анкет): кросс-энтропия {ce_test:.3f}, точность {acc_test:.3f} ± {half:.3f}")
print(f"Для сравнения: валидация {acc_w_val:.3f}, новые брони {acc_w_new:.3f}, потолок {ACC_CEIL:.3f}")

# Что было бы, если выбирать настройки по тесту: тест перестаёт быть честным
test_ce = np.array([[at(grid[(w, lam)], "best", X_te, y_te)[0] for w in GRID_W] for lam in LAMS])
a_, c_ = np.unravel_index(test_ce.argmin(), test_ce.shape)
print(f"Выбор по тесту: ширина {GRID_W[c_]}, λ = {LAMS[a_]}; тест обещает CE {test_ce.min():.3f}, "
      f"на новых бронях {new_ce[a_, c_]:.3f}")

# %% [markdown]
# ## 11. Как это во фреймворке (необязательно)
#
# В PyTorch L2 задаётся параметром оптимизатора `weight_decay`, а ранняя остановка — несколькими
# строками в цикле обучения: запомнить `state_dict()` в лучшую эпоху и загрузить его в конце.
# Ячейка выполнится, только если PyTorch установлен.

# %%
try:
    import copy

    import torch

    torch.manual_seed(0)
    t_net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 16), torch.nn.ReLU(), torch.nn.Linear(16, 16),
                                torch.nn.ReLU(), torch.nn.Linear(16, 3)).double()
    t_opt = torch.optim.Adam(t_net.parameters(), lr=LR, weight_decay=0.01)
    Xt_, yt_ = torch.tensor(X_tr), torch.tensor(y_tr)
    Xv_, yv_ = torch.tensor(X_va), torch.tensor(y_va)
    best_v, best_state = float("inf"), None
    for epoch in range(100):
        for b in torch.randperm(len(Xt_)).split(BATCH):
            t_opt.zero_grad()
            torch.nn.functional.cross_entropy(t_net(Xt_[b]), yt_[b]).backward()
            t_opt.step()
        with torch.no_grad():
            v = torch.nn.functional.cross_entropy(t_net(Xv_), yv_).item()
        if v < best_v:
            best_v, best_state = v, copy.deepcopy(t_net.state_dict())
    t_net.load_state_dict(best_state)
    print(f"PyTorch: лучшая кросс-энтропия на валидации {best_v:.3f}")
except ImportError:
    print("PyTorch не установлен — ячейка пропущена.")

# %% [markdown]
# ## Задания
#
# 1. Сократите обучающую выборку до 300 анкет (`TR = perm[:300]`) и перезапустите практику.
#    Сравните строки λ = 0 и λ = 0,01 в сетке раздела 8 с прежними: где потери на новых бронях
#    выросли сильнее? Что важнее, когда данных мало?
# 2. Уберите посторонние поля (`N_JUNK = 0`) и обучите сеть 64 × 64 без L2. Переобучается ли
#    она теперь так же сильно? Почему?
# 3. Поменяйте seed разбиения (`default_rng(0)` в разделе 1) и перезапустите подбор по сетке.
#    Тот же ли победитель? Сравните его оценку на валидации с качеством на новых бронях.
# 4. Придумайте ещё одну утечку для этой задачи (подсказка: что ещё становится известно только
#    после поездки?) и проверьте её, как в разделе 9.
