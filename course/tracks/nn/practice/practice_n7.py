"""Практика Н7. Сеть из блоков и классификация.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n7.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н7. Сеть из блоков и классификация
#
# «Чемодан» хочет по бронированию угадывать тип поездки — деловая, выходные или отпуск,
# — чтобы показывать разные допродажи: деловым — трансфер и ранний заезд, на выходные —
# рестораны и экскурсии, в отпуск — страховку и экскурсии на неделю. Клиент тип поездки
# не указывает, но у бронирования есть два признака: за сколько дней до поездки оно
# сделано (глубина бронирования) и на сколько ночей.
#
# В этой практике мы:
# 1. соберём сеть из блоков «плотный слой + ReLU» с помощью `lib.nn`;
# 2. посмотрим, почему веса нельзя начинать с нулей и почему важен их масштаб;
# 3. разберём логиты, softmax и кросс-энтропию — потери для классификации;
# 4. обучим линейный классификатор и сеть, сравним границы решений и точность
#    с теоретическим потолком, который известен, потому что данные синтетические.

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
from matplotlib.colors import ListedColormap
from scipy import stats

from lib import style
from lib.nn import SGD, Adam, Dense, ReLU, Sequential, fit, numerical_grad, softmax, softmax_ce

style.setup()

# %% [markdown]
# ## 1. Данные: тип поездки по бронированию
#
# Механизм задан явно. Сначала тип поездки (доли 30 / 30 / 40%), потом признаки:
#
# - **деловая** — бронируют за пару дней (медиана 3 дня), 1–3 ночи;
# - **выходные** — за две-три недели (медиана 16 дней), 1–3 ночи;
# - **отпуск** — два вида: спланированный заранее (медиана 80 дней, от 2 ночей) и
#   «горящий» — за несколько дней (медиана 5), но на неделю и дольше.
#
# Отпуск окружает «выходные» с двух сторон: справа (бронируют рано) и сверху (много ночей).
# Прямой линией такую область не отделить.

# %%
CLASSES = ["деловая", "выходные", "отпуск"]
PRIOR = np.array([0.30, 0.30, 0.40])
P_LAST = 0.45                       # доля «горящих» отпусков среди отпусков
NIGHTS = np.arange(1, 22)           # возможные значения числа ночей


def nights_pmf(kind):
    """Распределение числа ночей для одного вида поездки."""
    k = NIGHTS
    p = {
        "biz": stats.poisson.pmf(k - 1, 1.3),                       # 1 + Пуассон(1,3)
        "wkd": np.select([k == 1, k == 2, k == 3], [0.2, 0.5, 0.3], 0.0),
        "plan": stats.poisson.pmf(k - 2, 2.0),                      # 2 + Пуассон(2)
        "last": stats.poisson.pmf(k - 5, 3.0),                      # 5 + Пуассон(3)
    }[kind]
    return p / p.sum()


# компоненты: (класс, вес внутри класса, медиана глубины в днях, разброс логарифма, ночи)
COMP = [
    (0, 1.0, 3.0, 0.60, "biz"),
    (1, 1.0, 16.0, 0.45, "wkd"),
    (2, 1 - P_LAST, 80.0, 0.35, "plan"),
    (2, P_LAST, 5.0, 0.60, "last"),
]


def sample(n, seed):
    """n бронирований: глубина (дней), ночей, тип поездки 0/1/2."""
    r = np.random.default_rng(seed)
    y = r.choice(3, size=n, p=PRIOR)
    comp = np.where(y == 0, 0, np.where(y == 1, 1, np.where(r.random(n) < P_LAST, 3, 2)))
    depth = np.empty(n)
    nights = np.empty(n, dtype=int)
    for j, (_, _, med, sd, kind) in enumerate(COMP):
        m = comp == j
        depth[m] = np.exp(r.normal(np.log(med), sd, m.sum()))
        nights[m] = r.choice(NIGHTS, size=m.sum(), p=nights_pmf(kind))
    return np.clip(depth, 0.5, 365), nights, y


def posterior(depth, nights):
    """Истинные вероятности типов поездки — известны только потому, что механизм наш."""
    like = np.zeros((len(depth), 3))
    for cl, w, med, sd, kind in COMP:
        like[:, cl] += w * stats.norm.pdf(np.log(depth), np.log(med), sd) * nights_pmf(kind)[np.clip(nights, 1, 21) - 1]
    post = like * PRIOR
    return post / post.sum(axis=1, keepdims=True)


d_tr, n_tr, y_tr = sample(3000, seed=1)       # обучение
d_te, n_te, y_te = sample(5000, seed=2)       # новые клиенты: на них проверяем (подробно — Н8)
print(f"Бронирований для обучения: {len(y_tr)}, для проверки: {len(y_te)}")
print("Доли типов в обучении:", {c: round(float(v), 3) for c, v in zip(CLASSES, np.bincount(y_tr) / len(y_tr))})
for k, c in enumerate(CLASSES):
    m = y_tr == k
    print(f"  {c:9s}: медиана глубины {np.median(d_tr[m]):5.1f} дн., медиана ночей {np.median(n_tr[m]):.0f}")

post_te = posterior(d_te, n_te)
acc_bayes = float((post_te.argmax(1) == y_te).mean())
ce_bayes = float(-np.mean(np.log(post_te[np.arange(len(y_te)), y_te])))
ce_prior = float(-np.sum(PRIOR * np.log(PRIOR)))
acc_major = float((y_te == 2).mean())
print(f"Потолок (истинные вероятности): точность {acc_bayes:.3f}, кросс-энтропия {ce_bayes:.3f}")
print(f"Без признаков: «всегда отпуск» — точность {acc_major:.3f}; доли классов — кросс-энтропия {ce_prior:.3f}")
print(f"Равные вероятности 1/3: кросс-энтропия ln 3 = {np.log(3):.3f}")


def features(depth, nights):
    return np.column_stack([np.log(depth), nights.astype(float)])


F_tr = features(d_tr, n_tr)
MU, SD = F_tr.mean(axis=0), F_tr.std(axis=0)
Z_tr = (F_tr - MU) / SD                       # стандартизация, как в Н4
Z_te = (features(d_te, n_te) - MU) / SD

# %%
COLS = [style.C1, style.C2, style.C3]
jit = np.random.default_rng(0).uniform(-0.3, 0.3, len(y_tr))       # сдвиг по вертикали — только для рисунка
fig, ax = style.figure(size=(9, 5))
for k in [1, 0, 2]:
    m = y_tr == k
    ax.scatter(d_tr[m][:600], (n_tr[m] + jit[m])[:600], s=9, color=COLS[k], alpha=0.55, lw=0)
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300])
ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
ax.set_xlim(0.5, 400)
ax.set_ylim(0, 16)
style.label(ax, 0.9, 5.6, "деловая", weight="bold", ha="center")
style.label(ax, 14, 4.0, "выходные", weight="bold", ha="center")
style.label(ax, 120, 8.5, "отпуск\nзаранее", weight="bold", ha="center")
style.label(ax, 3.5, 13.5, "«горящий» отпуск", weight="bold", ha="center")
ax.set_xlabel("глубина бронирования, дней (логарифмическая шкала)")
ax.set_ylabel("ночей")
style.title(ax, "Три типа поездок по двум признакам бронирования",
            "по 600 бронирований каждого типа; отпуск окружает «выходные» справа и сверху")
style.note(fig, "Число ночей целое; точки раздвинуты по вертикали для наглядности. Данные синтетические.")
style.save(fig, IMG / "n7_data.png")

# %% [markdown]
# ## 2. Блок и сеть из блоков
#
# Блок — плотный слой и активация. Сеть — композиция блоков и последний плотный слой без
# активации: он выдаёт по одному числу на класс. Пишем это из готовых деталей `lib.nn`
# (их мы вывели руками в Н6).

# %%
def block(n_in, n_out, rng):
    """Блок: плотный слой + ReLU."""
    return [Dense(n_in, n_out, rng), ReLU()]


def make_net(sizes, rng):
    """sizes = [входы, скрытые…, классы]: блоки на всех слоях, кроме последнего."""
    layers = []
    for n_in, n_out in zip(sizes[:-2], sizes[1:-1]):
        layers += block(n_in, n_out, rng)
    layers.append(Dense(sizes[-2], sizes[-1], rng))
    return Sequential(*layers)


def weights(net):
    """Словари параметров плотных слоёв (до первого обратного прохода градиентов ещё нет)."""
    return [layer.p for layer in net.layers if isinstance(layer, Dense)]


def n_params(net):
    return sum(p[k].size for p in weights(net) for k in p)


demo = make_net([2, 16, 16, 3], np.random.default_rng(0))
print("Сеть 2 → 16 → 16 → 3:")
x = Z_tr[:5]
for layer in demo.layers:
    x = layer.forward(x)
    print(f"  {type(layer).__name__:6s} → форма {x.shape}")
print(f"Параметров: {n_params(demo)} (2·16+16 + 16·16+16 + 16·3+3)")

# %% [markdown]
# ## 3. Инициализация: почему не нули и почему масштаб He
#
# **Нули.** Если все веса нулевые, скрытые нейроны выдают ноль, градиент по весам — тоже
# ноль, и сеть не сдвигается. **Одинаковые ненулевые веса** не лучше: все нейроны слоя
# считают одно и то же, получают одинаковый градиент и остаются близнецами — слой из 16
# нейронов работает как один. Нужна случайность, чтобы нейроны различались.
#
# **Масштаб.** Каждый слой умножает размер сигнала примерно на σ·√(n/2), где σ — разброс
# весов, n — число входов, а 1/2 — от ReLU, которая обнуляет половину значений. При
# σ = √(2/n) (инициализация He) множитель ≈ 1, и сигнал проходит через много слоёв.

# %%
def signal_through(scale_fn, depth=10, width=64, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=(512, width))
    out = [np.sqrt(np.mean(x ** 2))]
    for _ in range(depth):
        W = r.normal(0, scale_fn(width), size=(width, width))
        x = np.maximum(0, x @ W)
        out.append(np.sqrt(np.mean(x ** 2)))
    return np.array(out)


INITS = {
    "σ = 0,01": lambda n: 0.01,
    "He: σ = √(2/n)": lambda n: np.sqrt(2 / n),
    "σ = 2·√(2/n)": lambda n: 2 * np.sqrt(2 / n),
}
sig = {name: signal_through(fn) for name, fn in INITS.items()}
for name, s in sig.items():
    print(f"{name:16s}: размер сигнала после 1, 5, 10 слоёв — {s[1]:.2g}, {s[5]:.2g}, {s[10]:.2g}")

fig, ax = style.figure(size=(9, 4.6))
for (name, s), col in zip(sig.items(), [style.C2, style.C1, style.C3]):
    ax.plot(np.arange(11), s, "o-", color=col, ms=4)
    style.label(ax, 10.2, s[10], name, va="center")
ax.set_yscale("log")
ax.set_xlim(0, 13.2)
ax.set_xticks(range(0, 11, 2))
ax.set_xlabel("номер слоя (ширина 64, ReLU)")
ax.set_ylabel("размер сигнала (корень из среднего квадрата)")
style.title(ax, "Масштаб весов решает, дойдёт ли сигнал до выхода",
            "10 блоков ширины 64, 512 случайных входов; логарифмическая шкала")
style.save(fig, IMG / "n7_init_signal.png")

# %%
def train_deep(init, depth=6, width=32, epochs=30, lr=0.05, seed=0):
    """Глубокая сеть 2 → 32 × 6 → 3, обычный спуск с моментумом (он, в отличие от Adam,
    не подстраивает шаг под размер градиента — так влияние инициализации видно лучше)."""
    rng = np.random.default_rng(seed)
    net = make_net([2] + [width] * depth + [3], rng)
    for p in weights(net):
        if init == "нули":
            p["W"][:] = 0.0
        elif init == "константа 0,1":
            p["W"][:] = 0.1
        elif init == "σ = 0,01":
            p["W"][:] = rng.normal(0, 0.01, p["W"].shape)
        elif init == "σ = 2·√(2/n)":
            p["W"] *= 2.0
        # «He» — как в lib.nn.Dense по умолчанию
    with np.errstate(all="ignore"):
        hist = fit(net, Z_tr, y_tr, softmax_ce, SGD(lr, momentum=0.9), epochs=epochs, batch_size=64,
                   seed=seed, X_val=Z_te, y_val=y_te)
        acc = float((net.forward(Z_te).argmax(1) == y_te).mean())
    return net, hist, acc


deep = {}
for init in ["нули", "константа 0,1", "σ = 0,01", "He", "σ = 2·√(2/n)"]:
    net, hist, acc = train_deep(init)
    deep[init] = (net, hist, acc)
    tr = np.array(hist["train"])
    bad = ~np.isfinite(tr)
    status = f"улетела в эпоху {np.argmax(bad) + 1}" if bad.any() else f"потери {tr[0]:.3f} → {tr[-1]:.3f}"
    print(f"{init:14s}: {status}; точность на новых клиентах {acc:.3f}")

W1c = deep["константа 0,1"][0].layers[0].p["W"]
print(f"Константа 0,1 после обучения: разброс весов между нейронами первого слоя {W1c.std(axis=1).max():.1e} "
      f"— все 32 нейрона одинаковы")

fig, ax = style.figure(size=(9, 4.6))
ep = np.arange(1, 31)
show = [("нули", style.GREY), ("константа 0,1", style.GREY), ("σ = 0,01", style.C2), ("He", style.C1), ("σ = 2·√(2/n)", style.C3)]
for init, col in show:
    tr = np.array(deep[init][1]["train"])
    if np.isfinite(tr).all():
        ax.plot(ep, tr, color=col, lw=2.2 if init == "He" else 1.6)
    else:
        ax.plot([1], [1.18], "x", color=col, ms=10, mew=2.5)
ax.axhline(ce_prior, color=style.TRUTH, ls=":", lw=1)
style.label(ax, 30, ce_prior + 0.03, "без признаков (доли классов)", ha="right", va="bottom", color=style.INK2)
style.label(ax, 14, 1.04, "нули, константа и σ = 0,01: сеть не сдвигается", va="top")
style.label(ax, 30, deep["He"][1]["train"][-1] + 0.04, "He", ha="right", va="bottom", weight="bold")
style.label(ax, 1.6, 1.18, "σ = 2·√(2/n): потери улетели\nв бесконечность в первую эпоху", va="center")
ax.set_ylim(0, 1.3)
ax.set_xlabel("эпоха")
ax.set_ylabel("кросс-энтропия на обучении")
style.title(ax, "Одна и та же сеть с разной инициализацией весов",
            "6 блоков ширины 32, спуск с моментумом, шаг 0,05")
style.save(fig, IMG / "n7_init_training.png")

# %% [markdown]
# ## 4. Логиты, softmax и кросс-энтропия
#
# Последний слой выдаёт три любых числа — **логиты**. **Softmax** превращает их в
# вероятности: p_k = exp(z_k) / Σ exp(z_j). **Кросс-энтропия** — минус логарифм вероятности,
# которую модель дала правильному классу, в среднем по объектам.

# %%
def my_softmax(z):
    z = z - z.max(axis=1, keepdims=True)        # сдвиг не меняет ответ, но спасает от переполнения exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def my_cross_entropy(logits, y):
    p = my_softmax(logits)
    n = len(y)
    loss = -np.mean(np.log(p[np.arange(n), y]))
    grad = p.copy()
    grad[np.arange(n), y] -= 1                  # градиент по логитам: p − one-hot
    return loss, grad / n


z_demo = np.array([[2.0, 0.5, -1.0]])
p_demo = my_softmax(z_demo)[0]
print("Логиты", z_demo[0], "→ вероятности", np.round(p_demo, 3))
print("Логиты + 100", z_demo[0] + 100, "→ вероятности", np.round(my_softmax(z_demo + 100)[0], 3))
for k in range(3):
    print(f"  если верный класс — {CLASSES[k]}: кросс-энтропия {-np.log(p_demo[k]):.3f}")

rr = np.random.default_rng(3)
Lg = rr.normal(size=(6, 3))
yy = rr.integers(0, 3, 6)
loss_my, g_my = my_cross_entropy(Lg, yy)
loss_lib, g_lib = softmax_ce(Lg, yy)
g_num = numerical_grad(lambda: my_cross_entropy(Lg, yy)[0], Lg)
print(f"Наша кросс-энтропия {loss_my:.6f}, lib.nn {loss_lib:.6f}; "
      f"градиент p − one-hot против численного: расхождение {np.abs(g_my - g_num).max():.1e}")

# %%
pp = np.linspace(0.005, 1, 400)
fig, ax = style.figure(size=(9, 4.4))
ax.plot(pp, -np.log(pp), color=style.C1, lw=2.4)
for p_, dx, dy, ha, va in [(0.9, 0, 0.25, "center", "bottom"), (0.5, 0.01, -0.2, "left", "top"),
                           (0.1, 0.02, 0.25, "left", "bottom"), (0.01, 0.02, 0.25, "left", "bottom")]:
    ax.plot([p_], [-np.log(p_)], "o", color=style.C1, ms=6)
    style.label(ax, p_ + dx, -np.log(p_) + dy, f"p = {style.fmt(p_, 2)}: {style.fmt(-np.log(p_), 2)}", ha=ha, va=va)
ax.axhline(np.log(3), color=style.GREY, ls="--", lw=1)
style.label(ax, 0.99, np.log(3) + 0.08, "ln 3 ≈ 1,10 — модель «не знаю» (1/3 каждому)", ha="right", va="bottom", color=style.INK2)
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 5.6)
ax.set_xlabel("вероятность, которую модель дала правильному классу")
ax.set_ylabel("штраф: −ln p")
style.title(ax, "Кросс-энтропия: уверенная ошибка стоит дорого",
            "штраф за один объект; потери модели — среднее по объектам")
style.save(fig, IMG / "n7_ce.png")

# %% [markdown]
# ## 5. Обучаем: линейный классификатор против сети
#
# Линейный классификатор — та же конструкция без скрытых блоков: логиты = X W + b, затем
# softmax. Сеть — два блока по 16 нейронов. Оптимизатор Adam (Н5), 60 эпох, пакеты по 64.

# %%
def train(sizes, epochs=60, lr=0.01, seed=0):
    net = make_net(sizes, np.random.default_rng(seed))
    hist = fit(net, Z_tr, y_tr, softmax_ce, Adam(lr), epochs=epochs, batch_size=64, seed=seed,
               X_val=Z_te, y_val=y_te)
    return net, hist


def accuracy(net, Z, y):
    return float((net.forward(Z).argmax(axis=1) == y).mean())


lin, h_lin = train([2, 3])
net, h_net = train([2, 16, 16, 3])
models = {"линейный": (lin, h_lin), "сеть 2 → 16 → 16 → 3": (net, h_net)}
for name, (m, h) in models.items():
    print(f"{name:22s}: параметров {n_params(m):3d}; кросс-энтропия обучение {h['train'][-1]:.3f}, "
          f"новые клиенты {h['val'][-1]:.3f}; точность {accuracy(m, Z_tr, y_tr):.3f} / {accuracy(m, Z_te, y_te):.3f}")
err_lin, err_net = 1 - accuracy(lin, Z_te, y_te), 1 - accuracy(net, Z_te, y_te)
print(f"Ошибок на новых клиентах: линейный {err_lin:.1%}, сеть {err_net:.1%}, потолок {1 - acc_bayes:.1%}; "
      f"сеть ошибается на {1 - err_net / err_lin:.0%} реже")

for sizes in ([2, 4, 3], [2, 8, 3], [2, 32, 32, 3]):
    m, h = train(sizes)
    print(f"  сеть {' → '.join(map(str, sizes)):14s}: точность на новых клиентах {accuracy(m, Z_te, y_te):.3f}, "
          f"кросс-энтропия {h['val'][-1]:.3f}")

# %%
# Матрица ошибок сети и точность по классам
pred = net.forward(Z_te).argmax(axis=1)
conf = np.zeros((3, 3), dtype=int)
np.add.at(conf, (y_te, pred), 1)
print("Матрица ошибок сети (строки — правда, столбцы — прогноз):")
print("            " + "  ".join(f"{c:>9s}" for c in CLASSES))
for k, c in enumerate(CLASSES):
    print(f"  {c:9s} " + "  ".join(f"{v:9d}" for v in conf[k]) + f"   верно {conf[k, k] / conf[k].sum():.1%}")
pred_lin = lin.forward(Z_te).argmax(axis=1)
for k, c in enumerate(CLASSES):
    print(f"  линейный, {c}: верно {(pred_lin[y_te == k] == k).mean():.1%}")
last = (y_te == 2) & (d_te < 15)
print(f"«Горящие» отпуска (глубина < 15 дней): линейный узнаёт {(pred_lin[last] == 2).mean():.1%}, "
      f"сеть {(pred[last] == 2).mean():.1%}")

# %%
# Два клиента: логиты и вероятности обученной сети
for depth_, nights_ in [(20, 2), (5, 6), (40, 3)]:
    z = (features(np.array([depth_]), np.array([nights_])) - MU) / SD
    lg = net.forward(z)[0]
    pr = softmax(lg[None])[0]
    tru = posterior(np.array([depth_]), np.array([nights_]))[0]
    print(f"Бронь за {depth_} дн. на {nights_} ноч.: логиты {np.round(lg, 2)}, "
          f"вероятности {np.round(pr, 3)}, истинные {np.round(tru, 3)}")

# %%
# Границы решений: линейный классификатор и сеть; пунктир — оптимальная граница
gx = np.linspace(np.log(0.5), np.log(400), 300)
gy = np.linspace(0.5, 16, 250)
GX, GY = np.meshgrid(gx, gy)
grid_feats = (np.column_stack([GX.ravel(), GY.ravel()]) - MU) / SD
bayes_lab = posterior(np.exp(GX.ravel()), np.clip(np.round(GY.ravel()).astype(int), 1, 21)).argmax(1).reshape(GX.shape)
cmap = ListedColormap([COLS[0], COLS[1], COLS[2]])
fig, axes = style.figure(1, 2, size=(12, 5))
for ax, (name, m) in zip(axes, [("линейный классификатор", lin), ("сеть 2 → 16 → 16 → 3", net)]):
    lab = m.forward(grid_feats).argmax(1).reshape(GX.shape)
    ax.pcolormesh(np.exp(GX), GY, lab, cmap=cmap, alpha=0.18, shading="auto", vmin=0, vmax=2)
    ax.contour(np.exp(GX), GY, lab, levels=[0.5, 1.5], colors=[style.INK2], linewidths=1.4)
    ax.contour(np.exp(GX), GY, bayes_lab, levels=[0.5, 1.5], colors=[style.TRUTH], linewidths=1.2, linestyles="--")
    sub = np.arange(900)
    ax.scatter(d_te[sub], n_te[sub] + jit[sub] * 0.8, c=[COLS[k] for k in y_te[sub]], s=6, alpha=0.6, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300])
    ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_ylim(0.5, 16)
    ax.set_xlabel("глубина бронирования, дней")
    acc_ = accuracy(m, Z_te, y_te)
    style.title(ax, name, f"точность на новых клиентах {style.pct(acc_, 1)}")
axes[0].set_ylabel("ночей")
style.label(axes[0], 1.0, 14.5, "отпуск", weight="bold")
style.label(axes[0], 0.6, 7.0, "деловая", weight="bold")
style.label(axes[0], 13, 0.9, "выходные", weight="bold", ha="center")
style.note(fig, f"Сплошная линия — граница модели, пунктир — оптимальная граница по истинным вероятностям "
                f"(потолок точности {style.pct(acc_bayes, 1)}; ступеньки — потому что ночей целое число). Данные синтетические.")
style.save(fig, IMG / "n7_boundary.png")

# %% [markdown]
# ## 6. Как это во фреймворке (необязательно)
#
# В PyTorch блок — `nn.Linear` + `nn.ReLU`, инициализация He — `nn.init.kaiming_normal_`,
# softmax и кросс-энтропия объединены в `nn.CrossEntropyLoss`, которая принимает логиты.
# Ячейка выполнится, только если PyTorch установлен.

# %%
try:
    import torch

    t_logits = torch.tensor(Lg, requires_grad=True)
    t_loss = torch.nn.functional.cross_entropy(t_logits, torch.tensor(yy))
    t_loss.backward()
    print(f"PyTorch: кросс-энтропия {t_loss.item():.6f} (наша {loss_my:.6f}), "
          f"градиент совпадает — {np.allclose(t_logits.grad.numpy(), g_my)}")
except ImportError:
    print("PyTorch не установлен — ячейка пропущена.")

# %% [markdown]
# ## Задания
#
# 1. Обучите сеть с одним скрытым слоем из 2 нейронов (`train([2, 2, 3])`, затем с другими seed). Хватает ли её,
#    чтобы обойти линейный классификатор? Нарисуйте её границу решений.
# 2. Уберите стандартизацию признаков (`Z_tr = F_tr`, `Z_te = features(d_te, n_te)`) и обучите сеть снова. Что изменилось
#    в скорости обучения и итоговой точности?
# 3. Для брони за 40 дней на 3 ночи сравните вероятности сети с истинными. Почему модель
#    здесь не уверена и правильно ли это?
# 4. В `train_deep` поставьте `depth=2`. Учится ли теперь сеть с σ = 0,01? Почему
#    инициализация важнее для глубоких сетей?
