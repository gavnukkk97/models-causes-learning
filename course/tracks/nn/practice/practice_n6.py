"""Практика Н6. Нейрон, ReLU и плотный слой.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n6.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н6. Нейрон, ReLU и плотный слой
#
# «Чемодан» месяцами менял цену тура «Сочи на выходные» и записывал, сколько броней
# получалось за неделю. Нужна кривая спроса: сколько броней будет при данной цене. Кривая
# явно не прямая: при низкой цене тур раскупают целиком (60 мест), около 35 тыс. ₽ спрос
# резко падает, а дальше остаётся хвост лояльных клиентов.
#
# В этой практике мы:
# 1. убедимся, что прямая (и любая композиция прямых) эту кривую не ловит;
# 2. соберём ломаную из кусочков ReLU и увидим, что так получается любая ломаная;
# 3. запишем нейрон как линейную функцию + активацию, а слой — как матрицу весов;
# 4. руками выведем обратный проход для слоя и проверим его численным градиентом;
# 5. обучим сеть с одним скрытым слоем и убедимся, что наши функции — это ровно
#    `lib.nn.Dense` и `lib.nn.ReLU`.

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

from lib import style
from lib.nn import Adam, Dense, ReLU, Sequential, mse, numerical_grad

style.setup()

# %% [markdown]
# ## 1. Данные: спрос на тур при разной цене
#
# Механизм задан явно: истинная кривая спроса известна, наблюдения — пуассоновский шум
# вокруг неё (брони — счётные).

# %%
CAPACITY = 60                       # мест в туре на неделю


def true_demand(price):
    """Истинная кривая спроса (броней в неделю) от цены тура в тыс. ₽."""
    raw = 7 + 75 / (1 + np.exp((price - 35) / 2.8))   # резкое падение около 35 тыс. ₽, хвост ≈ 7
    return np.minimum(CAPACITY, raw)                    # дешевле ≈ 32 тыс. ₽ тур раскупают целиком


r = np.random.default_rng(6)
n = 240                                                 # недель с разной ценой
price = r.uniform(18, 62, n)
demand = np.minimum(CAPACITY, r.poisson(true_demand(price))).astype(float)
grid = np.linspace(18, 62, 441)
print(f"Недель: {n}; цена от {price.min():.1f} до {price.max():.1f} тыс. ₽; броней от {demand.min():.0f} до {demand.max():.0f}")
print(f"Истинный спрос: при 25 тыс. — {true_demand(25):.1f}, при 35 — {true_demand(35):.1f}, "
      f"при 45 — {true_demand(45):.1f}, при 60 — {true_demand(60):.1f}")
noise_rmse = np.sqrt(np.mean((demand - true_demand(price)) ** 2))
print(f"Шум: RMSE наблюдений вокруг истинной кривой {noise_rmse:.2f} брони")


def rmse_vs_truth(f):
    """Насколько модель далека от истинной кривой (известна только в симуляции)."""
    return float(np.sqrt(np.mean((f(grid) - true_demand(grid)) ** 2)))


# %% [markdown]
# ## 2. Прямая не ловит изгиб
#
# Лучшая прямая по методу наименьших квадратов (её же нашёл бы градиентный спуск из Н3).

# %%
k_line, c_line = np.polyfit(price, demand, 1)


def line(p):
    return k_line * p + c_line


print(f"Лучшая прямая: спрос = {k_line:.2f} · цена + {c_line:.1f}")
print(f"RMSE прямой на данных {np.sqrt(np.mean((line(price) - demand) ** 2)):.2f}, "
      f"относительно истинной кривой {rmse_vs_truth(line):.2f}")
print(f"Прямая при 20 тыс. ₽: {line(20):.1f} брони (мест всего {CAPACITY}); при 60 тыс.: {line(60):.1f}")

# %% [markdown]
# Может, поможет «глубина»: две линейные функции подряд? Нет — композиция линейных функций
# снова линейна: W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂). Проверим на случайных весах.

# %%
rw = np.random.default_rng(0)
W1, b1 = rw.normal(size=(1, 8)), rw.normal(size=8)
W2, b2 = rw.normal(size=(8, 1)), rw.normal(size=1)
xs = grid[:, None]
two_layers = (xs @ W1 + b1) @ W2 + b2
slope, intercept = (W1 @ W2).item(), (b1 @ W2 + b2).item()
print(f"Два линейных слоя без активации = прямая с наклоном {slope:.3f}: "
      f"расхождение {np.abs(two_layers.ravel() - (slope * grid + intercept)).max():.1e}")

# %%
fig, ax = style.figure(size=(8.5, 4.3))
ax.scatter(price, demand, s=12, color=style.GREY, alpha=0.8, lw=0)
ax.plot(grid, true_demand(grid), color=style.TRUTH, lw=1.5, ls="--")
ax.plot(grid, line(grid), color=style.C2, lw=2.2)
ax.axhline(CAPACITY, color=style.INK2, lw=0.8, ls=":")
style.label(ax, 47, CAPACITY + 2.5, f"мест в туре: {CAPACITY}", color=style.INK2)
style.label(ax, 50.5, line(50.5) + 6, "лучшая прямая")
style.label(ax, 23.5, 66, "истинная кривая (пунктир)")
ax.set_xlabel("цена тура, тыс. ₽")
ax.set_ylabel("броней за неделю")
ax.set_ylim(-12, 72)
style.title(ax, "Спрос на тур и лучшая прямая",
            f"{n} недель с разной ценой; RMSE прямой относительно истинной кривой {style.fmt(rmse_vs_truth(line), 1)}")
style.note(fig, "Точки — наблюдения (пуассоновский шум вокруг истинной кривой). Данные синтетические, seed 6.")
style.save(fig, IMG / "n6_line.png")

# %% [markdown]
# Прямая обещает больше броней, чем мест, при низкой цене и отрицательный спрос при высокой,
# а в середине промахивается мимо обрыва.
#
# ## 3. ReLU и ломаная
#
# ReLU(x) = max(0, x): ноль левее нуля, прямая с наклоном 1 правее. Сдвинутый и умноженный
# кусочек a · ReLU(x − c) — это излом в точке c, после которого наклон меняется на a.
# Значит, ломаная с изломами c₁, …, c_K записывается как
#
#     f(x) = v₀ + s₀ · (x − x₀) + Σ a_k · ReLU(x − c_k),  где a_k = s_k − s_{k−1}
#
# — разница наклонов соседних звеньев. Соберём ломаную через точки истинной кривой.

# %%
def relu(z):
    return np.maximum(z, 0)


x0, x_end = 18.0, 62.0
knots = np.array([32.0, 35.0, 38.0, 42.0, 50.0])
xs_pts = np.r_[x0, knots, x_end]
vs_pts = true_demand(xs_pts)
slopes = np.diff(vs_pts) / np.diff(xs_pts)          # наклон каждого звена
a = np.diff(slopes)                                  # изменение наклона в каждом изломе


def broken_line(x):
    return vs_pts[0] + slopes[0] * (x - x0) + sum(ak * relu(x - ck) for ak, ck in zip(a, knots))


print("Изломы:", knots.tolist())
print("Наклоны звеньев:", np.round(slopes, 2).tolist())
print("Изменения наклона a_k:", np.round(a, 2).tolist())
print(f"Ломаная проходит через все {len(xs_pts)} точек: максимальное отклонение "
      f"{np.abs(broken_line(xs_pts) - vs_pts).max():.1e}")
print(f"RMSE ломаной из {len(knots)} кусочков относительно истинной кривой: {rmse_vs_truth(broken_line):.2f}")

# %%
fig, axes = style.figure(1, 2, size=(11, 4.2))
ax = axes[0]
ax.plot(grid, vs_pts[0] + slopes[0] * (grid - x0), color=style.C1, lw=1.8)
style.label(ax, 19, 58, "база: v₀ + s₀ · (x − 18)", va="top")
for ak, ck in zip(a, knots):
    piece = ak * relu(grid - ck)
    ax.plot(grid, piece, color=style.GREY, lw=1.4)
    style.label(ax, 62.5, piece[-1], f"{style.fmt(ak, 2)} · ReLU(x − {ck:.0f})", fontsize=8.5)
ax.axhline(0, color=style.INK2, lw=0.6)
ax.set_xlim(18, 75)
ax.set_xlabel("цена тура, тыс. ₽")
ax.set_ylabel("вклад в спрос, броней")
ax.set_title("кусочки: база и пять ReLU", fontsize=11)
ax = axes[1]
ax.plot(grid, true_demand(grid), color=style.TRUTH, lw=1.5, ls="--")
ax.plot(grid, broken_line(grid), color=style.C1, lw=2.2)
ax.plot(xs_pts, vs_pts, "o", color=style.C1, markersize=5)
style.label(ax, 44, 30, "сумма кусочков —\nломаная через точки", va="bottom")
style.label(ax, 18.5, 56, "пунктир — истинная кривая", va="top", color=style.INK2)
ax.set_xlabel("цена тура, тыс. ₽")
ax.set_ylabel("броней за неделю")
ax.set_title(f"сумма: RMSE относительно кривой {style.fmt(rmse_vs_truth(broken_line), 2)}", fontsize=11)
fig.suptitle("Ломаная как сумма кусочков ReLU", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Каждый кусочек a · ReLU(x − c) добавляет излом в точке c и меняет наклон на a. Данные синтетические.")
style.save(fig, IMG / "n6_relu_sum.png")

# %% [markdown]
# Чем больше кусочков, тем ближе ломаная к любой кривой. Проверим: поставим K изломов
# через равные промежутки и подберём их наклоны по данным методом наименьших квадратов
# (признаки 1, x, ReLU(x − c₁), …, ReLU(x − c_K) — обычная линейная регрессия).

# %%
def fit_pieces(K):
    cs = np.linspace(x0, x_end, K + 2)[1:-1]
    design = lambda x: np.column_stack([np.ones_like(x), x] + [relu(x - c) for c in cs])
    coef = np.linalg.lstsq(design(price), demand, rcond=None)[0]
    return cs, (lambda x: design(np.atleast_1d(x)) @ coef)


pieces_rmse = {}
for K in [1, 2, 4, 8, 16, 32]:
    _, f = fit_pieces(K)
    pieces_rmse[K] = rmse_vs_truth(f)
print("K изломов → RMSE относительно истинной кривой:",
      {K: round(v, 2) for K, v in pieces_rmse.items()})

# %%
fig, axes = style.figure(1, 3, size=(12, 3.8), sharey=True)
for ax, K in zip(axes, [2, 4, 8]):
    cs, f = fit_pieces(K)
    ax.scatter(price, demand, s=8, color=style.GREY, alpha=0.6, lw=0)
    ax.plot(grid, true_demand(grid), color=style.TRUTH, lw=1.2, ls="--")
    ax.plot(grid, f(grid), color=style.C1, lw=2)
    for c in cs:
        ax.axvline(c, color=style.C1, lw=0.6, ls=":", alpha=0.7)
    ax.set_title(f"{K} излома: RMSE {style.fmt(pieces_rmse[K], 1)}" if K < 5 else
                 f"{K} изломов: RMSE {style.fmt(pieces_rmse[K], 1)}", fontsize=11)
    ax.set_xlabel("цена тура, тыс. ₽")
axes[0].set_ylabel("броней за неделю")
fig.suptitle("Больше кусочков — ближе к кривой", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Изломы (точечные линии) поставлены через равные промежутки, наклоны подобраны по данным. "
                "RMSE — относительно истинной кривой (пунктир). Данные синтетические.")
style.save(fig, IMG / "n6_knots.png")

# %% [markdown]
# ## 4. Нейрон = линейная функция + активация
#
# Нейрон с одним входом: ReLU(w · x + b). Излом там, где w · x + b = 0, то есть в точке
# x = −b / w; наклон после излома — w. Если w < 0, нейрон «включён» слева от излома.
# Значит, один нейрон — это кусочек ReLU, который сам выбирает, где изломиться, в какую
# сторону и насколько круто. Обучение подбирает и то, и другое.

# %%
neurons = [(1.0, -30.0), (0.5, -20.0), (-1.5, 60.0)]
for w, b in neurons:
    print(f"Нейрон ReLU({w:g} · x + {b:g}): излом в x = {-b / w:g}, наклон после излома {w:g}")

fig, ax = style.figure(size=(8, 3.6))
for (w, b), col in zip(neurons, [style.C1, style.C2, style.C3]):
    ax.plot(grid, relu(w * grid + b), color=col)
    ax.plot([-b / w], [0], "o", color=col, markersize=6)
    xl, yl = {30.0: (52, 25.5), 20.0: (55, 11), 60.0: (25, 6)}[abs(b)]
    style.label(ax, xl, yl, f"ReLU({style.fmt(w, 1)} · x {'+' if b > 0 else '−'} {abs(b):g})",
                ha="center", va="bottom")
ax.set_xlabel("x (например, цена тура, тыс. ₽)")
ax.set_ylabel("выход нейрона")
ax.set_ylim(-2, 40)
style.title(ax, "Три нейрона: излом в точке −b / w, наклон w",
            "точки — места изломов; при w < 0 нейрон работает слева от излома")
style.save(fig, IMG / "n6_neuron.png")

# %% [markdown]
# ## 5. Плотный слой — матрица весов
#
# Несколько нейронов на одних и тех же входах — это **плотный слой**: Y = X W + b. Строки X —
# объекты, столбцы W — нейроны. Пример: 5 туров, 3 признака (цена, дней до вылета, выходные),
# слой из 4 нейронов.

# %%
X_demo = np.array([[25.0, 14, 1], [32, 30, 0], [38, 7, 1], [45, 60, 0], [55, 21, 1]])
W_demo = np.random.default_rng(1).normal(size=(3, 4))
b_demo = np.zeros(4)
H_demo = relu(X_demo @ W_demo + b_demo)
print(f"X {X_demo.shape} @ W {W_demo.shape} + b {b_demo.shape} → выход слоя {H_demo.shape}")
print(f"Параметров в слое: {W_demo.size} весов + {b_demo.size} смещения = {W_demo.size + b_demo.size}")

# %% [markdown]
# Сеть с одним скрытым слоем для одного входа: f(x) = ReLU(x W₁ + b₁) W₂ + b₂. Столбцы W₁ и
# элементы b₁ задают изломы, W₂ — изменения наклона: это и есть сумма кусочков ReLU из
# раздела 3, только изломы теперь не задаём, а обучаем.
#
# Запишем слой и активацию как функции (модель — функция параметров, возвращающая функцию
# данных), а прямой проход сети — с запоминанием промежуточных значений для обратного прохода.

# %%
def dense(params):
    W, b = params
    return lambda X: X @ W + b


def forward(theta, X):
    """Прямой проход: возвращает прогноз и кэш промежуточных значений."""
    (W1, b1), (W2, b2) = theta
    Z1 = dense((W1, b1))(X)
    A1 = relu(Z1)
    out = dense((W2, b2))(A1)
    return out, (X, Z1, A1)


# %% [markdown]
# ## 6. Обратный проход для слоя руками
#
# Пусть известен градиент потерь по выходу слоя G = ∂L/∂Y (матрица той же формы, что Y).
# Для Y = X W + b по цепному правилу:
#
# - ∂L/∂W = Xᵀ G — каждый вес w_ij влияет на выход j всех объектов через вход x_i;
# - ∂L/∂b = сумма G по объектам — смещение добавляется к каждому объекту;
# - ∂L/∂X = G Wᵀ — это градиент, который уходит в предыдущий слой.
#
# Для ReLU: градиент проходит там, где вход был положителен, и обнуляется там, где нейрон
# был выключен.

# %%
def dense_backward(X, W, G):
    """По градиенту выхода G возвращает градиенты входа, весов и смещения."""
    return G @ W.T, X.T @ G, G.sum(axis=0)


def relu_backward(Z, G):
    return G * (Z > 0)


def backward(theta, cache, g_out):
    (W1, b1), (W2, b2) = theta
    X, Z1, A1 = cache
    gA1, gW2, gb2 = dense_backward(A1, W2, g_out)
    gZ1 = relu_backward(Z1, gA1)
    _, gW1, gb1 = dense_backward(X, W1, gZ1)
    return [(gW1, gb1), (gW2, gb2)]


def mse_and_grad(pred, y):
    d = pred - y
    return float(np.mean(d ** 2)), 2 * d / d.size


# Стандартизация, как в Н4: цена → z, спрос — в десятках броней
P_MEAN, P_SD = price.mean(), price.std()
Xz = ((price - P_MEAN) / P_SD)[:, None]
Ys = (demand / 10)[:, None]


def init_theta(m, seed):
    """Стартовые веса: изломы разбросаны по диапазону цен (как выбирать старт — урок Н7)."""
    ri = np.random.default_rng(seed)
    W1 = ri.normal(0, np.sqrt(2.0), size=(1, m))
    b1 = ri.normal(0, 1.0, size=m)
    W2 = ri.normal(0, np.sqrt(2.0 / m), size=(m, 1))
    return [(W1, b1), (W2, np.zeros(1))]


theta = init_theta(8, seed=3)
out, cache = forward(theta, Xz)
L, g_out = mse_and_grad(out, Ys)
grads = backward(theta, cache, g_out)

print("Проверка численным градиентом (lib.nn.numerical_grad):")
names = [("W1", 0, 0), ("b1", 0, 1), ("W2", 1, 0), ("b2", 1, 1)]
max_rel = 0.0
for name, i, j in names:
    arr = theta[i][j]

    def f():
        return mse_and_grad(forward(theta, Xz)[0], Ys)[0]

    g_num = numerical_grad(f, arr)
    diff = np.abs(grads[i][j] - g_num).max()
    rel = diff / (np.abs(g_num).max() + 1e-12)
    max_rel = max(max_rel, rel)
    print(f"  {name:<3} форма {str(arr.shape):<8} макс. расхождение {diff:.1e}, относительное {rel:.1e}")
print(f"Худшее относительное расхождение: {max_rel:.1e}")

# %% [markdown]
# Ручной и численный градиенты совпадают до шума вычислений. Численный градиент годится
# только для проверки: он требует двух прямых проходов **на каждый параметр**, а ручной —
# одного обратного прохода на все параметры сразу.

# %%
n_params = sum(p.size for layer in theta for p in layer)
print(f"Параметров в сети: {n_params}; численному градиенту нужно {2 * n_params} прямых проходов, "
      f"обратному — один проход назад")

# %% [markdown]
# ## 7. Обучаем сеть: изломы находятся сами
#
# Обучаем полным пакетом с Adam из Н5 (берём `lib.nn.Adam` — в Н5 мы проверили, что он
# совпадает с нашим). Adam работает со списком пар (параметры, градиенты) в словарях —
# подстроимся под этот формат.

# %%
def train(m, seed=3, steps=4000, lr=0.01):
    th = init_theta(m, seed)
    params = [{"W": W, "b": b} for W, b in th]
    opt = Adam(lr=lr)
    hist = []
    for _ in range(steps):
        th_cur = [(p["W"], p["b"]) for p in params]
        out, cache = forward(th_cur, Xz)
        L, g_out = mse_and_grad(out, Ys)
        g = backward(th_cur, cache, g_out)
        opt.step([(p, {"W": gw, "b": gb}) for p, (gw, gb) in zip(params, g)])
        hist.append(L)
    th_fin = [(p["W"], p["b"]) for p in params]
    f = lambda pr: 10 * forward(th_fin, ((np.atleast_1d(pr) - P_MEAN) / P_SD)[:, None])[0].ravel()
    return th_fin, f, hist


net_rmse = {}
for m in [1, 2, 4, 8, 16]:
    _, f_m, h_m = train(m)
    net_rmse[m] = rmse_vs_truth(f_m)
print("Нейронов в скрытом слое → RMSE относительно истинной кривой:",
      {m: round(v, 2) for m, v in net_rmse.items()})

theta8, f8, hist8 = train(8)
(W1f, b1f), (W2f, _) = theta8
kinks = P_MEAN + P_SD * (-b1f / W1f.ravel())          # изломы в рублях
contrib = np.abs(W1f.ravel() * W2f.ravel()) * 10 / P_SD  # насколько нейрон меняет наклон, броней на 1 тыс. ₽
inside = (kinks > 18) & (kinks < 62) & (contrib > 0.05)
print(f"Сеть из 8 нейронов: потери на данных {hist8[0]:.3f} → {hist8[-1]:.3f} (в десятках броней²)")
print(f"RMSE на данных {np.sqrt(np.mean((f8(price) - demand) ** 2)):.2f}, "
      f"относительно истинной кривой {rmse_vs_truth(f8):.2f}")
print("Изломы нейронов, тыс. ₽ (внутри диапазона цен):", np.sort(np.round(kinks[inside], 1)).tolist())
print(f"Нейронов с изломом вне диапазона или почти без вклада: {int((~inside).sum())}")
print(f"Прогноз сети: при 25 тыс. ₽ — {f8(25)[0]:.1f}, при 35 — {f8(35)[0]:.1f}, при 45 — {f8(45)[0]:.1f}")
print(f"У края диапазона: при 18 тыс. ₽ — {f8(18)[0]:.1f} (мест {CAPACITY}), при 62 — {f8(62)[0]:.1f}")

# %%
fig, ax = style.figure(size=(8.5, 4.4))
ax.scatter(price, demand, s=12, color=style.GREY, alpha=0.7, lw=0)
ax.plot(grid, true_demand(grid), color=style.TRUTH, lw=1.5, ls="--")
ax.plot(grid, line(grid), color=style.C2, lw=1.8)
ax.plot(grid, f8(grid), color=style.C1, lw=2.4)
for kx in kinks[inside]:
    ax.plot([kx], [f8(kx)[0]], "o", color=style.C1, markersize=6, markeredgecolor="white", markeredgewidth=1)
style.label(ax, 49, line(49) + 6, f"прямая: RMSE {style.fmt(rmse_vs_truth(line), 1)}")
style.label(ax, 19.5, 34, f"сеть из 8 нейронов:\nRMSE {style.fmt(rmse_vs_truth(f8), 1)}", va="bottom")
ax.set_xlabel("цена тура, тыс. ₽")
ax.set_ylabel("броней за неделю")
ax.set_ylim(-12, 72)
style.title(ax, "Сеть с одним скрытым слоем находит изломы сама",
            "8 нейронов ReLU, Adam, 4000 шагов полным пакетом; точки на кривой — изломы нейронов")
style.note(fig, "RMSE — относительно истинной кривой (пунктир). Данные синтетические, seed 6.")
style.save(fig, IMG / "n6_fit.png")

# %% [markdown]
# ## 8. Это ровно `lib.nn.Dense` и `lib.nn.ReLU`
#
# Дальше в треке слои импортируются из `course/lib/nn.py`. Соберём из них ту же сеть,
# подставим наши веса и сравним прямой и обратный проходы.

# %%
net = Sequential(Dense(1, 8, np.random.default_rng(0)), ReLU(), Dense(8, 1, np.random.default_rng(0)))
for layer, (W, b) in zip([net.layers[0], net.layers[2]], theta):
    layer.p["W"], layer.p["b"] = W.copy(), b.copy()
out_lib = net.forward(Xz)
_, g_lib = mse(out_lib, Ys)
net.backward(g_lib)
out_hand, cache = forward(theta, Xz)
grads_hand = backward(theta, cache, mse_and_grad(out_hand, Ys)[1])
diff_out = np.abs(out_lib - out_hand).max()
diff_g = max(np.abs(net.layers[0].g["W"] - grads_hand[0][0]).max(),
             np.abs(net.layers[0].g["b"] - grads_hand[0][1]).max(),
             np.abs(net.layers[2].g["W"] - grads_hand[1][0]).max(),
             np.abs(net.layers[2].g["b"] - grads_hand[1][1]).max())
print(f"lib.nn и наши функции: расхождение выходов {diff_out:.1e}, градиентов {diff_g:.1e}")

# %% [markdown]
# ## 9. Как это во фреймворке (необязательно)
#
# В PyTorch плотный слой — `nn.Linear`, активация — `nn.ReLU`, а обратный проход строится
# автоматически (как — урок Н11). Ячейка выполнится, только если PyTorch установлен.

# %%
try:
    import torch

    t_net = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1)).double()
    with torch.no_grad():                      # PyTorch хранит W транспонированной: (выходы, входы)
        t_net[0].weight.copy_(torch.tensor(theta[0][0].T)); t_net[0].bias.copy_(torch.tensor(theta[0][1]))
        t_net[2].weight.copy_(torch.tensor(theta[1][0].T)); t_net[2].bias.copy_(torch.tensor(theta[1][1]))
    loss_t = ((t_net(torch.tensor(Xz)) - torch.tensor(Ys)) ** 2).mean()
    loss_t.backward()
    print(f"PyTorch: градиент W1 совпадает с ручным — "
          f"{np.allclose(t_net[0].weight.grad.numpy().T, grads_hand[0][0])}")
except ImportError:
    print("PyTorch не установлен — ячейка пропущена.")

# %% [markdown]
# ## Задания
#
# 1. Соберите ломаную из раздела 3 с изломами только в 32 и 40 тыс. ₽. Насколько выросла RMSE?
# 2. Обучите сеть из 8 нейронов с другим seed в `train(8, seed=…)`. Совпадают ли изломы? А RMSE?
# 3. Замените ReLU на «ничего» (relu = lambda z: z и relu_backward = lambda Z, G: G) и обучите
#    сеть снова. Что стало с кривой и почему?
# 4. Посчитайте вручную на бумаге градиент ∂L/∂b₂ для двух объектов и сверьте с `backward`.
