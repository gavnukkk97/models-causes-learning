"""Практика Н11. Автоматическое дифференцирование своими руками.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n11.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н11. Автоматическое дифференцирование своими руками
#
# В уроках Н6–Н10 мы писали обратный проход руками для каждого слоя: плотного, ReLU,
# свёрточного, остаточного. Здесь мы напишем механизм, который делает это сам для любого
# выражения. В этой практике мы:
# 1. посчитаем градиент маленького выражения руками по цепному правилу;
# 2. напишем класс `Value` — скаляр, который запоминает, из чего он получен;
# 3. проверим градиенты против численных и разберём, почему градиенты надо **складывать**;
# 4. обучим маленькую сеть на `Value` и убедимся, что её градиенты совпадают с ручными из `lib/nn.py`;
# 5. сравним цену обратного прохода и численного градиента.

# %%
import math
import sys
import time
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
from matplotlib.patches import FancyBboxPatch

from lib import style
from lib.nn import Dense, ReLU, Sequential, softmax, softmax_ce

style.setup()

# %% [markdown]
# ## 1. Граф вычислений и цепное правило руками
#
# Один нейрон прогнозирует индекс цены билета по глубине бронирования x:
# прогноз a = ReLU(w·x + b), потери L = (a − y)². Разобьём вычисление на элементарные шаги —
# это и есть **граф вычислений**: m = w·x, z = m + b, a = ReLU(z), d = a − y, L = d².
#
# Прямой проход идёт слева направо и считает значения. Обратный — справа налево и считает,
# насколько L чувствительна к каждому узлу: ∂L/∂узел = Σ по потребителям узла
# (∂L/∂потребитель · локальная производная потребителя по узлу).

# %%
x_, w_, b_, y_ = 2.0, 0.6, 0.5, 1.0
m_ = w_ * x_
z_ = m_ + b_
a_ = max(z_, 0.0)
d_ = a_ - y_
L_ = d_ ** 2
print(f"Прямой проход: m = {m_:.2f}, z = {z_:.2f}, a = {a_:.2f}, d = {d_:.2f}, L = {L_:.2f}")

gL = 1.0                          # ∂L/∂L
gd = gL * 2 * d_                  # L = d²       → ∂L/∂d = 2d
ga = gd * 1.0                     # d = a − y    → ∂d/∂a = 1
gy = gd * (-1.0)                  #              → ∂d/∂y = −1
gz = ga * (1.0 if z_ > 0 else 0)  # a = ReLU(z)  → 1, если z > 0
gm = gz * 1.0                     # z = m + b
gb = gz * 1.0
gw = gm * x_                      # m = w·x      → ∂m/∂w = x
gx = gm * w_                      #              → ∂m/∂x = w
print(f"Обратный проход руками: ∂L/∂d = {gd:.2f}, ∂L/∂z = {gz:.2f}, ∂L/∂w = {gw:.2f}, "
      f"∂L/∂b = {gb:.2f}, ∂L/∂x = {gx:.2f}, ∂L/∂y = {gy:.2f}")

# %% [markdown]
# ## 2. Класс Value: скаляр, который помнит своё происхождение
#
# Каждая операция над `Value` создаёт новый узел и сразу записывает две вещи: **родителей**
# (из каких узлов он получен) и **локальные производные** по каждому родителю. Обратный проход
# не знает ничего о конкретных операциях: он обходит граф от L к листьям в обратном
# топологическом порядке и для каждого узла прибавляет родителю «свой градиент × локальную
# производную». Это и есть цепное правило, записанное как правило накопления.


# %%
class Value:
    """Скаляр с обратным проходом (reverse-mode автоматическое дифференцирование)."""

    def __init__(self, data, parents=(), local_grads=(), op="", name=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents            # узлы, из которых получен этот
        self.local_grads = local_grads    # ∂(этот узел)/∂(родитель) — считаются при прямом проходе
        self.op, self.name = op, name

    def __repr__(self):
        return f"Value({self.name or self.op or 'лист'}: data={self.data:.4g}, grad={self.grad:.4g})"

    @staticmethod
    def lift(v):
        return v if isinstance(v, Value) else Value(v, name="const")

    # --- операции: значение и локальные производные ---
    def __add__(self, other):
        other = Value.lift(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0), "+")

    def __mul__(self, other):
        other = Value.lift(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data), "·")

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "степень — обычное число"
        return Value(self.data ** k, (self,), (k * self.data ** (k - 1),), f"^{k}")

    def relu(self):
        return Value(max(self.data, 0.0), (self,), (1.0 if self.data > 0 else 0.0,), "ReLU")

    def exp(self):
        e = math.exp(self.data)
        return Value(e, (self,), (e,), "exp")

    def log(self):
        assert self.data > 0, "логарифм определён только для положительных чисел"
        return Value(math.log(self.data), (self,), (1.0 / self.data,), "log")

    # --- производные операции собираются из базовых ---
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-Value.lift(other))

    def __truediv__(self, other):
        return self * Value.lift(other) ** -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Value.lift(other) - self

    def __rtruediv__(self, other):
        return Value.lift(other) / self

    def sigmoid(self):
        return 1.0 / (1.0 + (-self).exp())

    # --- обратный проход ---
    def topo_order(self):
        """Все узлы графа так, что каждый узел стоит после своих родителей (обход в глубину без рекурсии)."""
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node.parents:
                if id(p) not in seen:
                    stack.append((p, False))
        return order

    def backward(self, accumulate=True):
        order = self.topo_order()
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):          # от L к листьям
            for parent, local in zip(node.parents, node.local_grads):
                if accumulate:
                    parent.grad += node.grad * local      # правило накопления
                else:
                    parent.grad = node.grad * local       # ошибка: перезапись вместо суммы
        return order


x, w, b, y = (Value(v, name=n) for v, n in [(x_, "x"), (w_, "w"), (b_, "b"), (y_, "y")])
m = w * x
z = m + b
a = z.relu()
d = a - y
L = d ** 2
order = L.backward()
print(f"Value: L = {L.data:.2f}; ∂L/∂w = {w.grad:.2f}, ∂L/∂b = {b.grad:.2f}, ∂L/∂x = {x.grad:.2f}, ∂L/∂y = {y.grad:.2f}")
print("Совпадает с ручным расчётом:", np.allclose([w.grad, b.grad, x.grad, y.grad], [gw, gb, gx, gy]))
print("Узлов в графе:", len(order))

# %%
# Рисунок графа: в каждом узле — значение (прямой проход) и градиент (обратный проход)
pos = {"x": (0.0, 2.3), "w": (0.0, 1.1), "m": (2.2, 1.7), "b": (2.2, 0.3), "z": (4.4, 1.0),
       "a": (6.6, 1.0), "y": (6.6, -0.35), "d": (8.8, 0.3), "L": (11.0, 0.3)}
nodes = {"x": (x, "x"), "w": (w, "w"), "m": (m, "m = w·x"), "b": (b, "b"), "z": (z, "z = m + b"),
         "a": (a, "a = ReLU(z)"), "y": (y, "y"), "d": (d, "d = a − y"), "L": (L, "L = d²")}
edges = [("x", "m"), ("w", "m"), ("m", "z"), ("b", "z"), ("z", "a"), ("a", "d"), ("y", "d"), ("d", "L")]
fig, ax = style.figure(size=(10, 3.9))
ax.set_xlim(-1.0, 12.1)
ax.set_ylim(-1.55, 3.3)
ax.axis("off")
BW, BH = 1.7, 0.95
for s, t in edges:
    (x0, y0), (x1, y1) = pos[s], pos[t]
    ax.annotate("", xy=(x1 - BW / 2, y1), xytext=(x0 + BW / 2, y0),
                arrowprops=dict(arrowstyle="-|>", color=style.GREY, lw=1.4, shrinkA=0, shrinkB=0))
for key, (node, label) in nodes.items():
    cx, cy = pos[key]
    leaf = not node.parents
    ax.add_patch(FancyBboxPatch((cx - BW / 2, cy - BH / 2), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=style.GREY_LIGHT if leaf else "white", ec=style.GREY, lw=1.2))
    ax.text(cx, cy + 0.2, label, ha="center", va="center", fontsize=9.5, color=style.INK)
    ax.text(cx, cy - 0.04, style.fmt(node.data, 2), ha="center", va="center", fontsize=10, color=style.C1, weight="bold")
    ax.text(cx, cy - 0.29, "∂L = " + style.fmt(node.grad, 2), ha="center", va="center", fontsize=9, color=style.C2)
ax.annotate("", xy=(11.6, 3.0), xytext=(-0.6, 3.0), arrowprops=dict(arrowstyle="-|>", color=style.C1, lw=1))
ax.text(5.5, 3.08, "прямой проход: значения", color=style.INK2, fontsize=9.5, ha="center", va="bottom")
ax.annotate("", xy=(-0.6, -1.0), xytext=(11.6, -1.0), arrowprops=dict(arrowstyle="-|>", color=style.C2, lw=1))
ax.text(5.5, -1.08, "обратный проход: градиенты ∂L/∂узел", color=style.INK2, fontsize=9.5, ha="center", va="top")
style.title(ax, "Граф вычислений одного нейрона с квадратичной ошибкой",
            "x = 2, w = 0,6, b = 0,5, y = 1; синим — значение узла, оранжевым — градиент потерь по нему; серые — листья")
style.save(fig, IMG / "n11_graph.png")

# %% [markdown]
# ## 3. Проверка против численных градиентов
#
# Численный градиент — центральная разность (f(v + ε) − f(v − ε)) / 2ε, как в `numerical_grad`
# из `lib/nn.py`. Проверим несколько выражений, включая те, где переменная используется
# несколько раз.


# %%
def numeric(f, vals, eps=1e-6):
    """Численные частные производные функции f(список чисел) → число."""
    out = []
    for i in range(len(vals)):
        hi = list(vals); hi[i] += eps
        lo = list(vals); lo[i] -= eps
        out.append((f(hi) - f(lo)) / (2 * eps))
    return np.array(out)


def check(name, f, vals):
    vs = [Value(v) for v in vals]
    out = f(vs)
    out.backward()
    auto = np.array([v.grad for v in vs])
    num = numeric(lambda xs: f([Value(t) for t in xs]).data, vals)
    err = np.abs(auto - num).max()
    print(f"{name:<52} autodiff {np.round(auto, 4).tolist()}  max|разница| = {err:.1e}")
    return err


errs = [
    check("нейрон: (ReLU(w·x + b) − y)²", lambda v: ((v[1] * v[0] + v[2]).relu() - v[3]) ** 2, [x_, w_, b_, y_]),
    check("логистическая потеря: −log σ(w·x + b)", lambda v: -((v[1] * v[0] + v[2]).sigmoid()).log(), [1.5, -0.4, 0.3]),
    check("переменная дважды: x·x + x", lambda v: v[0] * v[0] + v[0], [3.0]),
    check("смесь: exp(x/y) · log(x + y²) − x³", lambda v: (v[0] / v[1]).exp() * (v[0] + v[1] ** 2).log() - v[0] ** 3,
          [0.7, 1.3]),
]
print(f"Наибольшая разница по всем проверкам: {max(errs):.1e}")

# %% [markdown]
# Почему именно `+=`? Если узел используется дважды (x·x + x), градиент к нему приходит по
# трём путям, и полный градиент — сумма вкладов. Посмотрим, что даёт перезапись `=`.
# И вторая ловушка: если не обнулять градиенты между вызовами, они копятся.

# %%
xv = Value(3.0)
f = xv * xv + xv
f.backward(accumulate=True)
print(f"x·x + x при x = 3: правильный градиент 2x + 1 = 7; с накоплением: {xv.grad:.1f}")
f.backward(accumulate=False)
print(f"  с перезаписью «=» вместо «+=»: {xv.grad:.1f}")


def backward_without_reset(root):
    """Обратный проход без обнуления градиентов — так делать нельзя (для демонстрации ловушки)."""
    root.grad = 1.0
    for node in reversed(root.topo_order()):
        for parent, local in zip(node.parents, node.local_grads):
            parent.grad += node.grad * local


xw = Value(3.0)
g = xw * xw + xw
backward_without_reset(g)
g.grad = 0.0                      # у самого корня градиент задаётся заново, у остальных узлов — копится
xw_first = xw.grad
for nd in g.topo_order():
    if nd is not xw:
        nd.grad = 0.0
backward_without_reset(g)
print(f"  два обратных прохода без обнуления градиента x: {xw_first:.1f}, затем {xw.grad:.1f} — градиент удвоился")

# %% [markdown]
# Ещё один взгляд на точность: численная производная зависит от ε. Большое ε — ошибка
# приближения (касательная заменена секущей), маленькое — ошибка округления (вычитаем почти
# равные числа). Автоматическое дифференцирование точно до округления при любом выражении.

# %%
fx = lambda t: math.exp(t / 1.3) * math.log(t + 1.69) - t ** 3
tv = Value(0.7)
fv = (tv / 1.3).exp() * (tv + 1.69).log() - tv ** 3
fv.backward()
exact = tv.grad
eps_grid = 10.0 ** np.arange(-1, -14, -0.5)
num_err = np.array([abs((fx(0.7 + e) - fx(0.7 - e)) / (2 * e) - exact) for e in eps_grid])
best = eps_grid[np.argmin(num_err)]
print(f"Производная в точке 0,7 по autodiff: {exact:.10f}")
print(f"Численная: лучшая ошибка {num_err.min():.1e} при ε = {best:.0e}; при ε = 1e-2 ошибка {num_err[2]:.1e}, "
      f"при ε = {eps_grid[-1]:.0e} — {num_err[-1]:.1e}")

fig, ax = style.figure(size=(8, 3.8))
ax.loglog(eps_grid, num_err, color=style.C1, marker="o", markersize=4)
ax.axvline(best, color=style.GREY, lw=1, ls="--")
style.label(ax, best * 1.4, num_err.max() * 0.5, f"лучшее ε ≈ {best:.0e}".replace("e-0", "e-"), color=style.INK2, ha="right")
style.label(ax, 8e-2, 3e-11, "ошибка приближения:\nсекущая вместо касательной", color=style.INK2, ha="left")
style.label(ax, 3e-10, 3e-10, "ошибка округления:\nвычитаем почти равные числа", color=style.INK2, ha="left")
ax.invert_xaxis()
ax.set_xlabel("шаг ε численной производной (влево — больше)")
ax.set_ylabel("|численная − точная|")
style.title(ax, "Ошибка численной производной в зависимости от шага",
            "f(t) = exp(t/1,3)·log(t + 1,69) − t³ в точке t = 0,7; точная производная — из Value")
style.save(fig, IMG / "n11_eps.png")

# %% [markdown]
# ## 4. Маленькая сеть на Value
#
# Задача «Чемодана»: забронирует ли пользователь после поиска. Два признака: число поисков за
# неделю и глубина бронирования (оба стандартизованы). Механизм: бронируют чаще те, кто много
# ищет и планирует не слишком рано и не в последний момент — граница нелинейная.

# %%
rd = np.random.default_rng(11)
N_OBJ = 60
searches = rd.gamma(2.0, 2.0, N_OBJ)                  # поисков за неделю
lead = rd.uniform(0, 120, N_OBJ)                      # глубина бронирования, дней
logit = -1.0 + 0.45 * searches - ((lead - 45) / 30) ** 2
booked = (rd.random(N_OBJ) < 1 / (1 + np.exp(-logit))).astype(int)
F = np.c_[searches, lead]
F_mu, F_sd = F.mean(axis=0), F.std(axis=0)
Xs = (F - F_mu) / F_sd
print(f"Объектов {N_OBJ}, забронировали {booked.sum()} ({booked.mean():.0%})")
print(f"Точность истинного механизма (порог по настоящей вероятности): {((logit > 0) == booked).mean():.0%}")

# Веса сети 2 → 8 → 8 → 2 (два логита: «нет», «бронь») — инициализация как в lib/nn.Dense
rinit = np.random.default_rng(5)
shapes = [(2, 8), (8, 8), (8, 2)]
W0 = [rinit.normal(0, np.sqrt(2.0 / a), size=(a, c)) for a, c in shapes]
B0 = [np.zeros(c) for _, c in shapes]


def value_params(Ws, Bs):
    return ([[[Value(v) for v in row] for row in W] for W in Ws], [[Value(v) for v in bb] for bb in Bs])


def value_forward(VW, VB, x):
    h = [Value(v) for v in x]
    for li, (W, bb) in enumerate(zip(VW, VB)):
        h = [sum((h[i] * W[i][j] for i in range(len(h))), bb[j]) for j in range(len(bb))]
        if li < len(VW) - 1:
            h = [t.relu() for t in h]
    return h                                            # логиты


def value_loss(VW, VB, X, yb):
    total = Value(0.0)
    for x_i, y_i in zip(X, yb):
        z0, z1 = value_forward(VW, VB, x_i)
        lse = (z0.exp() + z1.exp()).log()               # log(e^z0 + e^z1)
        total = total + (lse - (z1 if y_i == 1 else z0))
    return total * (1.0 / len(X))


VW, VB = value_params(W0, B0)
t0 = time.time()
loss_v = value_loss(VW, VB, Xs, booked)
graph = loss_v.backward()
t_value = time.time() - t0
n_weights = sum(a * c + c for a, c in shapes)
print(f"Параметров сети: {n_weights}; потери на старте: {loss_v.data:.4f}; узлов в графе: {len(graph)}")

# Те же веса в lib/nn.py: ручной обратный проход для каждого слоя
net = Sequential(Dense(2, 8, rinit), ReLU(), Dense(8, 8, rinit), ReLU(), Dense(8, 2, rinit))
for layer, Wl, Bl in zip([net.layers[0], net.layers[2], net.layers[4]], W0, B0):
    layer.p["W"], layer.p["b"] = Wl.copy(), Bl.copy()
loss_lib, g_out = softmax_ce(net.forward(Xs), booked)
net.backward(g_out)
diff = max(np.abs(np.array([[v.grad for v in row] for row in VW[k]]) - layer.g["W"]).max()
           for k, layer in enumerate([net.layers[0], net.layers[2], net.layers[4]]))
print(f"lib/nn.py: потери {loss_lib:.4f}; наибольшая разница градиентов весов Value и ручного backward: {diff:.1e}")

# %% [markdown]
# Градиенты совпадают до округления. Ручной `Dense.backward` из `lib/nn.py` — это то же
# правило накопления, только записанное сразу для целой матрицы: `x.T @ gy` — это сумма
# «вход × градиент выхода» по всем объектам и всем путям, которую `Value` собирает по одному
# скаляру за раз.
#
# Обучим сеть на `Value` полным градиентным спуском.

# %%
LR, STEPS = 0.5, 120
hist = []
t0 = time.time()
for step in range(STEPS):
    loss_v = value_loss(VW, VB, Xs, booked)
    loss_v.backward()
    hist.append(loss_v.data)
    for W in VW:
        for row in W:
            for v in row:
                v.data -= LR * v.grad
    for bb in VB:
        for v in bb:
            v.data -= LR * v.grad
t_train = time.time() - t0
print(f"{STEPS} шагов на Value: потери {hist[0]:.3f} → {hist[-1]:.3f}; время {t_train:.1f} с")

# Переносим обученные веса в numpy-сеть, чтобы быстро нарисовать границу
for k, layer in enumerate([net.layers[0], net.layers[2], net.layers[4]]):
    layer.p["W"] = np.array([[v.data for v in row] for row in VW[k]])
    layer.p["b"] = np.array([v.data for v in VB[k]])
p_train = softmax(net.forward(Xs))[:, 1]
acc = ((p_train > 0.5) == booked).mean()
print(f"Точность на обучении: {acc:.0%}; потери той же сети в numpy: {softmax_ce(net.forward(Xs), booked)[0]:.3f}")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
ax.plot(np.arange(1, STEPS + 1), hist, color=style.C1)
ax.set_xlabel("шаг градиентного спуска")
ax.set_ylabel("кросс-энтропия")
ax.set_yticks([0.50, 0.55, 0.60, 0.65])
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.set_title("потери при обучении на Value", fontsize=10.5, loc="left")
ax = axes[1]
gs, gl = np.meshgrid(np.linspace(0, F[:, 0].max() * 1.05, 120), np.linspace(0, 120, 120))
grid = (np.c_[gs.ravel(), gl.ravel()] - F_mu) / F_sd
pg = softmax(net.forward(grid))[:, 1].reshape(gs.shape)
cf = ax.contourf(gs, gl, pg, levels=np.linspace(0, 1, 11), cmap=style.SEQ, alpha=0.55)
ax.contour(gs, gl, pg, levels=[0.5], colors=[style.INK], linewidths=1.3)
true_logit = -1.0 + 0.45 * gs - ((gl - 45) / 30) ** 2
ax.contour(gs, gl, true_logit, levels=[0.0], colors=[style.TRUTH], linewidths=1.3, linestyles="--")
ax.scatter(F[booked == 1, 0], F[booked == 1, 1], color=style.C2, s=26, edgecolor="white", lw=0.6)
ax.scatter(F[booked == 0, 0], F[booked == 0, 1], color=style.GREY, s=26, edgecolor="white", lw=0.6)
ax.set_xlabel("поисков за неделю")
ax.set_ylabel("глубина бронирования, дней")
ax.set_title("вероятность брони: линия — порог 0,5 у сети, пунктир — у истины", fontsize=10.5, loc="left")
fig.colorbar(cf, ax=ax, shrink=0.85).ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 1))
fig.suptitle("Сеть 2 → 8 → 8 → 2, обученная на собственном автодифференцировании", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, f"Данные синтетические: {N_OBJ} пользователей; оранжевые точки — забронировали, серые — нет. "
                f"Полный градиентный спуск, шаг {style.fmt(LR, 1)}, {STEPS} шагов.")
style.save(fig, IMG / "n11_training.png")

# %% [markdown]
# ## 5. Цена: обратный проход против численного градиента
#
# Численный градиент требует двух прямых проходов на каждый параметр. Обратный проход —
# один прямой и один обратный, сколько бы параметров ни было. Посчитаем число элементарных
# операций (вычислений узлов и умножений на локальную производную) для сетей 2 → h → h → 1
# разной ширины на одном объекте.


# %%
def tiny_net(h, seed=0):
    r = np.random.default_rng(seed)
    Ws = [r.normal(0, 0.5, size=s) for s in [(2, h), (h, h), (h, 1)]]
    Bs = [np.zeros(s) for s in [h, h, 1]]
    return Ws, Bs


cost_rows = []
for h in [2, 4, 8, 16, 32, 64]:
    VWc, VBc = value_params(*tiny_net(h))
    n_par = sum(len(r_) for W in VWc for r_ in W) + sum(len(bb) for bb in VBc)
    out = value_forward(VWc, VBc, [0.3, -1.2])[0]
    nodes_g = out.topo_order()
    n_nodes = len(nodes_g)
    n_edges = sum(len(nd.parents) for nd in nodes_g)
    ops_auto = n_nodes + n_edges               # прямой проход + по одному умножению на ребро назад
    ops_num = 2 * n_par * n_nodes              # два прямых прохода на параметр
    cost_rows.append((h, n_par, ops_auto, ops_num))
    print(f"ширина {h:3d}: параметров {n_par:5d}, операций autodiff {ops_auto:8d}, численно {ops_num:11d}, "
          f"во сколько раз дороже: {ops_num / ops_auto:6.0f}")

# Проверка временем для ширины 16 (числа зависят от компьютера)
VWc, VBc = value_params(*tiny_net(16))
flat = [v for W in VWc for r_ in W for v in r_] + [v for bb in VBc for v in bb]
t0 = time.time()
out = value_forward(VWc, VBc, [0.3, -1.2])[0]
out.backward()
t_auto = time.time() - t0
t0 = time.time()
for v in flat:
    v.data += 1e-6
    hi = value_forward(VWc, VBc, [0.3, -1.2])[0].data
    v.data -= 2e-6
    lo = value_forward(VWc, VBc, [0.3, -1.2])[0].data
    v.data += 1e-6
t_num = time.time() - t0
print(f"Время на этом компьютере, ширина 16: autodiff {t_auto * 1000:.1f} мс, численно {t_num * 1000:.0f} мс")

cr = np.array(cost_rows, dtype=float)
fig, ax = style.figure(size=(8, 3.8))
ax.loglog(cr[:, 1], cr[:, 3], color=style.C2, marker="o")
ax.loglog(cr[:, 1], cr[:, 2], color=style.C1, marker="o")
style.label(ax, cr[-1, 1] * 1.25, cr[-1, 3], "численный градиент")
style.label(ax, cr[-1, 1] * 1.25, cr[-1, 2], "обратный проход")
ax.set_xlim(cr[0, 1] * 0.7, cr[-1, 1] * 9)
ax.annotate("", xy=(cr[-1, 1], cr[-1, 3] * 0.8), xytext=(cr[-1, 1], cr[-1, 2] * 1.25),
            arrowprops=dict(arrowstyle="<->", color=style.GREY, lw=1))
style.label(ax, cr[-1, 1] * 0.85, np.sqrt(cr[-1, 2] * cr[-1, 3]), f"в {cr[-1, 3] / cr[-1, 2]:,.0f} раз".replace(",", " "),
            color=style.INK2, ha="right")
ax.set_xlabel("число параметров сети")
ax.set_ylabel("элементарных операций")
style.title(ax, "Цена градиента: обратный проход против численного",
            "сети 2 → h → h → 1, h от 2 до 64; один объект")
style.save(fig, IMG / "n11_cost.png")

# %% [markdown]
# Численный градиент дорожает как квадрат размера сети (число параметров × размер графа),
# обратный проход — линейно. Для модели с миллионами параметров разница — между «секунды»
# и «никогда». Поэтому все фреймворки считают градиенты обратным проходом, а численный
# используют только для проверки, как мы в Н6–Н10.
#
# ## 6. Как это устроено в PyTorch
#
# `torch.Tensor` с `requires_grad=True` — это наш `Value`, только узел графа — операция над
# целым тензором (умножение матриц, свёртка, softmax), а локальная производная записана для
# тензора целиком — ровно как `Dense.backward` в `lib/nn.py`. Вызов `loss.backward()` обходит
# граф в обратном топологическом порядке и накапливает градиенты в `.grad` — поэтому
# в цикле обучения пишут `optimizer.zero_grad()`.

# %%
try:
    import torch

    xt, wt, bt, yt = (torch.tensor(v, requires_grad=True) for v in [x_, w_, b_, y_])
    Lt = (torch.relu(wt * xt + bt) - yt) ** 2
    Lt.backward()
    print("PyTorch:", {n: round(float(t.grad), 4) for n, t in zip("xwby", [xt, wt, bt, yt])},
          "| Value:", {n: round(v.grad, 4) for n, v in zip("xwby", [x, w, b, y])})
except ImportError:
    print("PyTorch не установлен — ячейку можно пропустить (в Colab он есть).")

# %% [markdown]
# ## Задания
#
# 1. Добавьте в `Value` операцию `tanh` с локальной производной 1 − tanh². Проверьте её
#    функцией `check` против численного градиента.
# 2. Посчитайте руками и через `Value` градиент f = x·y + x·z + y·z по x, y, z в точке (1, 2, 3).
#    Сколько путей ведёт от f к x?
# 3. Уберите обнуление градиентов в цикле обучения раздела 4 (замените `loss_v.backward()` на
#    `backward_without_reset(loss_v)`). Что происходит с потерями и почему?
# 4. Перепишите `value_loss` так, чтобы потери считались через `sigmoid` и один логит. Сравните
#    число узлов графа с версией на двух логитах.
