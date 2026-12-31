"""Практика Н12. Внимание и трансформер своими руками на numpy.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n12.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н12. Внимание: мягкий JOIN внутри сети
#
# В Н10 мы сказали, что трансформер — это остаточный поток, к которому блоки прибавляют поправки, и
# что внимание «смешивает информацию между словами». Теперь соберём его сами — на сессиях «Чемодана».
#
# В этой практике мы:
# 1. посчитаем внимание руками на сессии из четырёх событий;
# 2. напишем слой внимания с обратным проходом и проверим градиенты;
# 3. сравним его с усреднением событий и с обычной сетью при разном числе сессий;
# 4. посмотрим, на какие события смотрит модель, — и проверим, можно ли этому верить;
# 5. поймём, зачем нужны позиции, деление на корень из d и маска;
# 6. соберём блок трансформера: внимание + остаточные связи + плотные слои.
#
# Данные синтетические: правило покупки задано в коде, потолок качества известен.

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
from lib.nn import Adam, Dense, ReLU, Sequential, batches, numerical_grad, softmax_ce

style.setup()

# %% [markdown]
# ## 1. Внимание руками
#
# Клиент посмотрел Сочи, добавил в избранное Казань, закрыл Стамбул, посмотрел Ереван — и снова открыл
# Казань. Купит ли? Ответ — в событии, где была Казань. Обычный JOIN нашёл бы его по ключу «город».
# Внимание делает то же мягко: сравнивает запрос с каждым ключом и усредняет значения с весами.


# %%
def soft(z):
    """Softmax по последней оси."""
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


cities = ["Сочи", "Казань", "Стамбул", "Ереван"]
keys = np.eye(4)                                                    # ключ события — город
vals = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], float)  # значение — действие: смотрел, в избранное, закрыл
query = np.array([0, 1, 0, 0], float)                               # запрос — «что было с Казанью?»
for sharp in (0, 1, 3, 10):
    w = soft(sharp * keys @ query)
    print(f"резкость {sharp:>2}: веса " + ", ".join(f"{c} {v:.2f}" for c, v in zip(cities, w)) + f" → ответ: смотрел {(w @ vals)[0]:.2f}, в избранное {(w @ vals)[1]:.2f}, закрыл {(w @ vals)[2]:.2f}")

# %% [markdown]
# ## 2. Сессии «Чемодана»
#
# В сессии восемь событий: город и действие. Девятое — клиент снова открыл один из этих городов. Купит он
# или нет, зависит только от того, что он сделал с этим городом раньше: добавил в избранное — купит с
# вероятностью 85%, просто смотрел — 25%, закрыл — 5%.
#
# Два варианта данных: в первом каждый город встречается один раз; во втором города повторяются, и
# важно только последнее действие.

# %%
CITIES, ACTIONS, T = 10, 3, 9
NAMES = ["Сочи", "Казань", "Стамбул", "Ереван", "Дубай", "Тбилиси", "Алматы", "Калининград", "Самара", "Пермь"]
ACT = ["смотрел", "в избранное", "закрыл", "снова открыл"]
BUY = np.array([0.25, 0.85, 0.05])


def make_sessions(n, seed, repeat=False):
    """Возвращает города (n, 9), действия (n, 9), вероятность покупки и покупку."""
    r = np.random.default_rng(seed)
    if repeat:
        city = r.integers(0, 4, (n, T - 1)) + r.integers(0, CITIES - 3, (n, 1))      # всего четыре города на сессию — повторы часты
    else:
        city = np.argsort(r.random((n, CITIES)), axis=1)[:, :T - 1]
    act = r.integers(0, ACTIONS, (n, T - 1))
    back = city[np.arange(n), r.integers(0, T - 1, n)]                               # какой город открыли снова
    last = np.where(city == back[:, None], np.arange(T - 1), -1).max(1)              # последнее событие с этим городом
    p = BUY[act[np.arange(n), last]]
    return np.column_stack([city, back]), np.column_stack([act, np.full(n, ACTIONS)]), p, (r.random(n) < p).astype(int)


def one_hot(city, act, positions=True):
    """Событие → строка из 0 и 1: город, действие, номер события."""
    pos = np.broadcast_to(np.eye(T) if positions else np.zeros((T, T)), (len(city), T, T))
    return np.concatenate([np.eye(CITIES)[city], np.eye(ACTIONS + 1)[act], pos], axis=2)


c_new, a_new, p_new, y_new = make_sessions(20_000, 99)
print(f"покупок {y_new.mean():.3f}; ответ «не купит»: {1 - y_new.mean():.3f} верных; потолок {np.maximum(p_new, 1 - p_new).mean():.3f}")

# %% [markdown]
# ## 3. Слой внимания с обратным проходом
#
# Из каждого события три матрицы делают запрос Q, ключ K и значение V. Дальше: сходство QKᵀ/√d, softmax по
# строкам, взвешенное среднее значений. Обратный проход — то же цепное правило, что в Н6 и Н11.


# %%
class Attention:
    """Внимание с несколькими головами. Вход и выход — (сессии, события, d)."""

    def __init__(self, d, heads, rng, causal=False):
        self.h, self.k, self.causal = heads, d // heads, causal
        self.p = {n: rng.normal(0, np.sqrt(1 / d), (d, d)) for n in ("Q", "K", "V", "O")}

    def split(self, z):
        return z.reshape(*z.shape[:2], self.h, self.k).transpose(0, 2, 1, 3)       # → (сессии, головы, события, d/головы)

    def join(self, z):
        return z.transpose(0, 2, 1, 3).reshape(z.shape[0], z.shape[2], -1)

    def forward(self, x):
        self.x = x
        self.q, self.key, self.v = (self.split(x @ self.p[n]) for n in "QKV")
        s = self.q @ self.key.transpose(0, 1, 3, 2) / np.sqrt(self.k)
        if self.causal:
            s = np.where(np.tri(x.shape[1], dtype=bool), s, -1e9)                   # будущее закрыто
        self.w = soft(s)
        self.z = self.join(self.w @ self.v)
        return self.z @ self.p["O"]

    def backward(self, gy):
        flat = lambda a: a.reshape(-1, a.shape[-1])
        gz = self.split(gy @ self.p["O"].T)
        gw = gz @ self.v.transpose(0, 1, 3, 2)
        gs = self.w * (gw - (self.w * gw).sum(-1, keepdims=True)) / np.sqrt(self.k)
        g = {"Q": self.join(gs @ self.key), "K": self.join(gs.transpose(0, 1, 3, 2) @ self.q), "V": self.join(self.w.transpose(0, 1, 3, 2) @ gz)}
        self.g = {n: flat(self.x).T @ flat(g[n]) for n in "QKV"} | {"O": flat(self.z).T @ flat(gy)}
        return sum(g[n] @ self.p[n].T for n in "QKV")


class Embed:
    """Событие из 0 и 1 → вектор длины d: сумма строк таблицы для города, действия и номера."""

    def __init__(self, n_in, d, rng):
        self.p = {"E": rng.normal(0, 0.3, (n_in, d))}

    def forward(self, x):
        self.x = x
        return x @ self.p["E"]

    def backward(self, gy):
        self.g = {"E": np.tensordot(self.x, gy, axes=([0, 1], [0, 1]))}
        return None


class Each:
    """Применяет обычную сеть к каждому событию отдельно."""

    def __init__(self, *layers):
        self.net = Sequential(*layers)

    def forward(self, x):
        self.shape = x.shape
        return self.net.forward(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:2], -1)

    def backward(self, gy):
        return self.net.backward(gy.reshape(-1, gy.shape[-1])).reshape(self.shape)


class Residual:
    """Остаточная связь из Н10: y = x + f(x)."""

    def __init__(self, f):
        self.f = f

    def forward(self, x):
        return x + self.f.forward(x)

    def backward(self, gy):
        return gy + self.f.backward(gy)


class Last:
    """Берёт вектор последнего события: по нему отвечаем, купит ли клиент."""

    def forward(self, x):
        self.shape = x.shape
        return x[:, -1]

    def backward(self, gy):
        g = np.zeros(self.shape)
        g[:, -1] = gy
        return g


def params(layer):
    """Пары (параметры, градиенты) слоя и всего, что внутри него."""
    out = [(layer.p, layer.g)] if getattr(layer, "p", None) else []
    for inner in ([layer.f] if isinstance(layer, Residual) else [layer.net] if isinstance(layer, Each) else getattr(layer, "layers", [])):
        out += params(inner)
    return out


count = lambda net: sum(v.size for l in all_layers(net) for v in l.p.values())


def all_layers(layer):
    inner = [layer.f] if isinstance(layer, Residual) else [layer.net] if isinstance(layer, Each) else getattr(layer, "layers", [])
    return ([layer] if getattr(layer, "p", None) else []) + [l for i in inner for l in all_layers(i)]


N_IN = CITIES + ACTIONS + 1 + T


def one_head(seed=0, d=16):
    r = np.random.default_rng(seed)
    return Sequential(Embed(N_IN, d, r), Attention(d, 1, r), Last(), Dense(d, 2, r))


def transformer(seed=0, d=16, heads=2):
    r = np.random.default_rng(seed)
    return Sequential(Embed(N_IN, d, r), Residual(Attention(d, heads, r)), Residual(Each(Dense(d, 32, r), ReLU(), Dense(32, d, r))), Last(), Dense(d, 2, r))


# проверка градиентов на маленькой сессии, включая маску
r = np.random.default_rng(0)
tiny_x, tiny_y = r.normal(size=(3, 4, N_IN)), np.array([0, 1, 1])
for name, net in [("одна голова", one_head(1, 4)), ("блок трансформера", transformer(1, 4, 2))]:
    worst = 0
    for l in all_layers(net):
        if isinstance(l, Attention):
            l.causal = name != "одна голова"
    loss = lambda: softmax_ce(net.forward(tiny_x), tiny_y)[0]
    net.backward(softmax_ce(net.forward(tiny_x), tiny_y)[1])
    for p, g in params(net):
        g = {k: v.copy() for k, v in g.items()}
        for k in p:
            worst = max(worst, np.abs(numerical_grad(loss, p[k]) - g[k]).max())
    print(f"{name}: наибольшая разница ручного и численного градиента {worst:.1e}")

# %% [markdown]
# ## 4. Кому сколько нужно данных
#
# Три модели на одних и тех же сессиях:
# - **среднее событий**: сколько раз встретился каждый город и каждое действие, плюс город последнего
#   события, и плотная сеть. Какое действие было с каким городом, из средних не видно;
# - **плотная сеть на всей сессии**: все события подряд в одной строке;
# - **одна голова внимания**.


# %%
def train(net, X, y, X_val, y_val, steps=2500, batch=64, lr=0.005, seed=0, patience=1000):
    """Adam; каждые 100 шагов смотрим валидацию и запоминаем лучшие веса. Не улучшались 1000 шагов — стоп (Н8)."""
    r, opt, best, last, done = np.random.default_rng(seed), Adam(lr), (np.inf, None), 0, 0
    while done < steps:
        for b in batches(len(X), batch, r):
            net.backward(softmax_ce(net.forward(X[b]), y[b])[1])
            opt.step(params(net))
            done += 1
            if done % 100 == 0:
                v = softmax_ce(net.forward(X_val), y_val)[0]
                if v < best[0]:
                    best, last = (v, [{k: a.copy() for k, a in p.items()} for p, _ in params(net)]), done
            if done >= steps or done - last >= patience:
                done = steps
                break
    for (p, _), saved in zip(params(net), best[1]):
        for k in p:
            p[k][...] = saved[k]
    return net


accuracy = lambda net, X, y: float(np.mean(net.forward(X).argmax(1) == y))
bag = lambda X: np.concatenate([X[:, :-1, :CITIES + ACTIONS].mean(1), X[:, -1, :CITIES]], axis=1)
flat = lambda X: X[:, :, :CITIES + ACTIONS].reshape(len(X), -1)


def dense_net(n_in, seed, width=64):
    r = np.random.default_rng(seed)
    return Sequential(Dense(n_in, width, r), ReLU(), Dense(width, 2, r))


X_new = one_hot(c_new, a_new)
VIEWS = {"среднее событий": (bag, lambda s: dense_net(2 * CITIES + ACTIONS, s)), "плотная сеть на всей сессии": (flat, lambda s: dense_net(T * (CITIES + ACTIONS), s)),
         "одна голова внимания": (lambda X: X, one_head)}
SIZES = [300, 1000, 3000, 10_000, 30_000]
c_val, a_val, _, y_val = make_sessions(2000, 98)
X_val = one_hot(c_val, a_val)
result, nets = {}, {}
for name, (view, build) in VIEWS.items():
    result[name] = []
    for n in SIZES:
        scores = []
        for s in range(2):
            c, a, _, t = make_sessions(n, 10 + s)
            net = train(build(s), view(one_hot(c, a)), t, view(X_val), y_val, seed=s)
            scores.append(accuracy(net, view(X_new), y_new))
        result[name].append(np.mean(scores))
        nets[name] = net
    print(f"{name:<30} параметров {count(net):>5}; верных ответов: " + ", ".join(f"{n} — {v:.3f}" for n, v in zip(SIZES, result[name])))

# %%
fig, ax = style.figure(size=(8.8, 4.6))
top, floor = np.maximum(p_new, 1 - p_new).mean(), 1 - y_new.mean()
ax.axhline(top, color=style.TRUTH, ls="--", lw=1.3, label="потолок: правило известно")
for (name, v), col in reversed(list(zip(result.items(), [style.C3, style.C2, style.C1]))):
    ax.plot(SIZES, v, "o-", color=col, label=name)
ax.axhline(floor, color=style.GREY, lw=1.3, label="всегда отвечать «не купит»")
ax.set_xscale("log")
ax.set_xticks(SIZES, [style.fmt(n, 0) for n in SIZES])
ax.minorticks_off()
ax.set_ylim(0.54, 0.88)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("сессий в обучении")
ax.set_ylabel("верных ответов на новых сессиях")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.52))
style.title(ax, "Сколько сессий нужно, чтобы выучить правило", "20 000 новых сессий; среднее по двум запускам")
style.save(fig, IMG / "n12_data.png")

# %% [markdown]
# ## 5. Куда смотрит голова
#
# Веса внимания последнего события — готовая картинка «на что смотрела модель».

# %%
head = nets["одна голова внимания"]
att = head.layers[1]
head.forward(X_new)
w = att.w[:, 0, -1]                                        # веса последнего события
match = np.where(c_new[:, :-1] == c_new[:, -1:], 1, 0)
print(f"вес события с тем же городом: в среднем {np.sum(w[:, :-1] * match, 1).mean():.3f}; вес самого последнего события {w[:, -1].mean():.3f}; на остальные семь событий вместе {np.sum(w[:, :-1] * (1 - match), 1).mean():.3f}")
print(f"самый большой вес — у нужного события в {np.mean(w[:, :-1].argmax(1) == match.argmax(1)):.3f} сессий")

show = [int(np.where((a_new[np.arange(len(a_new)), match.argmax(1)] == k) & (y_new == (k == 1)))[0][j]) for k, j in [(1, 3), (0, 5), (2, 7)]]
fig, axes = style.figure(3, 1, size=(10.6, 4.9))
for ax, i in zip(axes, show):
    ax.imshow(w[i][None], cmap=style.SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(range(T), [f"{NAMES[c]}\n{ACT[a]}" for c, a in zip(c_new[i], a_new[i])], fontsize=9)
    ax.tick_params(length=0)
    for j in range(T):
        ax.text(j, 0, style.fmt(w[i, j], 2), ha="center", va="center", fontsize=10, color="white" if w[i, j] > 0.45 else style.INK)
    prob = soft(head.forward(X_new[i:i + 1]))[0, 1]
    ax.set_title(f"Снова открыл: {NAMES[c_new[i, -1]]}. Вероятность покупки {style.pct(prob)}", fontsize=10.5)
    print(f"сессия {i}: город {NAMES[c_new[i, -1]]}, прошлое действие {ACT[a_new[i, match[i].argmax()]]}, прогноз {prob:.3f}, истина {p_new[i]:.2f}, вес {w[i, match[i].argmax()]:.3f}")
style.save(fig, IMG / "n12_map.png")

# %% [markdown]
# Верить ли этой картинке? Проверим, как в уроке К6: спрячем событие и посмотрим, изменится ли прогноз.


# %%
def hide(X, j):
    """Стирает событие j[i] в сессии i: на его месте нули."""
    Z = X.copy()
    Z[np.arange(len(X)), j] = 0
    return Z


base = soft(head.forward(X_new))[:, 1]
r = np.random.default_rng(0)
other = np.array([r.choice(np.flatnonzero(m == 0)) for m in match])
for name, j in [("с наибольшим весом", w[:, :-1].argmax(1)), ("случайное другое", other)]:
    print(f"спрятали событие {name}: прогноз изменился в среднем на {np.abs(soft(head.forward(hide(X_new, j)))[:, 1] - base).mean():.3f}")

# %% [markdown]
# ## 6. Порядок событий
#
# Без номера события внимание не знает, что было раньше. Проверим перестановкой — и на данных, где
# города повторяются и важно только последнее действие.

# %%
perm = np.r_[r.permutation(T - 1), T - 1]
blind = one_head(3)
Xb = one_hot(c_new[:500], a_new[:500], positions=False)
Xp = one_hot(c_new[:500], a_new[:500])
print(f"переставили прошлые события: без номеров выход изменился на {np.abs(blind.forward(Xb) - blind.forward(Xb[:, perm])).max():.1e}, с номерами — на {np.abs(blind.forward(Xp) - blind.forward(one_hot(c_new[:500][:, perm], a_new[:500][:, perm]))).max():.2f}")

n_rep = 10_000
c_r, a_r, _, y_r = make_sessions(n_rep, 20, repeat=True)
cv_r, av_r, _, yv_r = make_sessions(2000, 21, repeat=True)
cn_r, an_r, pn_r, yn_r = make_sessions(20_000, 22, repeat=True)
times = (cn_r[:, :-1] == cn_r[:, -1:]).sum(1)
print(f"повторы: нужный город встретился раньше в среднем {times.mean():.2f} раза, больше одного раза — у {np.mean(times > 1):.3f} сессий; потолок {np.maximum(pn_r, 1 - pn_r).mean():.3f}")
rep = {}
for name, build, pos in [("одна голова без номеров", one_head, False), ("одна голова с номерами", one_head, True), ("блок трансформера без номеров", transformer, False), ("блок трансформера с номерами", transformer, True)]:
    X, Xv, Xn = one_hot(c_r, a_r, pos), one_hot(cv_r, av_r, pos), one_hot(cn_r, an_r, pos)
    acc = []
    for s in range(2):
        net = train(build(s), X, y_r, Xv, yv_r, steps=4000, seed=s)
        acc.append(accuracy(net, Xn, yn_r))
    rep[name] = (np.mean(acc), net, Xn)
    print(f"{name:<32} параметров {count(net):>5}, верных ответов {np.mean(acc):.3f} ({', '.join(f'{v:.3f}' for v in acc)})")

net, Xn = rep["одна голова с номерами"][1:]
net.forward(Xn)
w = net.layers[1].w[:, 0, -1, :-1]
same = cn_r[:, :-1] == cn_r[:, -1:]
two = same.sum(1) == 2
order = np.argsort(~same[two], axis=1, kind="stable")[:, :2]
ww = np.take_along_axis(w[two], order, 1)
print(f"город встретился дважды ({two.sum()} сессий): вес раннего события {ww[:, 0].mean():.3f}, позднего {ww[:, 1].mean():.3f}")
gap = order[:, 1] - order[:, 0]
print("вес раннего события по расстоянию между ними: " + ", ".join(f"{g} — {ww[gap == g, 0].mean():.3f}" for g in (1, 2, 4, 6)))

# %%
fig, ax = style.figure(size=(8.8, 3.6))
names = list(rep)
top = np.maximum(pn_r, 1 - pn_r).mean()
for i, n in enumerate(names):
    ax.plot([0.6, rep[n][0]], [i, i], color=style.C1 if "с номерами" in n else style.GREY, lw=5, solid_capstyle="butt")
    ax.plot([rep[n][0]], [i], "o", color=style.C1 if "с номерами" in n else style.GREY, ms=11)
    style.label(ax, rep[n][0] + 0.006, i, style.pct(rep[n][0], 1))
ax.axvline(top, color=style.TRUTH, ls="--", lw=1.3)
style.label(ax, top + 0.003, -0.62, f"потолок {style.pct(top, 1)}")
ax.set_yticks(range(len(names)), names)
ax.set_ylim(len(names) - 0.5, -0.9)
ax.set_xlim(0.6, 0.9)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("верных ответов на новых сессиях")
ax.grid(axis="y", visible=False)
style.title(ax, "Когда города повторяются и важно последнее действие", "10 000 сессий в обучении, среднее по двум запускам")
style.save(fig, IMG / "n12_order.png")

# %% [markdown]
# ## 7. Зачем делить на корень из d
#
# Скалярное произведение двух случайных векторов растёт как √d. Без деления softmax при большом d
# выбирает одно событие почти наугад, и градиент через него исчезает.

# %%
r = np.random.default_rng(1)
DIMS = [1, 4, 16, 64, 256, 1024]
plain, scaled, g_plain, g_scaled = [], [], [], []
for d in DIMS:
    q, k = r.normal(size=(2000, 1, d)), r.normal(size=(2000, 9, d))
    s = (k * q).sum(2)
    for z, best, grad in [(s, plain, g_plain), (s / np.sqrt(d), scaled, g_scaled)]:
        a = soft(z)
        best.append(a.max(1).mean())
        grad.append((a * (1 - a)).sum(1).mean())              # размер производной весов по сходствам
    print(f"d = {d:>4}: разброс сходств {s.std():6.1f}; наибольший вес без деления {plain[-1]:.3f}, с делением {scaled[-1]:.3f}; производная без деления {g_plain[-1]:.3f}, с делением {g_scaled[-1]:.3f}")

fig, axes = style.figure(1, 2, size=(10.4, 3.9))
for ax, a, b, name, sub in [(axes[0], plain, scaled, "Наибольший вес внимания", "случайные векторы, 9 событий"), (axes[1], g_plain, g_scaled, "Чувствительность весов к сходствам", "сумма w·(1 − w): чем меньше, тем слабее градиент")]:
    ax.plot(DIMS, a, "o-", color=style.C2, label="без деления")
    ax.plot(DIMS, b, "o-", color=style.C1, label="с делением на √d")
    ax.set_xscale("log", base=4)
    ax.set_xticks(DIMS, [str(d) for d in DIMS])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_xlabel("длина векторов d")
    ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 1))
    style.title(ax, name, sub)
axes[0].legend(loc="upper left")
style.save(fig, IMG / "n12_scale.png")

# %% [markdown]
# ## 8. Маска: не подглядывать в будущее
#
# Если модель учится предсказывать каждое следующее событие, ей нельзя показывать то, что было потом.
# Причинная маска закрывает будущее. Проверим: изменим последние события и посмотрим на выходы первых.

# %%
r = np.random.default_rng(2)
x = r.normal(size=(1, 9, 16))
x2 = x.copy()
x2[0, 6:] = r.normal(size=(3, 16))
for causal in (False, True):
    layer = Attention(16, 2, np.random.default_rng(3), causal)
    d = np.abs(layer.forward(x) - layer.forward(x2))[0].max(1)
    print(f"маска {'есть' if causal else 'нет '}: изменили события 7–9, выходы событий 1–6 сдвинулись на {d[:6].max():.3f}")
print("пар событий: " + ", ".join(f"{n:,} событий — {n * n:,}".replace(",", " ") for n in (9, 1000, 100_000)))

# %% [markdown]
# ## 9. То же в PyTorch (необязательно)

# %%
try:
    import torch

    layer = Attention(16, 2, np.random.default_rng(3), causal=True)
    ref = torch.nn.MultiheadAttention(16, 2, bias=False, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.tensor(np.concatenate([layer.p[n].T for n in "QKV"])))
        ref.out_proj.weight.copy_(torch.tensor(layer.p["O"].T))
        t = torch.tensor(x)
        out, _ = ref(t, t, t, attn_mask=torch.triu(torch.ones(9, 9, dtype=torch.bool), 1))
    print("PyTorch: выход совпадает с нашим слоем:", bool(np.allclose(out.numpy(), layer.forward(x))))
except ImportError:
    print("PyTorch не установлен — ячейку можно пропустить (в Colab он есть).")

# %% [markdown]
# ## Задания
#
# 1. Поменяйте правило: важно не последнее, а первое действие с этим городом. Какие части модели придётся
#    менять? Что стало с весами раннего и позднего событий?
# 2. Сделайте плотную сеть на всей сессии шире (256 нейронов) при 3 000 сессий. Догнала ли она внимание?
# 3. Обучите голову внимания на сессиях из восьми событий, а проверьте на сессиях из пяти (первые три
#    сотрите нулями). Что стало с качеством? Почему плотной сети с этим было бы сложнее?
# 4. Уберите деление на √d в `Attention.forward` и `backward` и обучите `one_head` с d = 16 и d = 256.
#    Где разница заметна?
