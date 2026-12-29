"""Практика Н10. Остаточные связи.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n10.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н10. Остаточные связи
#
# Почему нельзя просто взять сеть поглубже? В этой практике мы:
# 1. проследим, как сигнал (вперёд) и градиент (назад) проходят через 50 слоёв без связей
#    и почему глубина возводит каждую мелкую неточность в степень;
# 2. напишем остаточный блок y = x + f(x) с обратным проходом и проверим его численно;
# 3. обучим сети глубины 2, 8 и 20 со связями и без на задаче «Чемодана» — прогнозе цены
#    билета — и сравним кривые обучения;
# 4. посмотрим, как ведёт себя качество при росте глубины.

# %%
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

from lib import style
from lib.nn import SGD, Dense, ReLU, Sequential, fit, mse, numerical_grad

style.setup()

# %% [markdown]
# ## 1. Сигнал и градиент по глубине
#
# Возьмём стопку из 50 слоёв ширины 64: каждый слой — плотный слой и ReLU. Подадим на вход
# 512 случайных векторов и посмотрим на средний размер (RMS — корень из среднего квадрата)
# сигнала после каждого слоя. Затем пустим сверху случайный градиент и посмотрим, какой он
# доходит до каждого слоя на обратном проходе.
#
# Веса инициализируем нормальным распределением с дисперсией σ² = k / n, где n — ширина
# слоя. При k = 2 это инициализация He из Н7: для ReLU она сохраняет средний размер сигнала.
# Сравним с k = 1 (чуть меньше) и k = 3 (чуть больше).

# %%
WIDTH, DEPTH_SIG, BATCH = 64, 50, 512
KS = [1, 2, 3]


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))


def plain_stack(depth, k, rng, width=WIDTH):
    """Стопка слоёв без связей: Dense → ReLU, веса N(0, k / n)."""
    blocks = []
    for _ in range(depth):
        d = Dense(width, width, rng)
        d.p["W"] = rng.normal(0, np.sqrt(k / width), size=(width, width))
        blocks.append(Sequential(d, ReLU()))
    return blocks


def trace(blocks, x, g_top_seed=0):
    """RMS сигнала после каждого блока и RMS градиента на входе каждого блока."""
    sig = [rms(x)]
    for b in blocks:
        x = b.forward(x)
        sig.append(rms(x))
    g = np.random.default_rng(g_top_seed).normal(size=x.shape)
    grad = [rms(g)]
    for b in reversed(blocks):
        g = b.backward(g)
        grad.append(rms(g))
    return np.array(sig), np.array(grad[::-1])          # grad[l] — градиент на входе блока l


x0 = np.random.default_rng(1).normal(size=(BATCH, WIDTH))
traces = {"без связей": {}, "со связями": {}}
for k in KS:
    traces["без связей"][k] = trace(plain_stack(DEPTH_SIG, k, np.random.default_rng(10 + k)), x0)
print(f"Стопка из {DEPTH_SIG} слоёв без связей, ширина {WIDTH}:")
for k in KS:
    sig, grad = traces["без связей"][k]
    print(f"  σ² = {k}/n: сигнал на выходе / на входе = {sig[-1] / sig[0]:.1e}; "
          f"множитель на слой ≈ {(sig[-1] / sig[1]) ** (1 / (DEPTH_SIG - 1)):.3f}; "
          f"градиент у первого слоя / у последнего = {grad[0] / grad[-1]:.1e}")
print("Теоретический множитель на слой sqrt(k/2):", [round(float(np.sqrt(k / 2)), 3) for k in KS])

# %% [markdown]
# Каждый слой умножает размер сигнала примерно на одно и то же число √(k/2). Пятьдесят слоёв —
# это множитель в пятидесятой степени: 0,707⁵⁰ — сигнал исчезает, 1,22⁵⁰ — взрывается.
# То же происходит с градиентом на обратном проходе. Инициализация He (k = 2) ставит
# множитель ровно в 1 — сеть живёт на лезвии ножа.
#
# ## 2. Остаточный блок: y = x + f(x)
#
# Блок не заменяет вход, а прибавляет к нему поправку f(x). Обратный проход следует из правила
# суммы: dy/dx = 1 + df/dx, поэтому градиент входа = градиент выхода + градиент через f.
# Даже если ветка f почти ничего не пропускает, градиент проходит по «прямому проводу».
#
# Ветку инициализируем так, чтобы в начале она была маленькой: веса её плотного слоя
# умножаем на 1/√(число блоков). Тогда в начале обучения каждый блок близок к тождеству.


# %%
class Residual:
    """Остаточный блок: y = x + f(x), где f — последовательность слоёв."""

    def __init__(self, *layers):
        self.f = Sequential(*layers)

    def forward(self, x):
        return x + self.f.forward(x)

    def backward(self, gy):
        return gy + self.f.backward(gy)          # прямой провод + градиент через ветку

    def params(self):
        return self.f.params()


class Net(Sequential):
    """Sequential, который собирает параметры и из вложенных остаточных блоков."""

    def params(self):
        out = []
        for layer in self.layers:
            if hasattr(layer, "params"):
                out += layer.params()
            elif getattr(layer, "p", None):
                out.append((layer.p, layer.g))
        return out


def residual_stack(depth, k, rng, width=WIDTH):
    """Стопка остаточных блоков x + W·ReLU(x); веса ветки N(0, k / n) × 1/√depth."""
    blocks = []
    for _ in range(depth):
        d = Dense(width, width, rng)
        d.p["W"] = rng.normal(0, np.sqrt(k / width), size=(width, width)) / np.sqrt(depth)
        blocks.append(Residual(ReLU(), d))
    return blocks


# Проверка обратного прохода численно: маленький блок, потери = Σ y · G
rc = np.random.default_rng(0)
blk = Residual(Dense(5, 5, rc), ReLU(), Dense(5, 5, rc))
xc, G = rc.normal(size=(4, 5)), rc.normal(size=(4, 5))
loss_b = lambda: float(np.sum(blk.forward(xc) * G))
blk.forward(xc)
gx = blk.backward(G)
print("Остаточный блок, макс. разница ручного и численного градиента:",
      f"вход {np.abs(gx - numerical_grad(loss_b, xc)).max():.1e},",
      f"веса {np.abs(blk.f.layers[0].g['W'] - numerical_grad(loss_b, blk.f.layers[0].p['W'])).max():.1e}")

for k in KS:
    traces["со связями"][k] = trace(residual_stack(DEPTH_SIG, k, np.random.default_rng(10 + k)), x0)
print(f"\nСтопка из {DEPTH_SIG} остаточных блоков:")
for k in KS:
    sig, grad = traces["со связями"][k]
    print(f"  σ² = {k}/n: сигнал на выходе / на входе = {sig[-1] / sig[0]:.2f}; "
          f"градиент у первого слоя / у последнего = {grad[0] / grad[-1]:.2f}")

# Что будет, если не уменьшать ветку: веса ветки N(0, 2/n) без множителя 1/√depth
unscaled = residual_stack(DEPTH_SIG, 2 * DEPTH_SIG, np.random.default_rng(12))   # k·depth компенсирует деление на √depth
sig_u, grad_u = trace(unscaled, x0)
print(f"  без множителя 1/√глубины (σ² = 2/n): сигнал на выходе / на входе = {sig_u[-1] / sig_u[0]:.1e}, "
      f"множитель на блок ≈ {(sig_u[-1] / sig_u[0]) ** (1 / DEPTH_SIG):.3f}")

# %%
fig, axes = style.figure(2, 2, size=(10, 6.4), sharex=True, sharey="row")
cols = {1: style.C1, 2: style.C2, 3: style.C3}
layers_x = np.arange(DEPTH_SIG + 1)
for j, kind in enumerate(["без связей", "со связями"]):
    for i, what in enumerate(["сигнал вперёд", "градиент назад"]):
        ax = axes[i, j]
        for k in KS:
            vals = traces[kind][k][i]
            ax.plot(layers_x, vals, color=cols[k])
            # прямые подписи: у сигнала — справа (на выходе), у градиента — слева (у первого слоя)
            if j == 1:
                continue
            if i == 0:
                style.label(ax, DEPTH_SIG + 1.5, vals[-1], f"σ² = {k}/n")
            else:
                style.label(ax, -1.5, vals[0], f"σ² = {k}/n", ha="right")
        if j == 1:
            ends = [traces[kind][k][i][-1 if i == 0 else 0] for k in KS]
            style.label(ax, DEPTH_SIG + 1.5 if i == 0 else -1.5, float(np.max(ends)) * 1.6,
                        "все три σ²", ha="left" if i == 0 else "right", va="bottom")
        ax.set_yscale("log")
        ax.set_xlim(-12, DEPTH_SIG + 12)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_title(f"{what}, {kind}", fontsize=10.5, loc="left")
        if j == 0:
            ax.set_ylabel("RMS")
        if i == 1:
            ax.set_xlabel("номер слоя")
fig.suptitle("Размер сигнала и градиента по слоям сети глубины 50", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, f"Ширина {WIDTH}, 512 случайных входов, веса N(0, σ²). Со связями — блоки x + W·ReLU(x), "
                "веса ветки дополнительно умножены на 1/√50. Шкала y логарифмическая.")
style.save(fig, IMG / "n10_signal.png")

# %% [markdown]
# Без связей три линии расходятся веером: множитель на слой возводится в степень глубины.
# Со связями все три остаются в пределах нескольких раз — каждый блок лишь немного поправляет
# сигнал, а градиент всегда проходит по прямому проводу.
#
# ## 3. Эксперимент: сети глубины 2, 8 и 20
#
# Задача «Чемодана»: прогноз цены билета (логарифм цены относительно базовой для направления)
# по признакам поиска. Механизм задан явно: цена растёт к дате вылета и с загрузкой рейса,
# зависит от дня недели и популярности направления, есть взаимодействия и шум.

# %%


def make_prices(n, seed):
    r = np.random.default_rng(seed)
    lead = r.uniform(0, 1, n)                     # глубина бронирования: доля от 120 дней
    load = r.uniform(0, 1, n)                     # загрузка рейса на момент поиска
    dow = r.integers(0, 7, n)                     # день недели вылета
    pop = r.normal(0, 1, n)                       # популярность направления (стандартизованная)
    X = np.c_[lead, load, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), pop]
    log_price = (0.5 * np.exp(-8 * lead)                       # дорожает в последние дни
                 + 0.25 * np.sin(3 * np.pi * lead)               # «окна» дешёвых тарифов
                 + 0.6 * load ** 2 + 0.25 * load * pop           # загрузка, сильнее на популярных
                 + 0.15 * np.cos(2 * np.pi * dow / 7) * (1 + pop)
                 + 0.2 * np.tanh(2 * pop))
    return X, log_price


X_raw, f_tr = make_prices(2000, 1)
Xv_raw, f_va = make_prices(2000, 2)
mu, sd = X_raw.mean(axis=0), X_raw.std(axis=0)
X_tr, X_va = (X_raw - mu) / sd, (Xv_raw - mu) / sd
f_mu, f_sd = f_tr.mean(), f_tr.std()
NOISE = 0.3                                              # шум в стандартизованных единицах цены
y_tr = ((f_tr - f_mu) / f_sd + np.random.default_rng(3).normal(0, NOISE, len(f_tr)))[:, None]
y_va = ((f_va - f_mu) / f_sd + np.random.default_rng(4).normal(0, NOISE, len(f_va)))[:, None]
print(f"Обучение {X_tr.shape}, валидация {X_va.shape}; дисперсия цели {y_tr.var():.2f}, "
      f"неустранимый шум {NOISE ** 2:.2f}")

# %% [markdown]
# Сеть: входной слой 5 → 32, затем `depth` скрытых слоёв 32 → 32, выходной слой 32 → 1.
# Без связей скрытый слой — ReLU → Dense; со связями — остаточный блок x + Dense(ReLU(x)).
# Число параметров одинаковое. Оптимизатор — SGD с моментумом 0,9 и шагом 0,01, пакет 200,
# 80 эпох. Инициализация — He (k = 2, как в Н7) и чуть меньшая k = 1.


# %%
def make_net(depth, residual, k, seed, width=32, n_in=5):
    rng = np.random.default_rng(seed)

    def dense(a, b, branch=False):
        d = Dense(a, b, rng)
        d.p["W"] = rng.normal(0, np.sqrt(k / a), size=(a, b)) / (np.sqrt(depth) if branch else 1)
        return d

    layers = [dense(n_in, width)]
    for _ in range(depth):
        if residual:
            layers.append(Residual(ReLU(), dense(width, width, branch=True)))
        else:
            layers += [ReLU(), dense(width, width)]
    layers += [ReLU(), dense(width, 1)]
    return Net(*layers)


EPOCHS = 80
DEPTHS = [2, 8, 20]
curves, final = {}, {}
t0 = time.time()
for k in [2, 1]:
    for depth in DEPTHS:
        for res in [False, True]:
            net = make_net(depth, res, k, seed=7)
            h = fit(net, X_tr, y_tr, mse, SGD(lr=0.01, momentum=0.9), epochs=EPOCHS, batch_size=200,
                    seed=1, X_val=X_va, y_val=y_va)
            n_par = sum(v.size for p, _ in net.params() for v in p.values())   # после обучения градиенты уже есть
            curves[(k, depth, res)] = h
            final[(k, depth, res)] = (h["train"][-1], h["val"][-1], n_par,
                                      next((e + 1 for e, v in enumerate(h["train"]) if v < 0.5), None))
print(f"12 обучений заняли {time.time() - t0:.0f} с")
print(f"\n k  глубина  связи   параметров  train@10   train@{EPOCHS}   val@{EPOCHS}   эпоха, когда train < 0,5")
for (k, depth, res), (tr, va, n_par, e05) in final.items():
    h = curves[(k, depth, res)]
    print(f" {k}  {depth:6d}   {'да ' if res else 'нет'}   {n_par:9d}   {h['train'][9]:7.3f}   {tr:8.3f}  {va:7.3f}  {e05}")

# %%
fig, axes = style.figure(2, 3, size=(10, 6.0), sharex=True, sharey=True)
ep = np.arange(1, EPOCHS + 1)
for i, k in enumerate([2, 1]):
    for j, depth in enumerate(DEPTHS):
        ax = axes[i, j]
        hp, hr = curves[(k, depth, False)]["train"], curves[(k, depth, True)]["train"]
        ax.plot(ep, hp, color=style.C2)
        ax.plot(ep, hr, color=style.C1)
        ax.axhline(NOISE ** 2, color=style.TRUTH, lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_title(f"глубина {depth}, σ² = {k}/n" + (" (He)" if k == 2 else ""), fontsize=10.5, loc="left")
        if j == 0:
            ax.set_ylabel("MSE на обучении")
        if i == 1:
            ax.set_xlabel("эпоха")
        ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2 if v < 1 else 0))
axes[1, 2].text(25, 1.15, "без связей",
                color=style.INK, fontsize=9.5, ha="left", va="bottom")
axes[1, 2].text(45, 0.074, "со связями",
                color=style.INK, fontsize=9.5, ha="left", va="top")
axes[0, 0].text(EPOCHS * 0.97, NOISE ** 2 * 0.9, "шум данных", color=style.INK2, fontsize=9, ha="right", va="top")
fig.suptitle("Кривые обучения сетей глубины 2, 8 и 20 без связей и со связями", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Оранжевая линия — без связей, синяя — со связями. Ширина 32, 2 000 объектов, SGD с моментумом 0,9, "
                "шаг 0,01, пакет 200. Пунктир — дисперсия шума 0,09: ниже на обучении — уже запоминание.")
style.save(fig, IMG / "n10_curves.png")

# %% [markdown]
# ## 4. Глубина при одинаковом бюджете обучения
#
# Зафиксируем бюджет — 40 эпох — и будем увеличивать глубину: 1, 2, 4, 8, 16, 32 скрытых слоя.
# Инициализация k = 1. Что происходит с ошибкой на валидации?

# %%
SWEEP = [1, 2, 4, 8, 16, 32]
sweep = {False: [], True: []}
t0 = time.time()
for res in [False, True]:
    for depth in SWEEP:
        net = make_net(depth, res, 1, seed=7)
        h = fit(net, X_tr, y_tr, mse, SGD(lr=0.01, momentum=0.9), epochs=40, batch_size=200,
                seed=1, X_val=X_va, y_val=y_va)
        sweep[res].append(h["val"][-1])
print(f"Перебор глубины занял {time.time() - t0:.0f} с")
print("глубина:        ", SWEEP)
print("без связей, val:", [round(v, 3) for v in sweep[False]])
print("со связями, val:", [round(v, 3) for v in sweep[True]])

fig, ax = style.figure(size=(8, 3.8))
ax.plot(SWEEP, sweep[False], color=style.C2, marker="o")
ax.plot(SWEEP, sweep[True], color=style.C1, marker="o")
ax.axhline(NOISE ** 2, color=style.TRUTH, lw=1, ls=":")
style.label(ax, SWEEP[-1] * 1.08, sweep[False][-1], "без связей")
style.label(ax, SWEEP[-1] * 1.08, sweep[True][-1], "со связями")
style.label(ax, 1, NOISE ** 2 * 1.12, "шум данных: 0,09 — лучше не бывает", color=style.INK2, va="bottom")
ax.set_xscale("log", base=2)
ax.set_xticks(SWEEP, [str(s) for s in SWEEP])
ax.set_xlim(0.8, 60)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.set_xlabel("число скрытых слоёв")
ax.set_ylabel("MSE на валидации")
style.title(ax, "Ошибка на валидации после 40 эпох в зависимости от глубины",
            "σ² = 1/n, ширина 32, SGD с моментумом 0,9, шаг 0,01; 2 000 объектов валидации")
style.save(fig, IMG / "n10_depth.png")

# %% [markdown]
# Без связей глубина сначала помогает, потом мешает: при том же бюджете обучения глубокая
# сеть не успевает сдвинуться с места. Со связями лишние слои почти ничего не стоят: блок,
# которому нечего добавить, остаётся близок к тождеству.
#
# ## 5. Связь с трансформерами
#
# Блок трансформера — две остаточные связи подряд: x ← x + Attention(Norm(x)), затем
# x ← x + MLP(Norm(x)). Через десятки таких блоков проходит «остаточный поток» — тот самый
# прямой провод, к которому каждый блок прибавляет свою поправку. Без него модели глубиной
# в десятки блоков не обучались бы.
#
# ## 6. Необязательно: то же в PyTorch
#
# Если PyTorch установлен, проверим правило обратного прохода y = x + f(x) с помощью autograd.

# %%
try:
    import torch

    torch.manual_seed(0)
    lin = torch.nn.Linear(5, 5)
    xt = torch.randn(4, 5, requires_grad=True)
    yt = xt + lin(torch.relu(xt))
    yt.backward(torch.ones_like(yt))
    with torch.no_grad():
        manual = 1 + (torch.ones(4, 5) @ lin.weight) * (xt > 0)
    print("PyTorch: градиент входа совпадает с 1 + градиент через ветку:",
          bool(torch.allclose(xt.grad, manual)))
except ImportError:
    print("PyTorch не установлен — ячейку можно пропустить (в Colab он есть).")

# %% [markdown]
# ## Задания
#
# 1. Повторите раздел 1 для глубины 10 и 100. Как меняется «коридор» допустимых k без связей?
# 2. Уберите множитель 1/√глубины у весов ветки и повторите раздел 1 со связями. Что случилось
#    с сигналом и почему в настоящих сетях ветку делают маленькой или ставят нормализацию?
# 3. Замените SGD на Adam с шагом 0,003 в эксперименте раздела 3 при k = 1. Насколько Adam
#    помогает сети без связей и почему (вспомните Н5: Adam нормирует шаг по каждому параметру)?
# 4. Инициализируйте последний слой каждой ветки нулями. Чему равна сеть в начале обучения
#    и учится ли она?
