"""Практика Н9. Сигналы и свёртки.

Запуск из корня репозитория: python course/tracks/nn/practice/practice_n9.py
Рисунки сохраняются в course/tracks/nn/images/.
"""

# %% [markdown]
# # Н9. Сигналы и свёртки
#
# Ежедневные бронирования направления «Чемодана» — это сигнал: тензор ранга 1, где ось —
# время. В нём есть недельный ритм, шум, сдвиги уровня и редкие аномальные дни: всплески
# (ошибка цены, промо, боты) и провалы (сбой оплаты). Задача — находить аномальные дни.
#
# В этой практике мы:
# 1. представим ряд метрики как тензор и посчитаем корреляцию с фильтром руками;
# 2. соберём три фильтра — сглаживание, разность и детектор всплеска — и банк фильтров;
# 3. напишем свёрточный слой 1D с обратным проходом и проверим градиенты численно;
# 4. обучим маленькую свёрточную сеть находить аномальные дни и посмотрим, что выучили фильтры.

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
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from lib import style
from lib.nn import Adam, ReLU, Sequential, fit, numerical_grad, softmax, softmax_ce

style.setup()

# %% [markdown]
# ## 1. Ряд метрики как сигнал
#
# Механизм данных задан явно. У направления есть базовый уровень броней в день, недельный
# профиль (в начале недели бронируют чаще, в субботу — реже), медленный тренд, шум и
# иногда сдвиг уровня (добавили рейс — бронирований стало больше навсегда; это **не**
# аномалия). Аномальный день умножает бронирования: всплеск — в 1,5–2,3 раза, провал — до
# 0,3–0,65 от обычного.

# %%
WEEK = np.array([1.12, 1.10, 1.05, 1.02, 0.96, 0.80, 0.95])   # пн … вс: относительный спрос
DAYS = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]


def make_route(r, n_days=112, base=None, week_amp=None, anomalies=None, shift=None):
    """Бронирования одного направления за n_days дней и множители аномальных дней (1 — обычный день).

    anomalies — словарь {день: множитель}; если None, аномалии ставятся случайно (~2,5% дней).
    shift — (день, множитель) сдвига уровня; если None, сдвиг случается в 30% рядов.
    """
    t = np.arange(n_days)
    base = base if base is not None else float(np.exp(r.normal(np.log(300), 0.8)))
    week_amp = week_amp if week_amp is not None else r.uniform(0.5, 2.0)
    level = base * np.exp(r.uniform(-0.1, 0.1) * t / n_days)            # медленный тренд ±10%
    if shift is None and r.random() < 0.3:
        shift = (int(r.integers(14, n_days - 14)), r.uniform(0.75, 1.35))
    if shift is not None:
        level = level * np.where(t >= shift[0], shift[1], 1.0)
    season = 1 + week_amp * (WEEK[t % 7] - 1)                          # недельный ритм
    mult = np.ones(n_days)
    if anomalies is None:
        days = np.flatnonzero(r.random(n_days) < 0.025)
        spikes = r.random(len(days)) < 0.5
        mult[days] = np.where(spikes, r.uniform(1.5, 2.3, len(days)), r.uniform(0.3, 0.65, len(days)))
    else:
        for d, m in anomalies.items():
            mult[d] = m
    lam = level * season * mult * np.exp(r.normal(0, 0.05, n_days))  # сверх Пуассона: ±5% дневного шума
    y = r.poisson(lam).astype(float)
    return y, mult


# Витрина: «Москва — Сочи», 26 недель с понедельника, аномалии и сдвиг уровня известны
r = np.random.default_rng(9)
SHOW_ANOM = {38: 1.9, 73: 0.45, 117: 2.1, 151: 0.55}
sochi, sochi_mult = make_route(r, n_days=182, base=420, week_amp=1.6, anomalies=SHOW_ANOM, shift=(98, 1.25))
sochi_lab = (sochi_mult != 1).astype(int)
print("Форма сигнала:", sochi.shape, "| ранг:", sochi.ndim)
print("Первые 14 дней:", sochi[:14].astype(int).tolist())
print(f"Среднее броней в день: {sochi.mean():.0f}; аномальные дни: {sorted(SHOW_ANOM)}; сдвиг уровня с дня 98 (+25%)")

# %%
t = np.arange(len(sochi))
fig, ax = style.figure(size=(10, 3.8))
ax.plot(t, sochi, color=style.C1, lw=1.4)
ax.scatter(t[sochi_lab == 1], sochi[sochi_lab == 1], s=60, facecolor="none", edgecolor=style.TRUTH, lw=1.4, zorder=3)
for d in SHOW_ANOM:
    kind = "всплеск" if SHOW_ANOM[d] > 1 else "провал"
    style.label(ax, d + 2.5, sochi[d], f"{kind}, день {d}", va="center")
ax.axvline(98, color=style.GREY, lw=1.2, ls="--")
style.label(ax, 99.5, 40, "с дня 98 добавили рейс: уровень +25%", color=style.INK2, va="bottom")
ax.set_xlabel("день")
ax.set_ylabel("бронирований в день")
ax.set_ylim(0, sochi.max() * 1.08)
style.title(ax, "Ежедневные бронирования направления Москва — Сочи",
            "182 дня с понедельника; кружки — аномальные дни, известные в симуляции")
style.note(fig, "Данные синтетические: недельный профиль, тренд, шум Пуассона, сдвиг уровня и четыре аномалии заданы в коде.")
style.save(fig, IMG / "n9_series.png")

# %% [markdown]
# ## 2. Корреляция с фильтром руками
#
# Фильтр — короткий вектор весов w длины L. Отклик в момент t — взвешенная сумма
# L соседних значений сигнала: out[t] = w[0]·x[t] + w[1]·x[t+1] + … + w[L−1]·x[t+L−1].
# Фильтр скользит по сигналу; на выходе на L − 1 точек меньше («valid»).


# %%
def corr1d_loop(x, w):
    """Корреляция с фильтром двумя циклами — ровно по определению."""
    L = len(w)
    out = np.zeros(len(x) - L + 1)
    for t in range(len(out)):
        for k in range(L):
            out[t] += w[k] * x[t + k]
    return out


def corr1d(x, w):
    """То же без циклов: все окна длины L сразу, затем скалярное произведение с фильтром."""
    return sliding_window_view(x, len(w)) @ w


w_avg = np.ones(7) / 7
a = corr1d_loop(sochi, w_avg)
b = corr1d(sochi, w_avg)
c = pd.Series(sochi).rolling(7).mean().to_numpy()[6:]      # привычное скользящее среднее
d = np.convolve(sochi, w_avg[::-1], mode="valid")            # свёртка «по учебнику» с перевёрнутым фильтром
print("Цикл vs окна:            ", f"{np.abs(a - b).max():.1e}")
print("Окна vs pandas rolling(7):", f"{np.abs(b - c).max():.1e}")
print("Окна vs np.convolve(перевёрнутый фильтр):", f"{np.abs(b - d).max():.1e}")
w_asym = np.array([-1.0, 0.0, 2.0])
print("Несимметричный фильтр [−1, 0, 2]: корреляция и np.convolve без переворота совпадают?",
      np.allclose(corr1d(sochi, w_asym), np.convolve(sochi, w_asym, mode="valid")))

# %% [markdown]
# Скользящее среднее из pandas — это корреляция с фильтром [1/7, …, 1/7]. Математическая
# свёртка переворачивает фильтр; в нейросетях слой называют свёрточным, но считают
# корреляцию без переворота. Для обучаемого фильтра разницы нет: сеть выучит его сразу
# «в нужную сторону».
#
# ## 3. Три фильтра
#
# - **сглаживание** [1/7 × 7] — среднее за неделю, убирает недельный ритм и шум;
# - **недельная разность** [−1, 0, 0, 0, 0, 0, 0, 1] — день минус тот же день неделю назад;
# - **детектор всплеска** длины 15: центр с весом 1, тот же день недели неделей раньше и
#   неделей позже — с весами −0,5. Ритм недели и медленный тренд гасятся, одиночный выброс — нет.

# %%
FILTERS = {
    "сглаживание: среднее за 7 дней": np.ones(7) / 7,
    "недельная разность: день минус день неделю назад": np.r_[-1.0, np.zeros(6), 1.0],
    "детектор всплеска: день минус соседние недели": np.r_[-0.5, np.zeros(6), 1.0, np.zeros(6), -0.5],
}
responses = {}
for name, w in FILTERS.items():
    out = corr1d(sochi, w)
    # выход «valid» короче сигнала; привязываем отклик к последнему дню окна (разность)
    # или к центру окна (симметричные фильтры)
    lag = len(w) - 1 if "разность" in name else (len(w) - 1) // 2
    responses[name] = (np.arange(len(out)) + lag, out)

det_t, det = responses["детектор всплеска: день минус соседние недели"]
anom_in = [dd for dd in SHOW_ANOM if dd in set(det_t)]
normal_mask = ~np.isin(det_t, list(SHOW_ANOM))
print("\nДетектор всплеска на аномальных днях:", {dd: round(float(det[det_t == dd][0])) for dd in anom_in})
print(f"Детектор на обычных днях: от {det[normal_mask].min():.0f} до {det[normal_mask].max():.0f}, "
      f"стандартное отклонение {det[normal_mask].std():.0f}")
naive = sochi[3:-3] - corr1d(sochi, np.ones(7) / 7)
naive_t = np.arange(3, len(sochi) - 3)
nm = ~np.isin(naive_t, list(SHOW_ANOM))
print(f"Наивное «день минус среднее за неделю» на обычных днях: от {naive[nm].min():.0f} до {naive[nm].max():.0f}, "
      f"стандартное отклонение {naive[nm].std():.0f}")

# %%
fig, axes = style.figure(3, 2, size=(10, 7.2), gridspec_kw={"width_ratios": [1, 4]})
for row, (name, w) in enumerate(FILTERS.items()):
    axf, axr = axes[row]
    axf.bar(np.arange(len(w)), w, color=style.C2, width=0.7)
    axf.axhline(0, color=style.GREY, lw=0.8)
    axf.set_xticks([0, len(w) - 1])
    dec = 2 if np.abs(w).max() < 0.5 else 1
    if dec == 2:
        axf.set_yticks([0, 0.05, 0.10, 0.15])
    axf.yaxis.set_major_formatter(lambda v, _, d=dec: style.fmt(v, d))
    axf.set_title("веса фильтра", fontsize=10, loc="left")
    tt, out = responses[name]
    axr.plot(tt, out, color=style.C1, lw=1.3)
    if "сглаживание" in name:
        axr.plot(t, sochi, color=style.GREY, lw=0.8, zorder=0)
    else:
        axr.axhline(0, color=style.GREY, lw=0.8)
    for dd in SHOW_ANOM:
        axr.axvline(dd, color=style.TRUTH, lw=0.8, ls=":")
    axr.set_xlim(0, len(sochi))
    axr.set_title(name, fontsize=10.5, loc="left")
axes[2, 1].set_xlabel("день")
axes[2, 0].set_xlabel("позиция в фильтре")
fig.suptitle("Отклик трёх фильтров на ряд бронирований Москва — Сочи", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Серая линия в верхней панели — исходный ряд. Точечные вертикали — аномальные дни, известные в симуляции.")
style.save(fig, IMG / "n9_filters.png")

# %% [markdown]
# Сглаживание прячет аномалии вместе с шумом: это фильтр для тренда, а не для выбросов.
# Недельная разность убирает ритм недели, но каждая аномалия даёт два пика — в свой день
# и через неделю, когда сравнивают уже с ней. Детектор всплеска даёт один чистый пик вверх
# или вниз, а сдвиг уровня на день 98 превращает в короткую ступеньку.
#
# ## 4. Банк фильтров — тоже тензор
#
# Положим K фильтров одной длины в матрицу (K, L). Применённые к одному сигналу, они дают
# K откликов — тензор (K, T − L + 1). К пакету из N рядов — тензор (N, K, T − L + 1).
# Это и есть выход свёрточного слоя: для каждого момента времени K признаков.

# %%
bank = np.stack([np.r_[np.zeros(4), np.ones(7) / 7, np.zeros(4)],      # сглаживание, дополнено нулями до 15
                 np.r_[np.zeros(7), -1.0, np.zeros(6), 1.0],                # недельная разность
                 np.r_[-0.5, np.zeros(6), 1.0, np.zeros(6), -0.5]])         # детектор всплеска
win = sliding_window_view(sochi, 15)                       # (T', 15) — все окна
maps = win @ bank.T                                        # (T', K)
batch = np.stack([make_route(np.random.default_rng(s), n_days=182)[0] for s in range(5)])
maps_batch = np.einsum("ntl,kl->nkt", sliding_window_view(batch, 15, axis=1), bank)
print("Банк фильтров:", bank.shape, "| один ряд:", sochi.shape, "→", maps.T.shape,
      "| пакет:", batch.shape, "→", maps_batch.shape)

# %% [markdown]
# ## 5. Свёрточный слой и его обратный проход
#
# Обучаемый слой: вход x формы (N, C, T) — N рядов, C каналов; веса W формы (K, C, L)
# и смещения b длины K. Выход y[n, k, t] = Σ_c Σ_l W[k, c, l] · x[n, c, t + l] + b[k].
#
# Обратный проход — то же правило, что у плотного слоя из Н6: градиент по весу — это сумма
# «градиент выхода × вход, который этот вес умножал», градиент по входу — сумма
# «градиент выхода × вес» по всем окнам, куда попал этот вход. В `course/lib/nn.py`
# свёрточного слоя нет, поэтому пишем его здесь, в том же интерфейсе (p, g, forward, backward).


# %%
class Conv1D:
    """Свёрточный слой 1D: x (N, C, T) → y (N, K, T − L + 1)."""

    def __init__(self, c_in: int, c_out: int, length: int, rng: np.random.Generator):
        scale = np.sqrt(2.0 / (c_in * length))                 # инициализация He, как у Dense
        self.p = {"W": rng.normal(0, scale, size=(c_out, c_in, length)), "b": np.zeros(c_out)}

    def forward(self, x):
        self.x = x
        self.win = sliding_window_view(x, self.p["W"].shape[2], axis=2)   # (N, C, T', L)
        return np.einsum("nctl,kcl->nkt", self.win, self.p["W"]) + self.p["b"][None, :, None]

    def backward(self, gy):
        W = self.p["W"]
        # вес W[k, c, l] умножал x[n, c, t + l] во всех окнах t
        self.g = {"W": np.einsum("nkt,nctl->kcl", gy, self.win), "b": gy.sum(axis=(0, 2))}
        # вход x[n, c, t + l] попал в окно t на позицию l: собираем градиент по всем окнам
        gx = np.zeros_like(self.x)
        n_out = gy.shape[2]
        for l in range(W.shape[2]):
            gx[:, :, l:l + n_out] += np.einsum("nkt,kc->nct", gy, W[:, :, l])
        return gx


# Проверка градиентов численно: маленький слой, случайные данные, потери = Σ y · G
rc = np.random.default_rng(0)
conv = Conv1D(2, 3, 5, rc)
xc = rc.normal(size=(4, 2, 20))
G = rc.normal(size=(4, 3, 16))
loss_c = lambda: float(np.sum(conv.forward(xc) * G))
conv.forward(xc)
gx = conv.backward(G)
errs = {
    "W": np.abs(conv.g["W"] - numerical_grad(loss_c, conv.p["W"])).max(),
    "b": np.abs(conv.g["b"] - numerical_grad(loss_c, conv.p["b"])).max(),
    "x": np.abs(gx - numerical_grad(loss_c, xc)).max(),
}
print("Максимальная разница ручного и численного градиента:", {k: f"{v:.1e}" for k, v in errs.items()})

# %% [markdown]
# ## 6. Обучаем детектор аномальных дней
#
# Обучающие данные — 400 направлений по 112 дней (16 недель), валидация — 100, тест — 200.
# Вход сети — логарифм бронирований минус его среднее по ряду: так всплеск ×2 выглядит
# одинаково и на направлении со 100 бронями в день, и на направлении с 2 000.
#
# Сеть: свёрточный слой (8 фильтров длины 15, видит ±7 дней) → ReLU → свёрточный слой
# с фильтрами длины 1 (8 каналов → 2 логита: «обычный день», «аномалия») для каждого дня.
# Потери — кросс-энтропия по всем дням (Н7). Первые и последние 7 дней ряда сеть не оценивает:
# окну не хватает соседей.

# %%
L_FILT, N_FILT, N_DAYS = 15, 8, 112
HALF = L_FILT // 2


def make_set(n_routes, seed):
    rr = np.random.default_rng(seed)
    ys, mults = zip(*[make_route(rr, n_days=N_DAYS) for _ in range(n_routes)])
    ys, mults = np.array(ys), np.array(mults)
    labs = (mults != 1).astype(int)
    x = np.log(ys + 1)
    x = x - x.mean(axis=1, keepdims=True)
    return x[:, None, :], labs[:, HALF:N_DAYS - HALF], ys, labs, mults


X_tr, Y_tr, raw_tr, _, _ = make_set(400, 101)
X_va, Y_va, _, _, _ = make_set(100, 102)
X_te, Y_te, raw_te, lab_te, mult_te = make_set(200, 103)
print("Обучение:", X_tr.shape, "метки:", Y_tr.shape, f"доля аномальных дней {Y_tr.mean():.1%}")
print("Тест:", X_te.shape, f"аномальных дней {int(Y_te.sum())} из {Y_te.size}")


def seq_ce(logits, y):
    """Кросс-энтропия по каждому дню: логиты (N, 2, T'), метки (N, T')."""
    n, k, tt = logits.shape
    loss, g = softmax_ce(logits.transpose(0, 2, 1).reshape(-1, k), y.reshape(-1))
    return loss, g.reshape(n, tt, k).transpose(0, 2, 1)


rm = np.random.default_rng(5)
model = Sequential(Conv1D(1, N_FILT, L_FILT, rm), ReLU(), Conv1D(N_FILT, 2, 1, rm))
hist = fit(model, X_tr, Y_tr, seq_ce, Adam(lr=0.01), epochs=60, batch_size=40, seed=1,
           X_val=X_va, y_val=Y_va)
print(f"Потери: старт обучения {hist['train'][0]:.3f}, конец {hist['train'][-1]:.3f}; "
      f"валидация в конце {hist['val'][-1]:.3f}")


def predict_proba(x):
    z = model.forward(x)
    n, k, tt = z.shape
    return softmax(z.transpose(0, 2, 1).reshape(-1, k))[:, 1].reshape(n, tt)


# %%
fig, ax = style.figure(size=(8, 3.6))
ep = np.arange(1, len(hist["train"]) + 1)
ax.plot(ep, hist["train"], color=style.C1)
ax.plot(ep, hist["val"], color=style.C2)
up = hist["val"][-1] > hist["train"][-1]
style.label(ax, ep[-1] + 0.8, hist["train"][-1], "обучение", va="top" if up else "bottom")
style.label(ax, ep[-1] + 0.8, hist["val"][-1], "валидация", va="bottom" if up else "top")
ax.set_xlim(0, ep[-1] + 10)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(lambda v, _: style.fmt(v, 2))
ax.set_xlabel("эпоха")
ax.set_ylabel("кросс-энтропия по дням")
style.title(ax, "Кривые обучения свёрточного детектора аномальных дней",
            "400 рядов по 112 дней; 8 фильтров длины 15; Adam, шаг 0,01, пакет 40")
style.save(fig, IMG / "n9_training.png")

# %% [markdown]
# Сравним сеть с двумя правилами на тестовых рядах. Порог каждого правила подбираем на
# обучающих рядах — по лучшему F1 (среднее гармоническое полноты и точности):
#
# - «день минус среднее за неделю»: |x[t] − среднее x за 7 дней вокруг| > порога;
# - «детектор всплеска»: |отклик фильтра из раздела 3| > порога (на логарифме);
# - сеть: вероятность аномалии > 0,5.


# %%
def rule_scores(x):
    xs = x[:, 0, :]
    avg = np.einsum("ntl,l->nt", sliding_window_view(xs, 7, axis=1), np.ones(7) / 7)[:, HALF - 3:N_DAYS - 6 - (HALF - 3)]
    spike = np.einsum("ntl,l->nt", sliding_window_view(xs, 15, axis=1),
                      np.r_[-0.5, np.zeros(6), 1.0, np.zeros(6), -0.5])
    center = xs[:, HALF:N_DAYS - HALF]
    return {"день минус среднее за неделю": np.abs(center - avg), "детектор всплеска": np.abs(spike)}


def prf(pred, y):
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return tp, fp, fn, prec, rec, f1


res = {}
sc_tr, sc_te = rule_scores(X_tr), rule_scores(X_te)
for name in sc_tr:
    grid_thr = np.quantile(sc_tr[name], np.linspace(0.8, 0.999, 400))
    best = max(grid_thr, key=lambda th: prf(sc_tr[name] > th, Y_tr)[5])
    res[name] = (best, prf(sc_te[name] > best, Y_te))
p_te = predict_proba(X_te)
res["свёрточная сеть"] = (0.5, prf(p_te > 0.5, Y_te))
n_norm = int((Y_te == 0).sum())
print(f"\nТест: {int(Y_te.sum())} аномальных дней, {n_norm} обычных")
print(f"{'метод':<30} {'порог':>6} {'найдено':>8} {'ложных':>7} {'полнота':>8} {'точность':>9} {'F1':>5}")
for name, (th, (tp, fp, fn, prec, rec, f1)) in res.items():
    print(f"{name:<30} {th:6.2f} {tp:5d}/{tp + fn:<3d} {fp:6d} {rec:8.1%} {prec:9.1%} {f1:5.2f}"
          f"   ложных на 1 000 обычных дней: {1000 * fp / n_norm:.1f}")
    if name != "свёрточная сеть":
        print(f"{'':<30} порог на логарифме {th:.2f} = отклонение в {np.exp(th):.2f} раза")
    print(f"{'':<30} при мониторинге 400 направлений: ложных тревог в день ≈ {400 * fp / n_norm:.2f}")
n_params = sum(v.size for p, _ in model.params() for v in p.values())
n_out = 2 * (N_DAYS - 2 * HALF)
print("Параметров в сети:", n_params, "| плотный слой со входом 112 дней и тем же выходом:", N_DAYS * n_out + n_out)

# Где сеть ошибается: есть ли аномалия ровно за неделю до или после?
lab_c = lab_te[:, HALF:N_DAYS - HALF]
pad = np.pad(lab_te, ((0, 0), (7, 7)))
neighbor = (pad[:, HALF:N_DAYS - HALF] + pad[:, HALF + 14:N_DAYS - HALF + 14]) > 0   # t − 7 и t + 7
miss = (p_te <= 0.5) & (lab_c == 1)
false = (p_te > 0.5) & (lab_c == 0)
print(f"Пропусков сети: {miss.sum()}, из них с аномалией ровно за неделю до или после: {(miss & neighbor).sum()}")
print(f"Ложных тревог сети: {false.sum()}, из них с аномалией ровно за неделю до или после: {(false & neighbor).sum()}")
print(f"Для сравнения: доля всех аномалий теста с такой соседкой: {(neighbor & (lab_c == 1)).sum() / lab_c.sum():.1%}")
strength = np.exp(np.abs(np.log(mult_te[:, HALF:N_DAYS - HALF])))   # во сколько раз день отличается от обычного
found = (p_te > 0.5) & (lab_c == 1)
print(f"Сила аномалии (медиана, во сколько раз): найденные {np.median(strength[found]):.2f}, "
      f"пропущенные {np.median(strength[miss]):.2f}")

# %% [markdown]
# ## 7. Что выучили фильтры
#
# Посмотрим на 8 фильтров первого слоя. Упорядочим их по «голосу» за аномалию: разности
# весов второго слоя между логитами «аномалия» и «обычный день».

# %%
W1 = model.layers[0].p["W"][:, 0, :]
W2 = model.layers[2].p["W"][:, :, 0]
vote = W2[1] - W2[0]
order = np.argsort(-vote)
print("Голос фильтров за аномалию (по убыванию):", np.round(vote[order], 2).tolist())
for k in order:
    w = W1[k]
    print(f"фильтр {k}: центр {w[HALF]:+.2f}, ±7 дней {w[0]:+.2f} / {w[-1]:+.2f}, "
          f"сумма весов {w.sum():+.2f}, голос {vote[k]:+.2f}")

# %%
fig, axes = style.figure(2, 4, size=(10, 4.6), sharex=True, sharey=True)
lags = np.arange(L_FILT) - HALF
for ax, k in zip(axes.flat, order):
    w = W1[k]
    cols = [style.C1 if v > 0 else style.C2 for v in w]
    ax.bar(lags, w, color=cols, width=0.75)
    ax.axhline(0, color=style.GREY, lw=0.8)
    ax.set_title(f"голос {style.fmt(vote[k])}", fontsize=10, loc="left")
    ax.set_xticks([-7, 0, 7])
for ax in axes[1]:
    ax.set_xlabel("сдвиг, дней")
fig.suptitle("Восемь фильтров, которые выучила свёрточная сеть", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Синие столбики — положительные веса, оранжевые — отрицательные. «Голос» — вклад фильтра в логит "
                "«аномалия» минус вклад в «обычный день».")
style.save(fig, IMG / "n9_learned.png")

# %% [markdown]
# Теперь — сеть на одном тестовом ряду, которого она не видела. Возьмём ряд, на котором
# простое правило «день минус среднее за неделю» даёт больше всего ложных тревог, и
# посмотрим, что с ним делает сеть.

# %%
avg_th, _ = res["день минус среднее за неделю"]
th_spike, _ = res["детектор всплеска"]
avg_flags = sc_te["день минус среднее за неделю"] > avg_th
false_avg = (avg_flags & (Y_te == 0)).sum(axis=1)
i_show = int(np.argmax(false_avg))
yy, pp = raw_te[i_show], p_te[i_show]
lab = lab_te[i_show]
tt = np.arange(N_DAYS)
avg_flag = avg_flags[i_show]
spike_flag = sc_te["детектор всплеска"][i_show] > th_spike
fa_days = np.flatnonzero(avg_flag & (Y_te[i_show] == 0)) + HALF
print(f"\nПоказываем тестовый ряд №{i_show}: аномальные дни {np.flatnonzero(lab).tolist()}")
print("Ложные тревоги правила по дням недели:", [DAYS[dd % 7] for dd in fa_days])
print("Сеть отмечает дни:", (np.flatnonzero(pp > 0.5) + HALF).tolist())
print("Детектор всплеска отмечает:", (np.flatnonzero(spike_flag) + HALF).tolist())
print("Правило «минус среднее за неделю» отмечает:", (np.flatnonzero(avg_flag) + HALF).tolist())

fig, axes = style.figure(2, 1, size=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
ax = axes[0]
ax.plot(tt, yy, color=style.C1, lw=1.3)
ax.scatter(tt[lab == 1], yy[lab == 1], s=70, facecolor="none", edgecolor=style.TRUTH, lw=1.4, zorder=3)
fa = np.flatnonzero(avg_flag) + HALF
ax.scatter(fa, yy[fa], marker="x", color=style.GREY, s=30, zorder=2)
ax.set_ylabel("бронирований в день")
ax.set_ylim(0, yy.max() * 1.1)
ax.set_title("кружки — истинные аномалии, серые крестики — срабатывания правила «день минус среднее за неделю»",
             fontsize=10, loc="left")
ax = axes[1]
ax.plot(tt[HALF:N_DAYS - HALF], pp, color=style.C2, lw=1.5)
ax.axhline(0.5, color=style.INK2, lw=1, ls="--")
for dd in np.flatnonzero(lab):
    ax.axvline(dd, color=style.TRUTH, lw=0.8, ls=":")
ax.set_ylim(-0.02, 1.02)
ax.set_xlim(0, N_DAYS)
ax.set_ylabel("P(аномалия)")
ax.set_xlabel("день")
ax.set_title("вероятность аномалии по сети; пунктир — порог 0,5", fontsize=10, loc="left")
fig.suptitle("Простое правило и свёрточная сеть на тестовом ряде", x=0.01, ha="left",
             fontweight="bold", fontsize=12.5)
style.note(fig, "Данные синтетические. Показан тестовый ряд, где у правила больше всего ложных тревог. "
                "Первые и последние 7 дней сеть не оценивает: окну длины 15 не хватает соседей.")
style.save(fig, IMG / "n9_detect.png")

# %% [markdown]
# ## 8. Необязательно: то же в PyTorch
#
# Слой `torch.nn.Conv1d` считает ту же корреляцию без переворота фильтра. Если PyTorch
# установлен, проверим, что на тех же весах он даёт тот же ответ, что наш `Conv1D`.

# %%
try:
    import torch

    conv_t = torch.nn.Conv1d(1, N_FILT, L_FILT)
    with torch.no_grad():
        conv_t.weight.copy_(torch.tensor(model.layers[0].p["W"]))
        conv_t.bias.copy_(torch.tensor(model.layers[0].p["b"]))
        ours = model.layers[0].forward(X_te[:3])
        theirs = conv_t(torch.tensor(X_te[:3])).numpy()
    print("PyTorch vs наш Conv1D: максимальная разница", f"{np.abs(ours - theirs).max():.1e}")
except ImportError:
    print("PyTorch не установлен — ячейку можно пропустить (в Colab он есть).")

# %% [markdown]
# ## Задания
#
# 1. Постройте фильтр, который находит **сдвиг уровня** (день, начиная с которого направление
#    продаётся по-новому). Подсказка: «среднее за неделю после минус среднее за неделю до».
# 2. Уберите из обучающих рядов провалы (оставьте только всплески) и переобучите сеть.
#    Как изменились выученные фильтры и что сеть делает с провалами на тесте?
# 3. Уменьшите длину фильтра с 15 до 5. Почему качество падает? Что фильтр длины 5 не может
#    «увидеть» в этих данных?
# 4. Замените в `make_route` недельный ритм на двухнедельный (период 14 дней). Какой длины
#    теперь нужен фильтр и как изменится детектор всплеска?
