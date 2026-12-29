"""Практика П9. Выживаемость и цензурирование.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c9.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П9. Выживаемость и цензурирование
#
# После первой брони «Чемодан» ждёт вторую. Продакт спрашивает: какая доля новых клиентов
# возвращается за полгода и помогает ли промокод на следующую поездку? Логи выгружены
# сегодня, а клиенты пришли в разное время: про многих мы ещё не знаем, вернутся ли они.
#
# В этой практике мы:
# 1. создадим мир, где время до повторной брони известно для всех (это истина);
# 2. «выгрузим логи» с цензурированием и посчитаем оценку Каплана — Майера руками;
# 3. покажем, как врут два привычных способа обойтись с цензурированными;
# 4. перейдём к функциям риска и логистической модели по неделям;
# 5. сделаем уход из данных информативным и исправим его IP-взвешиванием (IPCW);
# 6. оценим эффект промокода на кривую возврата: разность долей вернувшихся к сроку.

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
IMG = ROOT / "course" / "tracks" / "causal" / "images"

import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib import style
from lib.world import logistic, logit, make_users

style.setup()

# %% [markdown]
# ## 1. Мир, где истина известна
#
# 20 000 клиентов сделали первую бронь. Следим за ними 26 недель (полгода) и ждём
# повторную бронь — это **событие**. Недельный риск вернуться зависит от вовлечённости
# клиента (`activity` из общей таблицы пользователей «Чемодана»), от платформы (с сайта
# возвращаются реже, чем из приложения) и падает со временем: сразу после поездки
# вернуться проще, чем через полгода.
#
# В симуляции мы знаем время возврата `T` для каждого клиента — даже для тех, кого в логах
# «не дождались». В жизни этого столбца нет.

# %%
N = 20_000
H = 26                                   # горизонт: 26 недель после первой брони
WEEKS = np.arange(1, H + 1)
users = make_users(N, seed=9)
x = users["activity"].to_numpy()         # вовлечённость: от неё зависят и возврат, и уход из логов
web = (users["platform"] == "Веб").to_numpy().astype(float)
low = (x < 0).astype(float)              # заходит реже среднего — понадобится в модели ухода

B_X, B_WEB, B_A = 0.8, -0.8, 0.35        # влияние вовлечённости, сайта и промокода на логит недельного риска


def base_logit(t):
    """Базовый недельный риск повторной брони: 4,5% в первую неделю, дальше спадает к 1,5%."""
    return logit(0.015) + (logit(0.045) - logit(0.015)) * np.exp(-(t - 1) / 5)


def hazard(a=0):
    """Истинный недельный риск вернуться (клиенты × недели) при условии, что клиент ещё не вернулся."""
    a = np.asarray(a, float)
    a = a[:, None] if a.ndim else a
    return logistic(base_logit(WEEKS[None, :]) + B_X * x[:, None] + B_WEB * web[:, None] + B_A * a)


def draw_event_time(r, a=0):
    """Неделя повторной брони; H + 1 — «не вернулся за горизонт»."""
    ev = r.random((N, H)) < hazard(a)
    return np.where(ev.any(1), ev.argmax(1) + 1, H + 1)


def true_return(a=0):
    """Истинная доля вернувшихся к каждой неделе: 1 − среднее по клиентам от Π(1 − h)."""
    return 1 - np.cumprod(1 - hazard(a), axis=1).mean(0)


r = np.random.default_rng(9)
T = draw_event_time(r)
truth = true_return()
print(f"Истинная доля вернувшихся: к 4-й неделе {truth[3]:.3f}, к 12-й {truth[11]:.3f}, к 26-й {truth[25]:.3f}")

# %% [markdown]
# ## 2. Логи: административное цензурирование
#
# Логи выгружены сегодня. Клиенты пришли в разные недели последних 40 недель: у пришедшего
# 7 недель назад мы видим только 7 недель. Если он ещё не вернулся, его время до возврата
# **цензурировано**: мы знаем лишь, что оно больше 7 недель.

# %%
seen = r.integers(1, 41, N)                     # сколько недель клиента успели увидеть до выгрузки
end = np.minimum(seen, H)                       # последняя наблюдаемая неделя (не дальше горизонта)
time = np.minimum(T, end)                       # наблюдаемое время
event = T <= end                                # видели ли повторную бронь
censored = ~event & (time < H)                  # ушли из наблюдения раньше горизонта без события
print(f"Видели возврат: {event.mean():.1%}; цензурированы до 26-й недели: {censored.mean():.1%}; "
      f"дожили до горизонта без возврата: {(~event & (time == H)).mean():.1%}")

# %%
pick = np.random.default_rng(3).choice(np.flatnonzero(seen < H + 6), 28, replace=False)
pick = pick[np.argsort(time[pick])]
fig, ax = style.figure(size=(8, 5.2))
for row, i in enumerate(pick):
    ax.plot([0, time[i]], [row, row], color=style.C1, lw=2, solid_capstyle="butt")
    if event[i]:
        ax.plot(time[i], row, "o", color=style.C1, markersize=6)
    elif time[i] < H:
        ax.plot(time[i], row, "x", color=style.C2, markersize=7, mew=2)
        if T[i] <= H:                           # скрытое будущее: что было бы видно, если бы ждали
            ax.plot([time[i], T[i]], [row, row], color=style.GREY, lw=1.2, ls=":")
            ax.plot(T[i], row, "o", mfc="white", mec=style.GREY, markersize=5)
        else:
            ax.plot([time[i], H], [row, row], color=style.GREY, lw=1.2, ls=":")
ax.axvline(H, color=style.INK2, lw=1, ls="--")
ax.set_xlim(0, H + 1)
ax.set_ylim(-0.8, len(pick) + 0.6)
ax.set_yticks([])
ax.set_xlabel("неделя после первой брони")
style.label(ax, H - 0.3, len(pick) - 0.2, "горизонт 26 недель", ha="right", color=style.INK2, va="bottom")
style.title(ax, "Что видно в логах: наблюдение каждого клиента",
            "28 случайных клиентов; ● возврат, × цензурирование, пунктир — скрытое будущее (только в симуляции)")
style.save(fig, IMG / "c9_timeline.png")

# %% [markdown]
# ## 3. Оценка Каплана — Майера руками
#
# Идём по неделям. На неделе t берём тех, кто ещё **в риске**: не вернулся раньше и ещё
# наблюдается. Доля вернувшихся среди них — недельный **риск** h(t). Доля ещё не вернувшихся
# к неделе t — **выживаемость** S(t) = (1 − h(1)) · (1 − h(2)) · … · (1 − h(t)).
# Цензурированный клиент честно участвует в расчёте, пока мы его видим, и выходит из
# знаменателя, когда пропадает.


# %%
def life_table(time, event, w=None):
    """Таблица жизни: в риске, событий, цензурировано, недельный риск h, выживаемость S."""
    w = np.ones(len(time)) if w is None else np.asarray(w, float)
    rows, S = [], 1.0
    for t in WEEKS:
        wt = w[:, t - 1] if w.ndim == 2 else w      # веса могут меняться по неделям (IPCW)
        risk = wt[time >= t].sum()
        d = wt[(time == t) & event].sum()
        c = wt[(time == t) & ~event].sum() if t < H else 0.0
        h = d / risk
        S *= 1 - h
        rows.append((t, risk, d, c, h, S))
    return pd.DataFrame(rows, columns=["week", "at_risk", "events", "censored", "h", "S"])


km = life_table(time, event)
show = km.iloc[[0, 1, 2, 3, 11, 25]].copy()
print(show.to_string(index=False, formatters={"at_risk": "{:.0f}".format, "events": "{:.0f}".format,
                                              "censored": "{:.0f}".format, "h": "{:.4f}".format,
                                              "S": "{:.4f}".format}))
print(f"Каплан — Майер: доля вернувшихся к 26-й неделе {1 - km.S.iloc[-1]:.3f} (истина {truth[25]:.3f})")

# %% [markdown]
# ## 4. Два привычных способа ошибиться
#
# 1. **«Цензурированные — не вернулись».** Делим число увиденных возвратов на всех клиентов.
#    Клиент, пришедший неделю назад, засчитан как «не вернулся за полгода», хотя полгода
#    ещё не прошло. Доля занижается.
# 2. **«Выбросим тех, про кого не знаем».** Для недели t оставляем только тех, у кого статус
#    известен: вернулись до t или наблюдаются хотя бы t недель. Но среди недавно пришедших
#    известны как раз быстро вернувшиеся — отбор по исходу. Доля завышается.

# %%
as_lost = np.array([(event & (time <= t)).sum() / N for t in WEEKS])
known = [(event & (time <= t)) | (time >= t) for t in WEEKS]
dropped = np.array([(event & (time <= t))[k].sum() / k.sum() for t, k in zip(WEEKS, known)])
km_ret = 1 - km.S.to_numpy()
print("Доля вернувшихся к 26-й неделе:")
for name, v in [("истина", truth), ("Каплан — Майер", km_ret),
                ("цензурированные = не вернулись", as_lost), ("цензурированных выбросили", dropped)]:
    print(f"  {name:<32} {v[11]:.3f} (12 нед.)   {v[25]:.3f} (26 нед.)")
print(f"Из расчёта «выбросили» к 26-й неделе выпало {1 - known[-1].mean():.1%} клиентов")

# %%
fig, ax = style.figure(size=(8, 4.5))
ax.plot(WEEKS, truth, color=style.TRUTH, lw=1.5, ls="--")
ax.plot(WEEKS, km_ret, color=style.C1)
ax.plot(WEEKS, as_lost, color=style.C2)
ax.plot(WEEKS, dropped, color=style.C3)
for y, txt in [(truth[-1] - 0.012, "истина и Каплан — Майер"), (as_lost[-1], "цензурированные = не вернулись"),
               (dropped[-1], "цензурированных выбросили")]:
    style.label(ax, H + 0.4, y, txt)
ax.set_xlim(0, H + 11)
ax.set_xticks(range(0, H, 5))
ax.set_ylim(0, None)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("неделя после первой брони")
ax.set_ylabel("доля вернувшихся")
style.title(ax, "Доля вернувшихся к неделе t: три способа посчитать",
            f"n = {N:,}".replace(",", " ") + "; цензурирование только из-за даты выгрузки; seed 9")
style.note(fig, "Пунктир — истина, известная только в симуляции.")
style.save(fig, IMG / "c9_naive.png")

# %% [markdown]
# ## 5. От рисков к выживаемости: логистическая модель по неделям
#
# Развернём данные «клиент × неделя»: одна строка на каждую неделю, которую клиент провёл
# в риске, исход строки — вернулся ли он на этой неделе. Логистическая регрессия на таких
# строках — модель **дискретной функции риска**. С отдельной константой на каждую неделю
# она повторяет Каплана — Майера; с гладкой функцией времени — сглаживает шум.


# %%
def person_weeks(time, **cols):
    """Строки «клиент × неделя в риске»: неделя t от 1 до наблюдаемого времени."""
    idx = np.repeat(np.arange(len(time)), time)
    t = np.concatenate([np.arange(1, k + 1) for k in time])
    df = pd.DataFrame({"id": idx, "t": t})
    for name, v in cols.items():
        df[name] = np.asarray(v)[idx]
    return df


pw = person_weeks(time, event=event, last=time)
pw["y"] = (pw.event & (pw.t == pw["last"])).astype(int)
print(f"Строк «клиент × неделя»: {len(pw):,}".replace(",", " "))

dummies = pd.get_dummies(pw.t, prefix="w", dtype=float)
m_dum = sm.GLM(pw.y, dummies, family=sm.families.Binomial()).fit()
h_dum = m_dum.predict(pd.get_dummies(pd.Series(WEEKS), prefix="w", dtype=float))
S_dum = np.cumprod(1 - h_dum)
print(f"Модель с константой на неделю vs Каплан — Майер: макс. расхождение S = {np.abs(S_dum - km.S).max():.1e}")


def time_basis(t):
    t = np.asarray(t, float)
    return pd.DataFrame({"const": 1.0, "log_t": np.log(t), "t": t})


m_smooth = sm.GLM(pw.y, time_basis(pw.t), family=sm.families.Binomial()).fit()
h_smooth = m_smooth.predict(time_basis(WEEKS)).to_numpy()
ret_smooth = 1 - np.cumprod(1 - h_smooth)
h_true_marg = 1 - (1 - truth) / np.r_[1, (1 - truth)[:-1]]     # истинный средний риск среди ещё не вернувшихся
print(f"Гладкая модель (const + log t + t): доля вернувшихся к 26-й неделе {ret_smooth[-1]:.3f}")
print(f"Недельный риск: неделя 1 — {h_smooth[0]:.4f} (истина {h_true_marg[0]:.4f}), "
      f"неделя 26 — {h_smooth[-1]:.4f} (истина {h_true_marg[-1]:.4f})")

# %%
fig, axes = style.figure(1, 2, size=(10, 3.9))
ax = axes[0]
ax.plot(WEEKS, km.h, "o", color=style.GREY, markersize=4.5)
ax.plot(WEEKS, h_smooth, color=style.C1)
ax.plot(WEEKS, h_true_marg, color=style.TRUTH, lw=1.3, ls="--")
style.label(ax, 7.5, km.h.iloc[6] + 0.009, "точки — Каплан — Майер,\nпо неделе", color=style.INK2, va="bottom")
style.label(ax, 15, h_smooth[14] + 0.007, "логистическая модель\nс гладким временем", va="bottom")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}".replace(".", ","))
ax.set_ylim(0, None)
ax.set_xlabel("неделя")
ax.set_title("Недельный риск h(t)", fontsize=11)
ax = axes[1]
ax.plot(WEEKS, km_ret, color=style.GREY)
ax.plot(WEEKS, ret_smooth, color=style.C1)
ax.plot(WEEKS, truth, color=style.TRUTH, lw=1.3, ls="--")
style.label(ax, 12, 0.1, "доля вернувшихся\n= 1 − Π(1 − h)", va="bottom")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, None)
ax.set_xlabel("неделя")
ax.set_title("Риски, перемноженные в кривую", fontsize=11)
fig.suptitle("От недельных рисков к доле вернувшихся", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Пунктир — истина (известна только в симуляции); серое — Каплан — Майер. Те же логи, что на рис. 2.")
style.save(fig, IMG / "c9_hazard.png")

# %% [markdown]
# ## 6. Информативный уход и IPCW
#
# Добавим второй источник цензурирования: клиент **пропадает из логов** — почистил куки,
# сменил телефон, вышел из аккаунта, и новые брони больше не склеиваются с профилем.
# Пропадают чаще клиенты сайта и те, кто заходит реже среднего, — а они и возвращаются
# реже. Уход теперь **информативен**: оставшиеся в риске — не случайная часть клиентов,
# и Каплан — Майер завышает долю вернувшихся.
#
# IPCW (inverse probability of censoring weighting): моделируем вероятность пропасть на
# каждой неделе и даём каждому, кто ещё виден на неделе t, вес 1 / P(дожить в логах до t).
# Оставшийся в логах клиент сайта, который заходит редко, «представляет» и себя, и похожих
# на него пропавших.

# %%
C_LOSS = (-4.3, 1.2, 1.3)       # логит недельного риска пропасть: константа, сайт, «заходит реже среднего»


def draw_loss_week(r):
    """Неделя, после которой клиент пропадает из логов; H + 1 — не пропал."""
    c = logistic(C_LOSS[0] + C_LOSS[1] * web + C_LOSS[2] * low)
    lost = r.random((N, H)) < c[:, None]
    return np.where(lost.any(1), lost.argmax(1) + 1, H + 1)


def observe(T, seen, loss):
    """Логи: время, событие и признак «пропал из логов» (не путать с датой выгрузки)."""
    end = np.minimum(np.minimum(seen, loss), H)
    time = np.minimum(T, end)
    event = T <= end
    lost = ~event & (loss == time) & (loss < np.minimum(seen, H))
    return time, event, lost


loss = draw_loss_week(r)
time2, event2, lost2 = observe(T, seen, loss)
print(f"Пропали из логов: {lost2.mean():.1%}; клиенты сайта, заходящие реже среднего, — "
      f"{lost2[(web == 1) & (low == 1)].mean():.1%}, клиенты приложения, заходящие чаще, — "
      f"{lost2[(web == 0) & (low == 0)].mean():.1%}")
km2 = life_table(time2, event2)
km2_ret = 1 - km2.S.to_numpy()


def censor_weights(time, event, lost, seen, covs):
    """IPCW: модель недельного риска пропасть на строках «клиент × неделя», затем веса 1 / Π(1 − ĉ).

    На неделе t клиент «рискует пропасть», если не вернулся на ней и выгрузка ещё не наступила.
    Вес на неделе t — обратная вероятность не пропасть в недели 1…t−1.
    """
    pwc = person_weeks(time, event=event, lost=lost, last=time, seen=seen, **covs)
    pwc = pwc[~(pwc.event & (pwc.t == pwc["last"])) & (pwc.t < np.minimum(pwc.seen, H))].copy()
    pwc["y"] = (pwc.lost & (pwc.t == pwc["last"])).astype(int)
    # Ковариаты дискретные, поэтому строки можно схлопнуть до ячеек «пропало / недель в риске»:
    # модель та же, что на сотнях тысяч строк, а считается мгновенно.
    cell = pwc.groupby(list(covs)).y.agg(["sum", "size"]).reset_index()
    X = sm.add_constant(cell[list(covs)].astype(float))
    m = sm.GLM(np.column_stack([cell["sum"], cell["size"] - cell["sum"]]), X,
               family=sm.families.Binomial()).fit()
    Xall = sm.add_constant(pd.DataFrame(covs).astype(float))
    c_hat = m.predict(Xall).to_numpy()                 # риск пропасть не зависит от недели в этой модели
    surv_c = (1 - c_hat)[:, None] ** (WEEKS[None, :] - 1)
    return 1 / surv_c, m


W_c, m_loss = censor_weights(time2, event2, lost2, seen, {"web": web, "low": low})
print("Модель ухода: коэффициенты", np.round(m_loss.params.to_numpy(), 2), "(истина", C_LOSS, ")")
ipcw = life_table(time2, event2, W_c)
ipcw_ret = 1 - ipcw.S.to_numpy()
print(f"Доля вернувшихся к 26-й неделе: истина {truth[25]:.3f}, Каплан — Майер {km2_ret[25]:.3f}, "
      f"IPCW {ipcw_ret[25]:.3f}")
print(f"Вес IPCW на 26-й неделе: медиана {np.median(W_c[:, -1]):.2f}, 99-й перцентиль "
      f"{np.percentile(W_c[:, -1], 99):.2f}, максимум {W_c[:, -1].max():.2f}")

# %%
fig, ax = style.figure(size=(8, 4.5))
ax.plot(WEEKS, truth, color=style.TRUTH, lw=1.5, ls="--")
ax.plot(WEEKS, km2_ret, color=style.C2)
ax.plot(WEEKS, ipcw_ret, color=style.C1)
style.label(ax, H + 0.4, km2_ret[-1] + 0.006, "Каплан — Майер")
style.label(ax, H + 0.4, ipcw_ret[-1] - 0.008, "IPCW и истина")
ax.set_xlim(0, H + 7)
ax.set_xticks(range(0, H, 5))
ax.set_ylim(0, None)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("неделя после первой брони")
ax.set_ylabel("доля вернувшихся")
style.title(ax, "Доля вернувшихся при информативном уходе из логов",
            "клиенты сайта и редко заходящие пропадают чаще и возвращаются реже; веса — по модели ухода")
style.note(fig, "Пунктир — истина, известная только в симуляции.")
style.save(fig, IMG / "c9_ipcw.png")

# %% [markdown]
# ## 7. Эффект промокода на кривую возврата
#
# CRM отправляла промокод на следующую поездку не всем: чаще тем, кто был вовлечён.
# Значит, воздействие спутано с вовлечённостью, а цензурирование — информативно.
# Нам нужны две поправки сразу:
#
# - **IPTW** — вес за воздействие: P(A) / P(A | вовлечённость, платформа), как в П2 и П7;
# - **IPCW** — вес за цензурирование, как выше.
#
# Вес строки — их произведение. Взвешенная таблица жизни в каждой группе даёт кривую
# «что было бы, если бы промокод получили все» и «если бы не получил никто».
# Для проверки посчитаем то же g-формулой: модель недельного риска с промокодом,
# вовлечённостью и платформой, предсказание для всех при A = 1 и A = 0, усреднение кривых.

# %%
r3 = np.random.default_rng(19)
A = r3.random(N) < logistic(-0.8 + 0.8 * x)            # промокод чаще у вовлечённых
T3 = draw_event_time(r3, A.astype(int))
loss3 = draw_loss_week(r3)
time3, event3, lost3 = observe(T3, seen, loss3)
truth1, truth0 = true_return(1), true_return(0)
print(f"Промокод получили {A.mean():.1%}; среди вовлечённых {A[x >= 0].mean():.1%}, "
      f"среди невовлечённых {A[x < 0].mean():.1%}")
print(f"Истина: доля вернувшихся к 12-й неделе {truth1[11]:.3f} с промокодом и {truth0[11]:.3f} без, "
      f"к 26-й — {truth1[25]:.3f} и {truth0[25]:.3f}")
print(f"Истинный эффект: +{truth1[11] - truth0[11]:.3f} к 12-й неделе, +{truth1[25] - truth0[25]:.3f} к 26-й")


def weighted_curves(time, event, A, W):
    out = {}
    for a in (1, 0):
        g = A == a
        out[a] = 1 - life_table(time[g], event[g], W[g]).S.to_numpy()
    return out


def ip_estimate(time, event, lost, A, x, web, low, seen):
    X_ps = sm.add_constant(np.column_stack([x, web]))
    ps = sm.GLM(A.astype(int), X_ps, family=sm.families.Binomial()).fit().predict()
    w_a = np.where(A, A.mean() / ps, (1 - A.mean()) / (1 - ps))        # стабилизированный IPTW
    W_c, _ = censor_weights(time, event, lost, seen, {"web": web, "low": low, "a": A.astype(float)})
    return weighted_curves(time, event, A, w_a[:, None] * W_c), w_a * W_c[:, -1]


naive = weighted_curves(time3, event3, A, np.ones((N, H)))
ipw, w_all = ip_estimate(time3, event3, lost3, A, x, web, low, seen)
print(f"Вес IPTW × IPCW на 26-й неделе: медиана {np.median(w_all):.2f}, максимум {w_all.max():.1f}")

# g-формула: модель недельного риска по строкам «клиент × неделя», затем стандартизация
pw3 = person_weeks(time3, event=event3, last=time3, a=A.astype(float), x=x, web=web)
pw3["y"] = (pw3.event & (pw3.t == pw3["last"])).astype(int)


def g_design(t, a, x, web):
    d = time_basis(t)
    d["a"], d["x"], d["web"] = a, x, web
    return d


m_g = sm.GLM(pw3.y, g_design(pw3.t, pw3.a, pw3.x, pw3.web), family=sm.families.Binomial()).fit()


def g_curve(model, a):
    tt = np.tile(WEEKS, N)
    h = model.predict(g_design(tt, np.full(len(tt), float(a)), np.repeat(x, H), np.repeat(web, H)))
    h = h.to_numpy().reshape(N, H)
    return 1 - np.cumprod(1 - h, axis=1).mean(0)


g1, g0 = g_curve(m_g, 1), g_curve(m_g, 0)
rows = [("истина", truth1, truth0), ("наивно: Каплан — Майер по группам", naive[1], naive[0]),
        ("IPTW × IPCW", ipw[1], ipw[0]), ("g-формула", g1, g0)]
print("\nДоля вернувшихся к 26-й неделе и разность (п. п.):")
for name, s1, s0 in rows:
    print(f"  {name:<36} промокод {s1[25]:.3f}  без {s0[25]:.3f}  разность {100 * (s1[25] - s0[25]):+.1f} "
          f"(к 12-й неделе {100 * (s1[11] - s0[11]):+.1f})")

# %% [markdown]
# Неопределённость: бутстрап по клиентам (200 повторов, модели переобучаются в каждом).

# %%
rb = np.random.default_rng(29)
boot = []
for _ in range(200):
    b = rb.integers(0, N, N)
    est, _ = ip_estimate(time3[b], event3[b], lost3[b], A[b], x[b], web[b], low[b], seen[b])
    boot.append(est[1][25] - est[0][25])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"IPTW × IPCW: разность к 26-й неделе {100 * (ipw[1][25] - ipw[0][25]):+.1f} п. п., "
      f"95% бутстрап-интервал [{100 * lo:+.1f}; {100 * hi:+.1f}]")

# %%
fig, axes = style.figure(1, 2, size=(10, 4.0), sharey=True)
for ax, (name, s1, s0) in zip(axes, [rows[1], rows[2]]):
    ax.plot(WEEKS, truth1, color=style.TRUTH, lw=1.2, ls="--")
    ax.plot(WEEKS, truth0, color=style.TRUTH, lw=1.2, ls="--")
    ax.plot(WEEKS, s1, color=style.C1)
    ax.plot(WEEKS, s0, color=style.C2)
    style.label(ax, H + 0.4, s1[-1], "промокод")
    style.label(ax, H + 0.4, s0[-1], "без промокода")
    diff = 100 * (s1[25] - s0[25])
    style.label(ax, H, 0.04, f"разность к 26-й неделе: {style.fmt(diff, 1)} п. п.", ha="right", va="bottom")
    ax.set_xlim(0, H + 9)
    ax.set_xticks(range(0, H, 5))
    ax.set_xlabel("неделя после первой брони")
    ax.set_title(name, fontsize=11)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].set_ylim(0, 0.72)
axes[0].set_ylabel("доля вернувшихся")
fig.suptitle("Кривые возврата с промокодом и без", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, f"Пунктир — истинные кривые (известны только в симуляции); истинная разность к 26-й неделе "
                f"{style.fmt(100 * (truth1[25] - truth0[25]), 1)} п. п. Промокод чаще получали вовлечённые.")
style.save(fig, IMG / "c9_effect.png")

# %% [markdown]
# ## 8. Ловушка отношения рисков
#
# Эффект часто сообщают одним числом — отношением рисков (hazard ratio) из модели Кокса.
# Но даже когда у каждого клиента промокод умножает недельный шанс вернуться на одно и то же
# число, **среднее** отношение рисков меняется со временем: к поздним неделям в обеих
# группах остаются разные люди. Без промокода «доживают» до поздних недель более
# вовлечённые, чем с промокодом, и сравнение становится сравнением разных клиентов.

# %%
h1 = 1 - (1 - truth1) / np.r_[1, (1 - truth1)[:-1]]
h0 = 1 - (1 - truth0) / np.r_[1, (1 - truth0)[:-1]]
print(f"Индивидуальное отношение шансов недельного риска: {np.exp(B_A):.2f} у всех")
print(f"Истинное отношение средних рисков: неделя 1 — {h1[0] / h0[0]:.3f}, неделя 12 — {h1[11] / h0[11]:.3f}, "
      f"неделя 26 — {h1[25] / h0[25]:.3f}")

# %% [markdown]
# ## Задания
#
# 1. Сделайте уход из логов неинформативным (`C_LOSS = (-3.6, 0.0, 0.0)`). Чем теперь
#    отличаются Каплан — Майер и IPCW? Зачем тогда вообще нужны веса?
# 2. Уберите `"low"` из модели ухода в разделе 6 (оставьте только `"web"`).
#    Что станет с IPCW и почему?
# 3. Замените в g-формуле гладкое время на отдельную константу для каждой недели.
#    Изменится ли ответ? Сколько параметров стало и чем это опасно на маленьких данных?
# 4. Посчитайте ограниченное среднее время до возврата (площадь над кривой возврата до 26-й
#    недели) с промокодом и без. Как объяснить это число продакту?
