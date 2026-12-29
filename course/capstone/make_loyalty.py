"""Итоговый проект Х4, вариант 1: эффект программы лояльности «Чемодана» по логам.

Запуск из любой папки:  python course/capstone/make_loyalty.py [--seed 301] [--out ПАПКА]
Пишет CSV в course/capstone/data/loyalty/ и печатает краткую сводку.

Механизм порождения данных описан ниже явно. В нём зашита истина — настоящий эффект
программы на удержание. Не читайте блок параметров и функцию truth(), пока не сдали отчёт:
сверить ответ можно скриптом check_answer.py, он не печатает истину напрямую.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # папка course/: там общий модуль lib
from lib.world import CITIES, PLATFORMS, logistic  # noqa: E402

SEED = 301
N = 30_000                          # новых пользователей
START = pd.Timestamp("2025-01-06")  # понедельник первой недели регистраций
REG_WEEKS = 52                      # регистрации идут весь 2025 год
CAL_WEEKS = 68                      # логи заканчиваются через 68 недель от START (выгрузка)
HORIZON = 26                        # 26 недель ≈ 180 дней
LAST4 = 4                           # «активен» = была сессия за последние 4 недели горизонта
TRIAL_WEEKS = 13                    # время ноль — недели 0…12 после регистрации

# ---------------------------------------------------------------------------------------
# Параметры мира. Здесь истина. Не подглядывайте, пока не сдали отчёт.
# ---------------------------------------------------------------------------------------
P = dict(
    ar=0.8, ar_sd=0.35, decay=0.012,          # скрытая вовлечённость: AR(1) и угасание
    s0=0.25, s_enr=0.08,                      # сессии в неделю: exp(s0 + e + s_enr·в программе)
    o0=-3.2, o_e=0.8, o_enr=0.15,             # заказы в неделю
    g0=-4.4, g_t0=1.5, g_sess=0.8, g_ord=1.1, g_promo=0.9, g_ios=0.25,  # вступление
    h0=-3.45, h_e=0.75, h_enr=0.30,           # уход в конце недели: logistic(h0 − h_e·e − h_enr·в программе)
)
CHANNELS = ["органика", "реклама", "партнёры"]
PRODUCTS = ["авиа", "отели", "ж/д", "туры"]
PRICE = {"авиа": 18_000, "отели": 21_000, "ж/д": 6_500, "туры": 95_000}


def _season(c):
    """Календарная сезонность вовлечённости: пик в июле, провал в ноябре; c — неделя от START."""
    woy = (np.asarray(c) % 52)
    return 0.22 * np.cos(2 * np.pi * (woy - 27) / 52)


def _promo(c):
    """Акция «вступи — получи баллы»: календарные недели 21–28 (июнь — июль 2025)."""
    c = np.asarray(c)
    return ((c >= 21) & (c <= 28)).astype(float)


def _draws(seed, t, n):
    """Случайные числа недели t (с момента регистрации) для всех пользователей.

    Одни и те же числа используются в факте и в контрфактах — общие случайные числа."""
    r = np.random.default_rng([seed, 7, t])
    return {
        "eps": r.normal(size=n),
        "us": r.random(n),
        "uo": r.random(n),
        "ue": r.random(n),
        "uc": r.random(n),
    }


def _pois_inv(u, lam, kmax=80):
    """Пуассон через обратную функцию распределения: одинаковый u → сравнимые миры."""
    k = np.zeros(u.shape, dtype=np.int32)
    p = np.exp(-lam)
    cdf = p.copy()
    active = u > cdf
    j = 0
    while active.any() and j < kmax:
        j += 1
        p = p * lam / j
        cdf = cdf + p
        k += active
        active &= u > cdf
    return k


def _base(seed):
    """Таблица пользователей и их скрытая базовая вовлечённость."""
    r = np.random.default_rng([seed, 1])
    reg_week = r.integers(0, REG_WEEKS, N)
    reg_day = r.integers(0, 7, N)
    platform = r.choice(PLATFORMS, size=N, p=[0.42, 0.38, 0.20])
    city = r.choice(CITIES, size=N, p=np.array([30, 14, 7, 5, 4, 8, 8, 9, 7, 8]) / 100)
    channel = r.choice(CHANNELS, size=N, p=[0.45, 0.40, 0.15])
    base = (r.normal(0, 0.6, N)
            + np.select([channel == "органика", channel == "реклама"], [0.2, -0.25], 0.0)
            + np.select([platform == "iOS", platform == "Веб"], [0.1, -0.2], 0.0))
    return reg_week, reg_day, platform, city, channel, base


def _step(t, d, idx, st, base, reg_week, ios, policy, t0):
    """Одна неделя жизни пользователей idx. Меняет состояние st на месте, возвращает (сессии, заказы, вступил)."""
    c = reg_week[idx] + t
    if t == 0:
        st["u"] = 0.58 * d["eps"][idx]
    else:
        st["u"] = P["ar"] * st["u"] + P["ar_sd"] * d["eps"][idx]
    e = base[idx] + _season(c) - P["decay"] * t + st["u"]
    enr = st["enrolled"].astype(float)
    alive = st["alive"]
    sess = _pois_inv(d["us"][idx], np.exp(P["s0"] + e + P["s_enr"] * enr)) * alive
    orders = _pois_inv(d["uo"][idx], np.exp(P["o0"] + P["o_e"] * e + P["o_enr"] * enr)) * alive
    sess = np.maximum(sess, (orders > 0).astype(np.int32))      # заказ без визита невозможен
    can = alive & ~st["enrolled"] & (sess > 0)                  # вступить можно только во время визита
    p_enr = logistic(P["g0"] + P["g_t0"] * (t == 0) + P["g_sess"] * np.log1p(st["sess_prev"])
                     + P["g_ord"] * (st["ord_prev"] > 0) + P["g_promo"] * _promo(c) + P["g_ios"] * ios[idx])
    natural = can & (d["ue"][idx] < p_enr)
    if policy == "natural":
        new = natural
    elif policy == "enroll":          # вступить в неделю t0 (и остаться в программе)
        new = can if t == t0 else np.zeros_like(can)
    elif policy == "never":           # не вступать весь горизонт
        new = np.zeros_like(can)
    elif policy == "not_now":         # не вступать в неделю t0, дальше — как обычно
        new = natural if t > t0 else np.zeros_like(can)
    else:
        raise ValueError(policy)
    st["enrolled"] = st["enrolled"] | new
    h = logistic(P["h0"] - P["h_e"] * e - P["h_enr"] * st["enrolled"])
    st["alive"] = alive & (d["uc"][idx] >= h)
    st["sess_prev"], st["ord_prev"] = sess, orders
    return sess, orders, new


def simulate(seed=SEED, with_truth=False):
    """Факт (и, если нужно, контрфакты для истины). Возвращает (таблицы, истина или None)."""
    reg_week, reg_day, platform, city, channel, base = _base(seed)
    ios = (platform == "iOS").astype(float)
    idx = np.arange(N)
    st = {"u": np.zeros(N), "alive": np.ones(N, bool), "enrolled": np.zeros(N, bool),
          "sess_prev": np.zeros(N, np.int32), "ord_prev": np.zeros(N, np.int32)}
    T = CAL_WEEKS
    SESS = np.zeros((N, T), np.int32)
    ORD = np.zeros((N, T), np.int32)
    ENR = np.zeros((N, T), bool)
    U = np.zeros((N, T))
    for t in range(T):
        d = _draws(seed, t, N)
        s, o, new = _step(t, d, idx, st, base, reg_week, ios, "natural", None)
        SESS[:, t], ORD[:, t], ENR[:, t], U[:, t] = s, o, new, st["u"]

    tables = _tables(seed, reg_week, reg_day, platform, city, channel, SESS, ORD, ENR)
    if not with_truth:
        return tables, None

    # ---- Истина: последовательные испытания, время ноль — визит на неделе k после регистрации ----
    enr_week = np.where(ENR.any(1), ENR.argmax(1), 10 ** 6)
    rows = []
    for k in range(TRIAL_WEEKS):
        ok = (SESS[:, k] > 0) & (enr_week >= k) & (reg_week + k + HORIZON <= CAL_WEEKS)
        ids = np.flatnonzero(ok)
        ys = {}
        for pol in ["enroll", "never", "not_now"]:
            s2 = {"u": U[ids, k - 1] if k > 0 else np.zeros(len(ids)),
                  "alive": np.ones(len(ids), bool), "enrolled": np.zeros(len(ids), bool),
                  "sess_prev": SESS[ids, k - 1] if k > 0 else np.zeros(len(ids), np.int32),
                  "ord_prev": ORD[ids, k - 1] if k > 0 else np.zeros(len(ids), np.int32)}
            last = np.zeros(len(ids), bool)
            for t in range(k, k + HORIZON):
                d = _draws(seed, t, N)
                s, _, _ = _step(t, d, ids, s2, base, reg_week, ios, pol, k)
                if t >= k + HORIZON - LAST4:
                    last |= s > 0
            ys[pol] = last
        rows.append(pd.DataFrame({"k": k, "user": ids, "treated": enr_week[ids] == k,
                                  "yA": ys["enroll"], "yB": ys["never"], "yC": ys["not_now"]}))
    tr = pd.concat(rows)
    truth = {
        "pp": 100 * (tr.yA.mean() - tr.yB.mean()),     # п.п., вступить сейчас против не вступать 26 недель
        "itt": 100 * (tr.yA.mean() - tr.yC.mean()),    # п.п., вступить сейчас против не вступать сейчас
        "pp_att": 100 * (tr[tr.treated].yA.mean() - tr[tr.treated].yB.mean()),
        "pp_by_trial": (100 * tr.groupby("k").apply(lambda g: g.yA.mean() - g.yB.mean(),
                                                     include_groups=False)).round(2).tolist(),
        "n_person_trials": len(tr),
        "retention_never": 100 * tr.yB.mean(),
    }
    return tables, truth


def _tables(seed, reg_week, reg_day, platform, city, channel, SESS, ORD, ENR):
    """Собирает CSV-таблицы из недельных массивов: только то, что видно в логах до выгрузки."""
    r = np.random.default_rng([seed, 2])
    cal = reg_week[:, None] + np.arange(CAL_WEEKS)[None, :]
    seen = cal < CAL_WEEKS                          # после выгрузки ничего не видно
    reg_date = START + pd.to_timedelta(reg_week * 7 + reg_day, unit="D")
    users = pd.DataFrame({"user_id": np.arange(1, N + 1), "reg_date": reg_date.date,
                          "platform": platform, "city": city, "acq_channel": channel})

    ui, ti = np.nonzero((SESS > 0) & seen)
    week_start = START + pd.to_timedelta((reg_week[ui] + ti) * 7, unit="D")
    sessions = pd.DataFrame({"user_id": ui + 1, "week_start": week_start.date, "sessions": SESS[ui, ti]})

    def day_in_week(u_idx, t_idx):
        """Случайный день недели, не раньше дня регистрации в неделе 0."""
        lo = np.where(t_idx == 0, reg_day[u_idx], 0)
        return lo + np.floor(r.random(len(u_idx)) * (7 - lo)).astype(int)

    oi, ot = np.nonzero((ORD > 0) & seen)
    reps = ORD[oi, ot]
    oi, ot = np.repeat(oi, reps), np.repeat(ot, reps)
    day = day_in_week(oi, ot)
    product = r.choice(PRODUCTS, size=len(oi), p=[0.55, 0.25, 0.12, 0.08])
    price = np.array([PRICE[p] for p in product]) * np.exp(r.normal(0, 0.35, len(oi)))
    orders = pd.DataFrame({
        "user_id": oi + 1,
        "order_date": (START + pd.to_timedelta((reg_week[oi] + ot) * 7 + day, unit="D")).date,
        "product": product,
        "amount_rub": (np.round(price / 10) * 10).astype(int),
    }).sort_values(["order_date", "user_id"]).reset_index(drop=True)
    orders.insert(0, "order_id", np.arange(1, len(orders) + 1))

    ei, et = np.nonzero(ENR & seen)
    eday = day_in_week(ei, et)
    enrollments = pd.DataFrame({
        "user_id": ei + 1,
        "enroll_date": (START + pd.to_timedelta((reg_week[ei] + et) * 7 + eday, unit="D")).date,
    }).sort_values("user_id").reset_index(drop=True)
    return {"users": users, "sessions": sessions, "orders": orders, "enrollments": enrollments}


def truth(seed=SEED):
    """Истинные эффекты (для check_answer.py). Пересчитывает мир с контрфактами."""
    return simulate(seed, with_truth=True)[1]


def _n(x):
    """Целое с пробелом между разрядами: 30 000."""
    return f"{x:,.0f}".replace(",", " ")


def _f(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def _pct(x, d=1):
    return f"{100 * x:.{d}f}%".replace(".", ",")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "loyalty")
    a = ap.parse_args()
    t0 = time.time()
    tables, _ = simulate(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(a.out / f"{name}.csv", index=False, encoding="utf-8")
    u, s, o, e = (tables[k] for k in ["users", "sessions", "orders", "enrollments"])
    size = sum((a.out / f"{k}.csv").stat().st_size for k in tables) / 2 ** 20
    print(f"Вариант «Программа лояльности», seed {a.seed} → {a.out}")
    print(f"  users.csv        {_n(len(u)):>9} строк  регистрации {u.reg_date.min()} … {u.reg_date.max()}")
    print(f"  sessions.csv     {_n(len(s)):>9} строк  недели {s.week_start.min()} … {s.week_start.max()}")
    print(f"  orders.csv       {_n(len(o)):>9} строк  средний чек {_n(o.amount_rub.mean())} ₽")
    print(f"  enrollments.csv  {_n(len(e)):>9} строк  вступили {_pct(len(e) / len(u))} пользователей")
    print(f"  объём {_f(size)} МБ, {_f(time.time() - t0)} с")

if __name__ == "__main__":
    main()
