"""Итоговый проект Х4, вариант 3: модель оттока «Чемодана» и эффект удерживающей кампании.

Запуск из любой папки:  python course/capstone/make_churn.py [--seed 303] [--out ПАПКА]
Пишет CSV в course/capstone/data/churn/ и печатает краткую сводку.

Механизм порождения данных описан ниже явно. В нём зашита истина — вероятности оттока,
эффект кампании и то, какие признаки честные. Не читайте блок параметров и функцию truth(),
пока не сдали отчёт: сверить ответ можно скриптом check_answer.py, он не печатает истину напрямую.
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

SEED = 303
N = 60_000
SNAPSHOT = pd.Timestamp("2026-03-31")    # дата среза: признаки посчитаны по 180 дням до неё
WINDOW_END = pd.Timestamp("2026-06-29")  # метка: был ли хоть один визит или заказ за 90 дней после среза
CAMPAIGN = pd.Timestamp("2026-04-07")    # дата удерживающей рассылки с промокодом
EXPORT = pd.Timestamp("2026-07-15")      # дата выгрузки таблицы

# ---------------------------------------------------------------------------------------
# Параметры мира. Здесь истина. Не подглядывайте, пока не сдали отчёт.
# ---------------------------------------------------------------------------------------
TAU0, TAU_REPEAT = -0.30, -0.40   # эффект кампании на логит оттока: −0.30, ещё −0.40 у тех, у кого ≥ 2 заказов


def _nb(r, mean, k=3.0):
    """Отрицательная биномиальная со средним mean и формой k (гамма-пуассон)."""
    return r.poisson(mean * r.gamma(k, 1 / k, size=np.shape(mean)))


def _auc(score, y):
    """ROC AUC через ранги (Манн — Уитни), без sklearn."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    # средние ранги для одинаковых значений
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    avg = start + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    n1, n0 = y.sum(), (~y).sum()
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def simulate(seed=SEED):
    """Возвращает (таблицы, истина)."""
    r = np.random.default_rng([seed, 1])
    z = r.normal(0, 1, N)                                         # скрытая вовлечённость
    platform = r.choice(PLATFORMS, size=N, p=[0.42, 0.38, 0.20])
    city = r.choice(CITIES, size=N, p=np.array([30, 14, 7, 5, 4, 8, 8, 9, 7, 8]) / 100)
    new = r.random(N) < 0.25
    tenure = np.where(new, r.integers(30, 180, N), r.integers(180, 2500, N))
    loyalty = r.random(N) < logistic(-0.6 + 0.8 * z + 0.4 * ~new)
    trend = r.normal(0, 0.6, N)                                   # угасание (<0) или рост (>0)

    orders_180 = r.poisson(np.exp(0.35 + 0.55 * z + 0.2 * loyalty))
    orders_30 = r.binomial(orders_180, logistic(-1.7 + 0.9 * trend))
    last_order = np.where(orders_30 > 0, r.integers(0, 30, N),
                          np.where(orders_180 > 0, 30 + np.floor(150 * r.beta(1.2 + np.maximum(-trend, 0), 1.6, N)), np.nan))
    s_prev = _nb(r, np.exp(1.5 + 0.6 * z))
    s_30 = _nb(r, np.exp(1.5 + 0.6 * z + 0.55 * trend))
    # визит, а не заказ, должен быть хоть один за 180 дней: иначе клиент не попал бы в срез
    s_30 = np.where((orders_180 == 0) & (s_30 + s_prev == 0), 1, s_30)
    searches_nb = r.poisson(0.35 * s_30 * logistic(-0.5 - 0.6 * z))
    avg_check = np.where(orders_180 > 0, np.round(24_000 * np.exp(r.normal(0.1 * z, 0.45)), -1), np.nan)
    gmv = np.where(orders_180 > 0, orders_180 * avg_check, 0.0)
    cancels = r.binomial(orders_180, 0.08)
    tickets = r.poisson(0.12 + 0.35 * cancels)
    intl = np.where(orders_180 > 0, r.binomial(orders_180, 0.25) / np.maximum(orders_180, 1), np.nan)
    nps = np.clip(np.round(7.2 + 1.2 * z - 1.5 * (tickets > 0) + r.normal(0, 1.6, N)), 0, 10)
    nps = np.where(r.random(N) < 0.72, np.nan, nps)              # опрос прошли 28%
    email = r.random(N) < 0.68                                    # согласие на рассылки
    push_snap = r.random(N) < logistic(0.4 + 0.4 * z)             # пуши разрешены на дату среза (в выгрузке его нет)
    cashback = np.round(np.where(loyalty, r.gamma(2, 600, N) * (1 + orders_180), 0), -1)

    # Скор старой модели CRM (посчитан на дату среза; честный признак, но грубый)
    dlo = np.nan_to_num(last_order, nan=200.0)
    crm_risk = logistic(-0.4 - 0.55 * np.log1p(orders_180) - 0.35 * np.log1p(s_30) + 0.006 * dlo
                        + r.normal(0, 0.25, N))

    # Истинная вероятность оттока без кампании: зависит только от признаков среза (нелинейно)
    sess_trend = np.log((s_30 + 1) / (s_prev + 1))
    eta0 = (-0.75 - 0.45 * np.log1p(orders_180) - 0.40 * np.log1p(s_30)
            + 0.55 * np.tanh(-1.2 * sess_trend)
            + 1.1 * (dlo / 180) ** 2
            + 0.50 * (tenure < 120)
            - 0.35 * loyalty
            + 0.30 * (cancels > 0)
            + 0.60 * ((tickets > 0) & (np.nan_to_num(nps, nan=5) <= 6))
            + 0.35 * ((platform == "Веб") & (s_30 < 3))
            + 0.25 * np.log1p(searches_nb))
    tau = TAU0 + TAU_REPEAT * (orders_180 >= 2)
    p0, p1 = logistic(eta0), logistic(eta0 + tau)

    # Кампания: только клиентам с согласием на рассылки; чем выше скор CRM, тем вероятнее
    prop = email * logistic(-1.7 + 7.0 * (crm_risk - 0.35))
    sent = r.random(N) < prop
    u = r.random(N)
    churn = np.where(sent, u < p1, u < p0)

    # --- Поля, которые CRM перезаписывает на дату выгрузки (EXPORT), а не на дату среза ---
    gap = (EXPORT - SNAPSHOT).days                               # 106 дней
    back = (EXPORT - WINDOW_END).days                            # 16 дней после окна метки
    web_only = (platform == "Веб") | (r.random(N) < 0.12)         # приложение не открывали
    before = np.where(s_30 > 0, r.integers(0, 30, N), r.integers(30, 180, N))
    stay = np.minimum(np.floor(r.exponential(3 + 25 * logistic(-z))), gap - 1)
    came_back = churn & (r.random(N) < 0.06)
    last_visit = np.where(~churn, stay,
                          np.where(came_back, r.integers(0, back, N), gap + before)).astype(float)
    last_visit = np.where(web_only, np.nan, last_visit)
    push_now = push_snap & ~(churn & (r.random(N) < 0.55))       # ушедшие удаляют приложение

    df = pd.DataFrame({
        "customer_id": np.arange(100_001, 100_001 + N),
        "snapshot_date": SNAPSHOT.date(),
        "platform": platform,
        "city": city,
        "tenure_days": tenure,
        "loyalty_member": loyalty.astype(int),
        "orders_180d": orders_180,
        "orders_30d": orders_30,
        "gmv_180d_rub": gmv.astype(int),
        "avg_check_rub": avg_check,
        "days_since_last_order": last_order,
        "sessions_30d": s_30,
        "sessions_prev_30d": s_prev,
        "searches_no_booking_30d": searches_nb,
        "cancellations_180d": cancels,
        "support_tickets_180d": tickets,
        "share_international": np.round(intl, 3),
        "nps_last": nps,
        "cashback_balance_rub": cashback.astype(int),
        "email_opt_in": email.astype(int),
        "push_enabled": push_now.astype(int),
        "days_since_last_app_visit": last_visit,
        "crm_risk_score": np.round(crm_risk, 3),
        "retention_campaign": sent.astype(int),
        "churn_90d": churn.astype(int),
    })
    pbar = prop * p1 + (1 - prop) * p0                            # лучший прогноз без знания о кампании
    pobs = np.where(sent, p1, p0)                                 # лучший прогноз, если кампания известна
    truth = {
        "att": float(100 * (p1 - p0)[sent].mean()),               # п.п., эффект на получивших
        "ate": float(100 * (p1 - p0)[email].mean()),              # п.п., если отправить всем с согласием
        "auc_ceiling": float(_auc(pbar, churn)),
        "auc_ceiling_with_campaign": float(_auc(pobs, churn)),
        "naive_diff": float(100 * (churn[sent].mean() - churn[~sent].mean())),
    }
    return {"customers": df}, truth


def truth(seed=SEED):
    """Истина для check_answer.py: эффект кампании (п.п.) и потолок AUC честной модели."""
    return simulate(seed)[1]


def _pct(x, d=1):
    return f"{100 * x:.{d}f}%".replace(".", ",")


def _f(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "churn")
    a = ap.parse_args()
    t0 = time.time()
    tables, _ = simulate(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    df = tables["customers"]
    df.to_csv(a.out / "customers.csv", index=False, encoding="utf-8")
    size = (a.out / "customers.csv").stat().st_size / 2 ** 20
    print(f"Вариант «Отток и удерживающая кампания», seed {a.seed} → {a.out}")
    n_str = f"{len(df):,}".replace(",", " ")
    print(f"  customers.csv  {n_str} клиентов × {df.shape[1]} столбцов, срез {SNAPSHOT.date()}")
    print(f"  доля оттока за 90 дней: {_pct(df.churn_90d.mean())}")
    print(f"  получили удерживающую рассылку: {_pct(df.retention_campaign.mean())} клиентов")
    print(f"  пропуски: nps_last {_pct(df.nps_last.isna().mean(), 0)}, "
          f"days_since_last_order {_pct(df.days_since_last_order.isna().mean(), 0)}")
    print(f"  объём {_f(size)} МБ, {_f(time.time() - t0)} с")


if __name__ == "__main__":
    main()
