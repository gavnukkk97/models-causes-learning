"""Итоговый проект Х4, вариант 2: байесовский прогноз спроса «Чемодана» по направлениям.

Запуск из любой папки:  python course/capstone/make_demand.py [--seed 302] [--out ПАПКА]
Пишет CSV в course/capstone/data/demand/ и печатает краткую сводку.

Механизм порождения данных описан ниже явно. В нём зашита истина — ожидаемый спрос
на 13 недель после конца данных. Не читайте блок параметров и функцию truth(), пока не
сдали отчёт: сверить прогноз можно скриптом check_answer.py, он не печатает истину напрямую.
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
from lib.world import ROUTES  # noqa: E402

SEED = 302
FIRST = pd.Timestamp("2024-01-01")     # первая неделя данных (понедельник)
HOLDOUT = pd.Timestamp("2026-09-07")   # с этой недели — отложенный период (8 недель)
LAST = pd.Timestamp("2026-10-26")      # последняя неделя в данных
FUTURE = 13                            # недель прогноза после LAST — их сверяет check_answer.py
OUTAGE = pd.Timestamp("2025-06-16")    # неделя сбоя выгрузки

# ---------------------------------------------------------------------------------------
# Направления: код, название, тип, уровень (брони в неделю в среднем за 2024 год), запуск.
# Уровни и всё, что ниже, — параметры мира. Здесь истина. Не подглядывайте, пока не сдали отчёт.
# ---------------------------------------------------------------------------------------
KINDS = ["курорты РФ", "города РФ", "зарубеж: лето", "зарубеж: зима", "СНГ и Закавказье"]
R = [
    ("MOW-AER", "Москва — Сочи", "курорты РФ", 320, None),
    ("MOW-KZN", "Москва — Казань", "города РФ", 140, None),
    ("MOW-KGD", "Москва — Калининград", "города РФ", 90, None),
    ("LED-AER", "Санкт-Петербург — Сочи", "курорты РФ", 110, None),
    ("MOW-IST", "Москва — Стамбул", "зарубеж: лето", 130, None),
    ("MOW-EVN", "Москва — Ереван", "СНГ и Закавказье", 60, None),
    ("MOW-DXB", "Москва — Дубай", "зарубеж: зима", 75, None),
    ("MOW-TBS", "Москва — Тбилиси", "СНГ и Закавказье", 45, None),
    ("KZN-AER", "Казань — Сочи", "курорты РФ", 35, None),
    ("MOW-ALA", "Москва — Алматы", "СНГ и Закавказье", 25, None),
    ("MOW-LED", "Москва — Санкт-Петербург", "города РФ", 210, None),
    ("MOW-SVX", "Москва — Екатеринбург", "города РФ", 70, None),
    ("MOW-OVB", "Москва — Новосибирск", "города РФ", 50, None),
    ("SVX-AER", "Екатеринбург — Сочи", "курорты РФ", 28, None),
    ("OVB-AER", "Новосибирск — Сочи", "курорты РФ", 14, None),
    ("MOW-MRV", "Москва — Минеральные Воды", "курорты РФ", 30, None),
    ("MOW-MCX", "Москва — Махачкала", "курорты РФ", 9, None),
    ("MOW-AYT", "Москва — Анталья", "зарубеж: лето", 85, None),
    ("MOW-SSH", "Москва — Шарм-эль-Шейх", "зарубеж: зима", 18, None),
    ("MOW-TAS", "Москва — Ташкент", "СНГ и Закавказье", 12, None),
    ("MOW-GYD", "Москва — Баку", "СНГ и Закавказье", 8, None),
    ("KUF-AER", "Самара — Сочи", "курорты РФ", 4, None),
    ("KRR-LED", "Краснодар — Санкт-Петербург", "города РФ", 5, None),
    ("LED-KGD", "Санкт-Петербург — Калининград", "города РФ", 6, None),
    ("KZN-IST", "Казань — Стамбул", "зарубеж: лето", 3, None),
    ("SVX-DXB", "Екатеринбург — Дубай", "зарубеж: зима", 2.5, None),
    ("MOW-FRU", "Москва — Бишкек", "СНГ и Закавказье", 10, "2026-06-01"),
    ("GOJ-AER", "Нижний Новгород — Сочи", "курорты РФ", 12, "2026-08-17"),
]
EXTRA_PRICE = {  # базовая цена туда-обратно для направлений, которых нет в lib/world.ROUTES
    "Москва — Санкт-Петербург": 8_000, "Москва — Екатеринбург": 13_000, "Москва — Новосибирск": 19_000,
    "Екатеринбург — Сочи": 18_000, "Новосибирск — Сочи": 26_000, "Москва — Минеральные Воды": 11_000,
    "Москва — Махачкала": 13_000, "Москва — Анталья": 38_000, "Москва — Шарм-эль-Шейх": 45_000,
    "Москва — Ташкент": 29_000, "Москва — Баку": 26_000, "Самара — Сочи": 14_000,
    "Краснодар — Санкт-Петербург": 12_000, "Санкт-Петербург — Калининград": 9_000,
    "Казань — Стамбул": 36_000, "Екатеринбург — Дубай": 52_000, "Москва — Бишкек": 31_000,
    "Нижний Новгород — Сочи": 15_000,
}
GROWTH = 0.10        # общий рост сервиса в год (в логах)
TREND_SD = 0.06      # разброс трендов направлений вокруг общего, в год
AMP_SD = 0.15        # разброс амплитуды сезонности направлений вокруг их типа (логнормально)
SHOCK_ALL = 0.06     # общий недельный шок рынка (лог-шкала)
SHOCK_KIND = 0.04    # недельный шок типа направлений
PHI = 20.0           # отрицательная биномиальная: var = mu + mu^2 / PHI
RAMP = 5.0           # раскрутка нового направления: 1 − exp(−(недель + 1) / RAMP)
OUTAGE_KEEP = 0.35   # в неделю сбоя в выгрузку попала только часть броней


def _bump(woy, center, width):
    """Периодический «горб» по неделе года (52 недели)."""
    d = np.abs(woy - center)
    d = np.minimum(d, 52 - d)
    return np.exp(-0.5 * (d / width) ** 2)


def _profile(kind, woy):
    """Сезонный профиль типа направлений на лог-шкале."""
    ny = _bump(woy, 51.6, 1.0)                       # новогодние недели
    may = _bump(woy, 18.0, 0.8)                      # майские праздники
    return {
        "курорты РФ": 1.10 * _bump(woy, 30, 5.5) + 0.25 * ny + 0.15 * may - 0.10 * _bump(woy, 46, 3),
        "города РФ": 0.30 * ny + 0.25 * may - 0.15 * _bump(woy, 31, 4) - 0.15 * _bump(woy, 46, 3),
        "зарубеж: лето": 0.85 * _bump(woy, 31, 7) + 0.30 * ny + 0.20 * may,
        "зарубеж: зима": 0.55 * _bump(woy, 5, 6) + 0.70 * ny + 0.45 * _bump(woy, 45, 3.5),
        "СНГ и Закавказье": 0.35 * _bump(woy, 30, 7) + 0.55 * ny + 0.20 * may,
    }[kind]


def _season(kind, woy):
    """Профиль, центрированный по году: уровень направления — среднее за год."""
    return _profile(kind, woy) - _profile(kind, np.arange(52.0)).mean()


def _weeks(a, b):
    return pd.date_range(a, b, freq="7D")


def simulate(seed=SEED):
    """Возвращает (таблицы, ожидаемый спрос μ на всех неделях, включая 13 будущих)."""
    r = np.random.default_rng([seed, 1])
    weeks = _weeks(FIRST, LAST + pd.Timedelta(weeks=FUTURE))
    n_w, n_r = len(weeks), len(R)
    t_years = ((weeks - FIRST).days / 365.25).values
    woy = ((weeks.day_of_year.values - 1) / 7.0)        # неделя года 0…52
    kinds = np.array([k for _, _, k, _, _ in R])
    level = np.log([lv for *_, lv, _ in R])
    trend = GROWTH + r.normal(0, TREND_SD, n_r)
    amp = np.exp(r.normal(0, AMP_SD, n_r))
    shock_all = r.normal(0, SHOCK_ALL, n_w)
    shock_kind = {k: r.normal(0, SHOCK_KIND, n_w) for k in KINDS}

    log_mu = np.zeros((n_w, n_r))
    shock = np.zeros((n_w, n_r))
    alive = np.ones((n_w, n_r), bool)
    for j, (code, name, kind, lv, launch) in enumerate(R):
        log_mu[:, j] = level[j] + trend[j] * t_years + amp[j] * _season(kind, woy)
        shock[:, j] = shock_all + shock_kind[kind]
        if launch:
            since = ((weeks - pd.Timestamp(launch)).days // 7).values
            alive[:, j] = since >= 0
            ramp = 1 - np.exp(-(np.maximum(since, 0) + 1) / RAMP)
            log_mu[:, j] += np.log(ramp)
    # ожидаемый спрос (среднее по шокам): exp(log_mu + σ²/2)
    mu_expected = np.exp(log_mu + 0.5 * (SHOCK_ALL ** 2 + SHOCK_KIND ** 2)) * alive
    # реализация: шоки недели, затем отрицательная биномиальная (гамма-пуассон)
    lam = np.exp(log_mu + shock) * alive
    g = r.gamma(PHI, 1 / PHI, size=lam.shape)
    y = r.poisson(lam * g)
    out_w = weeks == OUTAGE
    y[out_w] = r.binomial(y[out_w], OUTAGE_KEEP)

    in_data = weeks <= LAST
    rows = []
    for j, (code, *_rest) in enumerate(R):
        m = in_data & alive[:, j]
        rows.append(pd.DataFrame({"week_start": weeks[m].date, "route_id": code, "bookings": y[m, j]}))
    bk = pd.concat(rows, ignore_index=True).sort_values(["week_start", "route_id"]).reset_index(drop=True)
    is_hold = pd.to_datetime(bk.week_start) >= HOLDOUT
    routes = pd.DataFrame({
        "route_id": [c for c, *_ in R],
        "route": [n for _, n, *_ in R],
        "origin": [n.split(" — ")[0] for _, n, *_ in R],
        "destination": [n.split(" — ")[1] for _, n, *_ in R],
        "kind": kinds,
        "base_price_rub": [ROUTES.get(n, EXTRA_PRICE.get(n)) for _, n, *_ in R],
        "launch_date": [lch or "" for *_, lch in R],
    })
    tables = {"routes": routes, "bookings": bk[~is_hold].reset_index(drop=True),
              "bookings_holdout": bk[is_hold].reset_index(drop=True)}
    fut = weeks > LAST
    truth = {code: float(mu_expected[fut, j].sum()) for j, (code, *_r) in enumerate(R)}
    truth["total"] = float(sum(truth[c] for c, *_ in R))
    # фактические брони этих 13 недель (одна реализация мира) — для проверки интервалов
    truth["realized"] = {code: int(y[fut, j].sum()) for j, (code, *_r) in enumerate(R)}
    truth["realized"]["total"] = int(sum(truth["realized"][c] for c, *_ in R))
    return tables, truth


def truth(seed=SEED):
    """Ожидаемое число броней за 13 недель после конца данных: по направлениям и в сумме."""
    return simulate(seed)[1]


def future_weeks():
    """Недели, на которые сверяется прогноз (для README и check_answer.py)."""
    return _weeks(LAST + pd.Timedelta(weeks=1), LAST + pd.Timedelta(weeks=FUTURE))


def _n(x):
    """Целое с пробелом между разрядами: 3 657."""
    return f"{x:,.0f}".replace(",", " ")


def _f(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def _pct(x, d=1):
    return f"{100 * x:.{d}f}%".replace(".", ",")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "demand")
    a = ap.parse_args()
    t0 = time.time()
    tables, _ = simulate(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(a.out / f"{name}.csv", index=False, encoding="utf-8")
    bk, ho, rt = tables["bookings"], tables["bookings_holdout"], tables["routes"]
    per = bk.groupby("route_id").bookings.mean()
    fw = future_weeks()
    print(f"Вариант «Прогноз спроса», seed {a.seed} → {a.out}")
    print(f"  routes.csv            {len(rt):>6} направлений, типов {rt.kind.nunique()}, новых {int((rt.launch_date != '').sum())}")
    print(f"  bookings.csv          {_n(len(bk)):>6} строк  недели {bk.week_start.min()} … {bk.week_start.max()}")
    print(f"  bookings_holdout.csv  {_n(len(ho)):>6} строк  недели {ho.week_start.min()} … {ho.week_start.max()} (отложенный период)")
    print(f"  броней в неделю на направление: медиана {per.median():.0f}, от {_f(per.min())} до {per.max():.0f};"
          f" направлений меньше 10 в неделю: {int((per < 10).sum())}")
    print(f"  недель с нулём броней: {_pct((bk.bookings == 0).mean())} строк")
    print(f"  прогноз сверяется на неделях {fw[0].date()} … {fw[-1].date()} (их в данных нет)")
    print(f"  {_f(time.time() - t0)} с")


if __name__ == "__main__":
    main()
