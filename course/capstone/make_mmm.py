"""Итоговый проект Х4, вариант 4: маркетинг-микс «Чемодана» — вклад рекламных каналов в выручку.

Запуск из любой папки:  python course/capstone/make_mmm.py [--seed 304] [--out ПАПКА]
Пишет CSV в course/capstone/data/mmm/ и печатает краткую сводку.

Механизм порождения данных описан ниже явно. В нём зашита истина — запаздывание, насыщение
и вклад каждого канала. Не читайте блок параметров и функцию truth(), пока не сдали отчёт:
сверить ответ можно скриптом check_answer.py, он не печатает истину напрямую.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 304
FIRST = pd.Timestamp("2023-12-04")   # первая неделя (понедельник)
WEEKS = 156                          # три года
TAIL = 26                            # недель «хвоста» после конца данных: досчитываем перенос эффекта
CHANNELS = ["tv", "video", "search", "social"]
NAMES = {"tv": "ТВ", "video": "онлайн-видео", "search": "контекстная реклама", "social": "соцсети"}

# ---------------------------------------------------------------------------------------
# Параметры мира. Здесь истина. Не подглядывайте, пока не сдали отчёт.
# Вклад канала в неделю t: beta · (1 − exp(−A_t / kappa)), где A_t = x_t + alpha · A_{t−1} —
# геометрический перенос (adstock) расходов x, млн ₽.
# ---------------------------------------------------------------------------------------
ALPHA = {"tv": 0.65, "video": 0.40, "search": 0.10, "social": 0.30}
KAPPA = {"tv": 22.0, "video": 5.0, "search": 7.0, "social": 3.0}
BETA = {"tv": 26.0, "video": 11.0, "search": 9.0, "social": 7.0}
BASE0, GROWTH = 62.0, 0.12      # базовая выручка без рекламы, млн ₽ в неделю; рост в год
NOISE = 3.0                     # шум недели, млн ₽
PROMO_PER_PCT = 1.1             # прирост выручки на 1 п.п. скидки в неделю распродажи, млн ₽


def _bump(woy, center, width):
    d = np.abs(woy - center)
    d = np.minimum(d, 52 - d)
    return np.exp(-0.5 * (d / width) ** 2)


def adstock(x, alpha):
    """Геометрический перенос: A_t = x_t + alpha · A_{t−1}."""
    a = np.zeros_like(x, dtype=float)
    acc = 0.0
    for t, v in enumerate(x):
        acc = v + alpha * acc
        a[t] = acc
    return a


def response(x, c):
    """Вклад канала c в выручку по неделям при расходах x (с переносом и насыщением)."""
    return BETA[c] * (1 - np.exp(-adstock(x, ALPHA[c]) / KAPPA[c]))


def simulate(seed=SEED):
    r = np.random.default_rng([seed, 1])
    weeks = pd.date_range(FIRST, periods=WEEKS, freq="7D")
    t = np.arange(WEEKS)
    woy = (weeks.day_of_year.values - 1) / 7.0
    # базовый спрос: рост, сезонность бронирований (ранние брони весной, пик в мае — июне, Новый год)
    season = (0.12 * _bump(woy, 8, 4) + 0.22 * _bump(woy, 22, 5) + 0.15 * _bump(woy, 51.6, 1.0)
              - 0.15 * _bump(woy, 45, 3) - 0.08 * _bump(woy, 34, 3))
    base = BASE0 * np.exp(GROWTH * t / 52 + season)

    # распродажи: 4–5 в год, скидка 5–20%
    promo_disc = np.zeros(WEEKS)
    for y0 in range(3):
        for wk in [11, 23, 47] + ([36] if y0 == 2 else []) + ([51] if y0 >= 1 else []):
            i = y0 * 52 + wk + int(r.integers(-1, 2))
            if 0 <= i < WEEKS:
                promo_disc[i] = float(r.choice([5, 10, 15, 20]))
    promo = (promo_disc > 0).astype(int)

    # Расходы, млн ₽ в неделю. Медиаплан следует за сезоном — это и есть ловушка.
    tv = np.zeros(WEEKS)
    flights = [(7, 12), (18, 22), (44, 49)]
    for y0 in range(3):
        for a, b in flights + ([(30, 33)] if y0 == 2 else []):
            s = y0 * 52 + a + int(r.integers(-1, 2))
            tv[s:y0 * 52 + b + 1] = r.uniform(8, 13)
    video = np.clip(1.8 + 0.16 * tv + r.normal(0, 0.45, WEEKS), 0.3, None)                # идёт вместе с ТВ
    video[88:95] = 0.0                                   # лето 2025: видео выключали на 7 недель (смена площадки)
    search = np.clip(0.045 * base * np.exp(r.normal(0, 0.15, WEEKS)) + 0.5 * promo, 0.5, None)  # следует за спросом
    search[66:72] *= 0.35                                # март 2025: контекст урезали на 6 недель (смена подрядчика)
    social = np.clip(0.5 + 2.6 * t / (WEEKS - 1) + r.normal(0, 0.35, WEEKS), 0.1, None)     # растёт вместе с бизнесом
    social[40:48] *= 0.2                                 # осень 2024: главная площадка была недоступна 8 недель
    spend = {"tv": tv, "video": video, "search": search, "social": social}
    spend = {c: np.round(v, 2) for c, v in spend.items()}

    contrib = {c: response(spend[c], c) for c in CHANNELS}
    revenue = base + PROMO_PER_PCT * promo_disc + sum(contrib.values()) + r.normal(0, NOISE, WEEKS)
    # поисковый интерес к бренду: растёт от спроса и от охватной рекламы — медиатор, а не причина
    brand = (100 * base / base.mean() * (1 + 0.010 * adstock(spend["tv"], ALPHA["tv"])
                                          + 0.025 * adstock(spend["video"], ALPHA["video"]))
             + r.normal(0, 2.5, WEEKS))

    df = pd.DataFrame({
        "week_start": weeks.date,
        "revenue_mln": np.round(revenue, 2),
        **{f"spend_{c}_mln": spend[c] for c in CHANNELS},
        "promo": promo,
        "promo_discount_pct": promo_disc.astype(int),
        "brand_search_index": np.round(brand, 1),
    })

    # ---- Истина ----
    truth = {}
    last = slice(WEEKS - 52, WEEKS)
    for c in CHANNELS:
        x = np.concatenate([spend[c], np.zeros(TAIL)])          # хвост: перенос после конца данных
        total = response(x, c).sum()
        truth[f"roi_{c}"] = float(total / spend[c].sum())        # выручка на 1 ₽ расходов за 3 года
        truth[f"contrib_{c}"] = float(total)                     # млн ₽ за 3 года (с хвостом переноса)
        x2 = x.copy()
        x2[last] *= 1.10                                         # +10% расходов в последние 52 недели
        truth[f"mroi_{c}"] = float((response(x2, c).sum() - total) / (0.10 * spend[c][last].sum()))
    truth["media_share"] = float(sum(contrib[c].sum() for c in CHANNELS) / revenue.sum())
    return {"mmm": df}, truth


def truth(seed=SEED):
    """Истина для check_answer.py: ROI, предельный ROI и вклад каналов."""
    return simulate(seed)[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "mmm")
    a = ap.parse_args()
    t0 = time.time()
    tables, _ = simulate(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    df = tables["mmm"]
    df.to_csv(a.out / "mmm.csv", index=False, encoding="utf-8")
    sp = {c: df[f"spend_{c}_mln"].sum() for c in CHANNELS}
    tot = sum(sp.values())
    print(f"Вариант «Маркетинг-микс», seed {a.seed} → {a.out}")
    print(f"  mmm.csv  {len(df)} недель: {df.week_start.min()} … {df.week_start.max()}")
    print(f"  выручка: {df.revenue_mln.sum():,.0f} млн ₽ за три года".replace(",", " ")
          + f"; в неделю от {df.revenue_mln.min():.0f} до {df.revenue_mln.max():.0f} млн ₽")
    print("  расходы за три года: " + "; ".join(f"{NAMES[c]} {sp[c]:,.0f} млн ₽ ({100 * sp[c] / tot:.0f}%)".replace(",", " ")
                                                for c in CHANNELS))
    print(f"  недель с распродажей: {int(df.promo.sum())}; недель с ТВ: {int((df.spend_tv_mln > 0).sum())}")
    print(f"  {time.time() - t0:.1f} с".replace(".", ","))


if __name__ == "__main__":
    main()
