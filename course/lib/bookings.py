"""Брони отелей «Чемодана» и их отмены — общие данные трека К (уроки К1–К3).

Все данные синтетические. Механизм отмены записан ниже явно, поэтому у каждой брони
известна истинная вероятность отмены p_true. В жизни её не видно никогда; здесь она нужна,
чтобы проверять модели: лучше неё предсказать нельзя — это потолок.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .world import logistic, rng

# Поля, известные в момент брони, — их можно давать модели.
NUMERIC = ["lead", "nights", "price", "guests", "past_orders", "past_cancels", "free_cancel", "hour", "weekday"]
CATEGORICAL = ["channel", "platform"]
FEATURES = NUMERIC + CATEGORICAL

RU = {
    "lead": "глубина брони, дней",
    "nights": "ночей",
    "price": "цена за ночь, ₽",
    "guests": "гостей",
    "past_orders": "прошлых заказов",
    "past_cancels": "прошлых отмен",
    "free_cancel": "бесплатная отмена",
    "hour": "час брони",
    "weekday": "день недели",
    "channel": "канал",
    "platform": "платформа",
}


def cancel_logit(d: pd.DataFrame) -> np.ndarray:
    """Истинный механизм отмены, на шкале логита.

    1. Бесплатная отмена почти не важна для близких поездок и очень важна для дальних:
       перелом — около 30 дней. Это взаимодействие двух признаков.
    2. Новички из метапоиска бронируют «про запас» — ещё одно взаимодействие.
    3. Кто отменял раньше, отменит и теперь.
    4. Дорогие ночи отменяют чаще: плавный рост и ступенька после 12 000 ₽.
    5. Час, день недели, платформа и число гостей не влияют ни на что.
    """
    far = logistic((d["lead"] - 30) / 5)
    share = d["past_cancels"] / np.maximum(d["past_orders"], 1)
    return (
        -2.9
        + d["free_cancel"] * (0.3 + 2.3 * far)
        + 1.1 * ((d["channel"] == "метапоиск") & (d["past_orders"] == 0))
        + 2.6 * share
        + 0.5 * np.log(d["price"] / 6500)
        + 0.7 * (d["price"] > 12_000)
        + 0.25 * (d["nights"] >= 7)
    ).to_numpy()


def make_bookings(n: int, seed: int = 0) -> pd.DataFrame:
    """n броней отелей: поля, известные в момент брони, истинная вероятность и факт отмены."""
    r = rng(seed)
    lead = np.minimum(np.exp(r.normal(np.log(24), 1.0, n)), 240).astype(int)
    price = (np.exp(r.normal(np.log(6500), 0.5, n)) / 100).round() * 100
    past_orders = np.where(r.random(n) < 0.5, 0, 1 + r.poisson(2.0, n))
    d = pd.DataFrame({
        "lead": lead,
        "nights": 1 + r.poisson(2.6, n),
        "price": price,
        "guests": r.choice([1, 2, 3, 4], n, p=[0.3, 0.45, 0.15, 0.1]),
        "past_orders": past_orders,
        "past_cancels": r.binomial(past_orders, r.beta(0.8, 3.2, n)),
        "free_cancel": (r.random(n) < 0.6).astype(int),
        "hour": r.integers(0, 24, n),
        "weekday": r.integers(1, 8, n),
        "channel": r.choice(["прямой", "реклама", "метапоиск"], n, p=[0.5, 0.2, 0.3]),
        "platform": r.choice(["iOS", "Android", "Веб"], n, p=[0.42, 0.38, 0.20]),
    })
    d["p_true"] = logistic(cancel_logit(d))
    d["cancel"] = (r.random(n) < d["p_true"]).astype(int)
    return d


def matrix(d: pd.DataFrame) -> pd.DataFrame:
    """Признаки для моделей: категории → столбцы 0/1. Набор столбцов всегда один и тот же."""
    x = d[NUMERIC].astype(float).copy()
    x["метапоиск"] = (d["channel"] == "метапоиск").astype(float)
    x["реклама"] = (d["channel"] == "реклама").astype(float)
    x["iOS"] = (d["platform"] == "iOS").astype(float)
    x["Веб"] = (d["platform"] == "Веб").astype(float)
    return x
