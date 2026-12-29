"""Сверка ответа итогового проекта Х4 с истиной, зашитой в генераторе данных.

Истину скрипт не печатает: он говорит, попала ли ваша оценка в разумный коридор вокруг неё,
и если нет — в какую сторону она смещена. Запускайте после того, как сдали отчёт.

    python course/capstone/check_answer.py                         — список вариантов и величин
    python course/capstone/check_answer.py loyalty pp 7.5          — оценка эффекта, п.п.
    python course/capstone/check_answer.py demand total 25000      — прогноз суммы броней
    python course/capstone/check_answer.py demand MOW-FRU 160      — прогноз по направлению
    python course/capstone/check_answer.py demand --file прогноз.csv
    python course/capstone/check_answer.py churn auc 0.75
    python course/capstone/check_answer.py mmm roi_tv 2.0

Если данные сгенерированы с другим seed, добавьте --seed N (тот же, что у генератора).
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Величины для сверки: что именно сравниваем и какой коридор считаем «попаданием».
# kind="abs" — коридор в тех же единицах (п.п.), kind="rel" — в долях от истины.
QUANTITIES = {
    "loyalty": {
        "pp": ("Эффект соблюдения протокола (per-protocol), п.п. Время ноль — неделя k = 0…12 после "
               "регистрации, в которую пользователь заходил в приложение и ещё не был в программе. "
               "Стратегии: вступить на этой неделе против не вступать 26 недель. Исход — была сессия "
               "в последние 4 недели из 26 (≈ 180 дней). Все испытания вместе, каждая пара "
               "«пользователь × неделя» с весом 1.", "abs", 1.5, 3.0),
        "itt": ("Эффект намерения (ITT), п.п. Та же постановка, но контроль — «не вступать на этой "
                "неделе», дальше как получится.", "abs", 1.5, 3.0),
    },
    "demand": {
        "total": ("Сумма ожидаемых броней по всем 28 направлениям за 13 недель после конца данных "
                  "(после последней недели bookings_holdout.csv).", "rel", 0.05, 0.10),
        "<route_id>": ("Ожидаемые брони направления за те же 13 недель, например MOW-FRU. Коридор "
                       "шире у малых направлений: не меньше ±15%.", "rel", None, None),
    },
    "churn": {
        "att": ("Эффект удерживающей рассылки на долю оттока за 90 дней среди получивших её, п.п. "
                "(отрицательный — рассылка удерживает).", "abs", 2.0, 4.0),
        "ate": ("Эффект на долю оттока, если отправить рассылку всем, кому её можно отправить "
                "(есть согласие на рассылки), п.п.", "abs", 2.0, 4.0),
        "auc": ("ROC AUC вашей модели оттока на отложенной тестовой части (0…1). Сравнивается с "
                "потолком честной модели на признаках, известных на дату среза.", "auc", None, None),
    },
    "mmm": {
        **{f"roi_{c}": (f"ROI канала «{n}» за три года: дополнительная выручка на 1 ₽ расходов "
                        f"(включая перенос эффекта после конца данных).", "rel", 0.25, 0.50)
           for c, n in [("tv", "ТВ"), ("video", "онлайн-видео"), ("search", "контекстная реклама"),
                        ("social", "соцсети")]},
        **{f"mroi_{c}": (f"Предельный ROI канала «{n}»: дополнительная выручка на 1 ₽, если расходы "
                         f"последних 52 недель увеличить на 10%.", "rel", 0.25, 0.50)
           for c, n in [("tv", "ТВ"), ("video", "онлайн-видео"), ("search", "контекстная реклама"),
                        ("social", "соцсети")]},
    },
}
HINTS = {
    "loyalty": "Проверьте: совпадают ли время ноль, включение и назначение стратегии; учтены ли "
               "причины вступления; как обработаны те, у кого нет 26 недель наблюдения; не попали ли "
               "в поправку переменные, измеренные после вступления.",
    "demand": "Проверьте: сезонность нужного квартала, неделю сбоя выгрузки, раскрутку новых "
              "направлений и то, насколько малые направления стянуты к своему типу.",
    "churn": "Проверьте: кому отправляли рассылку и почему, есть ли у получивших сравнимые "
             "не получившие, на кого вы усредняете эффект.",
    "mmm": "Проверьте: сезонность и рост бизнеса в модели, перенос и насыщение, какие переменные "
           "лежат на пути от рекламы к выручке, и насколько ответ держится на априоре.",
}


def num(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def verdict(est: float, true: float, kind: str, tol: float, close: float) -> tuple[str, bool]:
    """Текст вердикта без истины. Возвращает (текст, попали ли)."""
    if kind == "abs":
        err, unit = est - true, " п.п."
        t1, t2 = f"±{num(tol)}{unit}", f"±{num(close)}{unit}"
        dist = abs(err)
    else:
        err = est / true - 1
        t1, t2 = f"±{tol:.0%}", f"±{close:.0%}"
        dist = abs(err)
    side = "выше" if err > 0 else "ниже"
    if dist <= tol:
        return f"ПОПАЛИ: оценка в пределах {t1} от истины.", True
    if dist <= close:
        return f"БЛИЗКО: в пределах {t2}, но не {t1}; оценка {side} истины.", False
    extra = ""
    if kind == "abs" and true != 0 and est * true < 0:
        extra = " Знак эффекта не совпадает с истинным."
    elif kind == "rel" and (err > 1 or err < -0.5):
        extra = " Ошибка в разы."
    elif kind == "abs" and true != 0 and abs(est / true) > 2:
        extra = " Оценка больше истины в разы."
    word = "ВВЕРХ" if err > 0 else "ВНИЗ"
    return f"СМЕЩЕНА {word}: дальше {t2} от истины.{extra}", False


def demand_tol(true: float) -> tuple[float, float]:
    """Коридор по направлению: шире у малых, где спрос — десятки броней за квартал."""
    tol = max(0.15, 1.5 / true ** 0.5)
    return tol, 2 * tol


def check_demand_file(path: Path, tr: dict) -> None:
    import pandas as pd
    df = pd.read_csv(path)
    need = {"route_id", "forecast"}
    if not need <= set(df.columns):
        sys.exit(f"В файле нужны столбцы route_id и forecast (и по желанию lo, hi); есть: {list(df.columns)}")
    real = tr["realized"]
    hits = closes = 0
    covered, with_int = 0, 0
    print(f"{'направление':<10} вердикт")
    for _, row in df.iterrows():
        code = str(row.route_id)
        if code == "total":
            tol, close = 0.05, 0.10
        elif code in tr and code != "realized":
            tol, close = demand_tol(tr[code])
        else:
            print(f"{code:<10} неизвестный код направления")
            continue
        text, ok = verdict(float(row.forecast), tr[code], "rel", tol, close)
        hits += ok
        closes += text.startswith("БЛИЗКО")
        line = f"{code:<10} {text}"
        if {"lo", "hi"} <= set(df.columns) and code != "total":
            with_int += 1
            inside = row.lo <= real[code] <= row.hi
            covered += inside
            line += " Интервал " + ("накрыл" if inside else "НЕ накрыл") + " фактические брони."
        print(line)
    n = int((df.route_id.astype(str) != "total").sum())
    print(f"\nИтого: попали {hits}, близко {closes} из {len(df)} строк.")
    if with_int:
        print(f"Интервалы накрыли фактические брони у {covered} из {with_int} направлений. "
              f"Для 90%-х интервалов ожидаемо около {num(0.9 * with_int, 0)}; заметно меньше — "
              f"интервалы слишком узкие, все — возможно, слишком широкие.")
    if n < 28:
        print(f"В файле {n} направлений из 28.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Сверка ответа итогового проекта Х4 с истиной генератора.")
    ap.add_argument("variant", nargs="?", choices=list(QUANTITIES))
    ap.add_argument("quantity", nargs="?")
    ap.add_argument("value", nargs="?", type=float)
    ap.add_argument("--file", type=Path, help="только demand: CSV со столбцами route_id, forecast[, lo, hi]")
    ap.add_argument("--seed", type=int, help="seed генератора, если меняли")
    a = ap.parse_args(argv)

    if not a.variant or (not a.quantity and not a.file):
        variants = [a.variant] if a.variant else list(QUANTITIES)
        for v in variants:
            print(f"\n{v}:")
            for q, (desc, *_r) in QUANTITIES[v].items():
                print(f"  {q:<11} {desc}")
        print("\nПример: python course/capstone/check_answer.py loyalty itt 5.0")
        return 0

    gen = importlib.import_module(f"make_{a.variant}")
    seed = a.seed if a.seed is not None else gen.SEED
    if a.variant == "loyalty":
        print("Пересчитываю мир с контрфактами по генератору, это около 20 секунд…")
    tr = gen.truth(seed)

    if a.variant == "demand" and a.file:
        check_demand_file(a.file, tr)
        return 0
    if a.value is None:
        sys.exit("Укажите число: python course/capstone/check_answer.py <вариант> <величина> <число>")

    q, v = a.quantity, a.value
    if a.variant == "demand" and q not in ("total",):
        if q not in tr or q == "realized":
            sys.exit(f"Неизвестное направление {q}. Коды — в data/demand/routes.csv.")
        tol, close = demand_tol(tr[q])
        text, _ = verdict(v, tr[q], "rel", tol, close)
    elif q not in QUANTITIES[a.variant]:
        sys.exit(f"У варианта {a.variant} нет величины {q}. Список: python course/capstone/check_answer.py {a.variant}")
    elif q == "auc":
        text = auc_verdict(v, tr["auc_ceiling"], tr["auc_ceiling_with_campaign"])
    else:
        _, kind, tol, close = QUANTITIES[a.variant][q]
        text, _ = verdict(v, tr[q], kind, tol, close)

    print(f"Вариант {a.variant}, величина {q}, ваша оценка {num(v, 3).rstrip('0').rstrip(',')}, seed {seed}.")
    print(text)
    if not text.startswith("ПОПАЛИ") and q != "auc":
        print(HINTS[a.variant])
    return 0


def auc_verdict(v: float, ceil: float, ceil_c: float) -> str:
    top = max(ceil, ceil_c)
    if v > top + 0.02:
        return ("ВЫШЕ ПОТОЛКА: честная модель на признаках среза так не может. Почти наверняка в "
                "признаках есть утечка из будущего или тест пересекается с обучением.")
    if v >= ceil - 0.02:
        return "У ПОТОЛКА: качество в пределах 0,02 от лучшего возможного на честных признаках."
    if v >= ceil - 0.05:
        return "НОРМАЛЬНО: до потолка от 0,02 до 0,05 — можно дожать признаками или настройкой."
    return "НИЖЕ: до потолка больше 0,05 — модель недоучена или потеряла сигнал при подготовке признаков."


if __name__ == "__main__":
    sys.exit(main())
