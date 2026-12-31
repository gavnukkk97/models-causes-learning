"""Практика В2. Маленькая модель или LLM: точность, цена, каскад и обучение на подсказках LLM.

Запуск из корня репозитория: python course/tracks/choice/practice/practice_v2.py
Рисунки сохраняются в course/tracks/choice/images/.
"""

# %% [markdown]
# # В2. Маленькая модель или LLM
#
# В чат «Чемодана» пишут 10 000 раз в день. Каждое сообщение надо отнести к одной из двенадцати тем, чтобы оно
# попало к нужной команде. Предложение: «Отдадим языковой модели, она умная».
#
# В этой практике мы:
# 1. сравним три способа: слова-подсказки, обученный классификатор и LLM;
# 2. найдём, сколько примеров нужно маленькой модели, чтобы догнать LLM;
# 3. проверим то, на чём маленькая модель ломается: чужие и новые темы;
# 4. посчитаем деньги: разметка один раз против платы за каждое сообщение;
# 5. соберём каскад: простое — маленькой модели, сомнительное — LLM;
# 6. заставим LLM разметить архив и обучим на нём маленькую модель.
#
# **LLM здесь не вызывается.** Её играет разметчик с заданными ошибками. Он верно понимает большинство сообщений без
# единого примера, но спорит с правилами компании и узнаёт чужую тему в 86% случаев. Порядок чисел — из опубликованного
# сравнения (arXiv 2608.20371). На своей задаче замените их своими.

# %%
import re
import sys
from pathlib import Path


def find_root() -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parents[4]
    here = Path.cwd()
    return next((p for p in [here, *here.parents] if (p / "course" / "lib").is_dir()), here)


ROOT = find_root()
sys.path.insert(0, str(ROOT / "course"))
IMG = ROOT / "course" / "tracks" / "choice" / "images"

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from lib import style

style.setup()
IMG.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Сообщения
#
# Каждое сообщение собирается из действия, предмета и довеска. Одну мысль выражают многими словами, а темы
# делят слова между собой: «билет» есть и в обмене, и в возврате, и в багаже.
#
# Язык живой: каждое восьмое новое сообщение сказано словами, которых в прошлогоднем архиве ещё не было,
# а шесть из ста — словами, которых нет ни в каком архиве. В каждом шестом — две просьбы сразу, и главная
# не всегда названа первой.

# %%
TOPIC = {
    "возврат": (["верните деньги", "оформите возврат", "хочу вернуть", "когда вернут оплату", "жду деньги", "сдать обратно", "отказаться и получить деньги", "компенсируйте"], ["билет", "бронь", "тур", "за отменённую поездку", "за номер", "за рейс"]),
    "обмен": (["поменяйте дату", "перенести на другой день", "сдвинуть вылет", "изменить время", "переоформить на завтра", "поменять рейс", "перебронировать", "другое число"], ["билет", "бронь", "вылет", "заезд", "поездку", "рейс"]),
    "багаж": (["сколько килограммов можно", "добавить чемодан", "потеряли сумку", "оплатить перевес", "провезти лыжи", "не пришёл чемодан", "ручная кладь", "сдать коляску"], ["багаж", "в самолёт", "на рейс", "по билету", "в салон", "с собой"]),
    "оплата": (["не проходит оплата", "карта отклонена", "списали дважды", "двойное списание", "оплатить частями", "банк не пропускает", "деньги ушли, а брони нет", "чек не пришёл"], ["за билет", "за бронь", "за тур", "картой", "через сбп", "за номер"]),
    "промокод": (["не работает промокод", "куда ввести купон", "не применилась скидка", "код не подходит", "где моя скидка", "просрочен купон", "не начислили баллы", "потратить бонусы"], ["на билет", "на отель", "на тур", "в корзине", "при заказе", "в приложении"]),
    "вход": (["не могу войти", "забыл пароль", "не приходит смс", "сменить телефон", "заблокирован аккаунт", "код не приходит", "удалить профиль", "поменять почту"], ["в приложении", "в личный кабинет", "на сайте", "в аккаунт", "в профиле", "при входе"]),
    "документы": (["нужен чек", "пришлите маршрутную квитанцию", "справка о перелёте", "закрывающие документы", "подтверждение брони", "ваучер не пришёл", "исправить фамилию", "ошибка в паспорте"], ["по билету", "для визы", "для бухгалтерии", "в брони", "на почту", "за поездку"]),
    "отель": (["номер грязный", "нас не заселяют", "нет брони на стойке", "поздний заезд", "добавить завтрак", "другой номер", "шумно ночью", "администратор требует доплату"], ["в отеле", "в гостинице", "при заселении", "в номере", "на стойке", "в апартаментах"]),
    "задержка": (["рейс задержали", "вылет перенесли", "опоздали на стыковку", "самолёт не вылетел", "сколько ещё ждать", "отменили рейс", "сидим в аэропорту", "не успеваем на пересадку"], ["из сочи", "в москву", "на пять часов", "без объяснений", "до утра", "из-за погоды"]),
    "трансфер": (["водитель не приехал", "где встречают", "заказать машину", "отменить такси", "машина опоздала", "нужен минивэн", "детское кресло", "не нашли водителя"], ["в аэропорту", "из аэропорта", "до отеля", "на вокзале", "у выхода", "к рейсу"]),
    "страховка": (["нужна страховка", "страховой случай", "заболели в поездке", "позвонить страховой", "входит ли полис", "убрать страховку", "оплатят ли врача", "полис не пришёл"], ["для поездки", "в туре", "за границей", "от невыезда", "в билете", "на ребёнка"]),
    "питомец": (["везу кошку", "перелёт с собакой", "переноска для кота", "можно ли с животным", "справка от ветеринара", "взять щенка", "собака-поводырь", "место для питомца"], ["в самолёт", "в салон", "в отель", "на рейс", "в поезд", "в номер"]),
}
NAMES = list(TOPIC)
RARE = {   # так говорят редко: ни в одном архиве этих фраз нет
    "возврат": ["передумали ехать, как получить обратно уплаченное", "заберите путёвку, верните средства"], "обмен": ["заболел ребёнок, улететь бы неделей позже", "вместо субботы нужно воскресенье"],
    "багаж": ["что делать с роялем", "контрабас поедет рядом со мной"], "оплата": ["сняли, но ничего не прислали", "терминал выдаёт отказ"], "промокод": ["обещали минус пятьсот рублей, а их нет", "подарочный сертификат куда вписать"],
    "вход": ["меня выкинуло и не пускает", "второй телефон, старый утонул"], "документы": ["начальник требует бумагу о командировке", "в фамилии лишняя буква"], "отель": ["тут тараканы", "ключ не дают, говорят, нас нет в списке"],
    "задержка": ["табло молчит третий час", "сидим у выхода, никто не летит"], "трансфер": ["стоим с табличкой, никого", "шофёр уехал без нас"], "страховка": ["сломали ногу на склоне, кто заплатит", "температура сорок, куда звонить за границей"], "питомец": ["хомяк пролезет в салон", "мой попугай летит со мной"]}
OTHER = ["работаете ли вы на праздниках", "возьмите меня на работу", "напишите стихотворение", "какая погода в сочи", "как приготовить борщ", "вы робот или человек", "хочу разместить рекламу", "кто выиграл матч",
         "переведите текст", "посоветуйте фильм", "сколько будет двести на три", "партнёрская программа для блогеров", "предлагаем поставку воды", "расскажите анекдот", "спасибо, всё хорошо", "ой, не туда написал"]
SHARE = np.array([0.16, 0.13, 0.09, 0.12, 0.08, 0.08, 0.09, 0.08, 0.07, 0.04, 0.04, 0.02])
HEAD = ["", "", "", "здравствуйте, ", "добрый день, ", "подскажите, ", "помогите, ", "срочно, "]
TAIL = ["", "", "", " жду ответа", " спасибо", " уже второй раз пишу", " это вообще нормально", " с детьми летим"]


def typo(s, r):
    if r.random() < 0.25 and len(s) > 12:
        i = r.integers(3, len(s) - 2)
        s = s[:i] + s[i + 1:] if r.random() < 0.5 else s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s


def write(n, seed, fresh=0.12, rare=0.0, other=0.05):
    """n сообщений: текст, тема (−1 — чужая), сказанная фраза и вторая тема, если просьб две.
    fresh — доля сказанных новыми словами (последние две фразы темы), rare — словами, которых нет ни в одном архиве."""
    r, rows = np.random.default_rng(seed), []
    topic = np.where(r.random(n) < other, -1, r.choice(len(NAMES), n, p=SHARE / SHARE.sum()))
    for t in topic:
        phrase, second = "", -1
        if t < 0:
            body = OTHER[r.integers(len(OTHER))]
        else:
            a, b = TOPIC[NAMES[t]]
            phrase = a[r.integers(6, 8) if r.random() < fresh else r.integers(6)]
            body = phrase + (" " + b[r.integers(len(b))] if r.random() < 0.8 else "")
            if r.random() < rare:
                phrase = body = RARE[NAMES[t]][r.integers(2)]
            if r.random() < 0.16:
                second = int(r.integers(len(NAMES)))
                extra = TOPIC[NAMES[second]][0][r.integers(6)]
                body = f"{body}, и ещё {extra}" if r.random() < 0.7 else f"{extra}, но главное {body}"
        rows.append((typo(HEAD[r.integers(len(HEAD))] + body + TAIL[r.integers(len(TAIL))], r), t, phrase, second))
    return pd.DataFrame(rows, columns=["text", "topic", "phrase", "second"])


# %% [markdown]
# ## 2. Кто играет роль LLM
#
# Настоящая LLM ошибается не наугад. Одну и ту же фразу она каждый раз понимает одинаково — и если ваше
# правило расходится со здравым смыслом, расходится она с ним всегда. У «Чемодана» «жду деньги» — это возврат,
# а посторонний скажет «оплата». Таких фраз в списке девять. Ещё LLM иногда хватается за вторую просьбу.

# %%
STRANGER = {"жду деньги": "оплата", "изменить время": "задержка", "списали дважды": "возврат", "где моя скидка": "оплата", "не приходит смс": "оплата",
            "подтверждение брони": "отель", "нет брони на стойке": "документы", "вылет перенесли": "обмен", "справка от ветеринара": "документы"}


def llm(d, seed, explained=()):
    """Ответы «LLM». explained — фразы, про которые правило компании записали в инструкцию."""
    r, out = np.random.default_rng(seed), []
    luck, other = r.random((len(d), 2)), r.integers(0, len(NAMES), len(d))
    for t, phrase, second, (a, b), x in zip(d.topic, d.phrase, d.second, luck, other):
        if t < 0:
            out.append(-1 if a < 0.86 else x)
        elif second >= 0 and a < 0.25:
            out.append(second)
        elif phrase in STRANGER and phrase not in explained:
            out.append(NAMES.index(STRANGER[phrase]))
        else:
            out.append(t if b < 0.98 else -1)
    return np.array(out)


def people(d, seed, slip=0.04):
    """Разметка людьми: четыре ответа из ста — описка или спешка."""
    r = np.random.default_rng(seed)
    return np.where(r.random(len(d)) < slip, r.integers(-1, len(NAMES), len(d)), d.topic)


new = write(5000, 900, rare=0.06)
truth = new.topic.to_numpy()
alien = truth < 0


def score(pred):
    return {"верно": np.mean(pred == truth), "свои темы": np.mean(pred[~alien] == truth[~alien]), "узнаёт чужое": np.mean(pred[alien] == -1)}


def show(name, pred):
    s = score(pred)
    print(f"  {name:<44} верно {s['верно']:.1%}   свои темы {s['свои темы']:.1%}   узнаёт чужое {s['узнаёт чужое']:.0%}")
    return s["верно"]


for t, x in zip(new.topic[:5], new.text[:5]):
    print(f"  {'чужое' if t < 0 else NAMES[t]:<10} {x}")
raw = llm(new, 1)
acc_llm = show("LLM, в инструкции только названия тем", raw)

# %% [markdown]
# ## 3. Слова-подсказки, маленькая модель, LLM
#
# Правило: если есть слово из списка — тема найдена. Модель: TF-IDF по кусочкам слов и логистическая регрессия,
# как в К10. Архив для обучения прошлогодний, новых слов в нём нет.

# %%
WORDS = {"возврат": "верн|возврат|сдать обратно|компенс", "обмен": "помен|перенес|сдвин|переоформ|перебронир", "багаж": "багаж|чемодан|кладь|перевес", "оплата": "оплат|карт|списа",
         "промокод": "промокод|купон|скидк|балл|бонус", "вход": "войти|пароль|смс|аккаунт", "документы": "квитанц|справк|документ|ваучер|паспорт|чек", "отель": "номер|заселя|отел",
         "задержка": "задерж|отменили рейс|стыковк|вылет", "трансфер": "водител|машин|такси", "страховка": "страхов|полис", "питомец": "кошк|собак|животн|кот"}


def by_words(texts):
    return np.array([next((NAMES.index(k) for k, v in WORDS.items() if re.search(v, t)), -1) for t in texts])


class Small:
    """Маленькая модель: кусочки слов по 3–4 буквы и логистическая регрессия."""

    def __init__(self, texts, labels):
        self.words = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
        self.model = LogisticRegression(max_iter=300).fit(self.words.fit_transform(texts), labels)

    def __call__(self, texts):
        p = self.model.predict_proba(self.words.transform(texts))
        return self.model.classes_[p.argmax(1)], p.max(1)


acc_words = show("слова-подсказки", by_words(new.text))
SIZES = [60, 120, 250, 500, 1000, 2000, 5000]
learn = {}
for n in SIZES:
    runs = []
    for s in range(6 if n < 1000 else 3 if n < 5000 else 1):
        old = write(n, 10 * n + s, fresh=0)
        runs.append(score(Small(old.text, people(old, s))(new.text)[0]))
    learn[n] = pd.DataFrame(runs).mean()
learn = pd.DataFrame(learn).T
print("маленькая модель, размечено сообщений:")
print(learn.round(3).to_string())

fig, ax = style.figure()
ax.plot(SIZES, learn["верно"], color=style.C1, lw=2.4, marker="o", ms=6)
ax.axhline(acc_llm, color=style.C2, lw=2.2)
ax.axhline(acc_words, color=style.GREY, lw=2.2)
ax.set_xscale("log")
ax.set_xticks([60, 250, 1000, 5000], ["60", "250", "1 000", "5 000"])
ax.minorticks_off()
ax.set_ylim(0.3, 1.0)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("размеченных сообщений для обучения")
ax.set_ylabel("верно распознано")
ax.text(60, acc_llm + 0.015, "LLM без единого примера", color=style.INK, fontsize=9.5)
ax.text(5000, acc_words - 0.035, "слова-подсказки", color=style.INK, fontsize=9.5, ha="right")
ax.text(290, 0.725, "маленькая модель", color=style.INK, fontsize=9.5)
style.title(ax, "Сколько разметки нужно маленькой модели", "12 тем и «чужое», проверка на 5 000 новых сообщений; ошибки LLM заданы")
style.save(fig, IMG / "v2_curve.png")

# %% [markdown]
# ## 4. Где маленькая модель ломается: новая тема
#
# В июне «Чемодан» разрешил возить питомцев. В архиве таких обращений нет. Сколько примеров добавить?

# %%
pet, base = NAMES.index("питомец"), write(3000, 31, fresh=0)
base = base[base.topic != pet]
pool, exam = [d[d.topic == pet] for d in (write(30_000, 32, fresh=0), write(20_000, 33, rare=0.06))]
adds, seen = [0, 5, 10, 20, 50, 150], []
for k in adds:
    runs = []
    for s in range(3 if 0 < k < 150 else 1):
        extra = pool.sample(k, random_state=s)
        both = pd.concat([base, extra])
        runs.append(np.mean(Small(both.text, people(both, s))(exam.text)[0] == pet))
    seen.append(np.mean(runs))
llm_pet = [np.mean(llm(exam, 5) == pet), np.mean(llm(exam, 5, explained=["справка от ветеринара"]) == pet)]
print("узнаёт новую тему:", {k: f"{v:.0%}" for k, v in zip(adds, seen)}, f"; LLM со строкой в инструкции {llm_pet[0]:.0%}, с уточнением про справку {llm_pet[1]:.0%}")
flow = write(20_000, 33, rare=0.06)
_, sure = Small(base.text, people(base, 0))(flow.text)                                # модель, которая питомцев не видела
unsure = sure < np.quantile(sure, 0.1)
print(f"без единого примера: {np.mean(unsure[flow.topic == pet]):.0%} сообщений о питомцах попадают в 10% самых сомнительных")

fig, ax = style.figure(size=(8.0, 3.9))
ax.bar(range(len(adds)), seen, color=style.C1, width=0.6)
for i, v in enumerate(seen):
    ax.text(i, v + 0.02, style.pct(v), ha="center", color=style.INK, fontsize=9.5)
ax.axhline(llm_pet[0], color=style.C2, lw=2.2)
ax.text(-0.45, llm_pet[0] + 0.02, "LLM: в инструкцию дописали название темы", color=style.INK, fontsize=9.5)
ax.set_xticks(range(len(adds)), adds)
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("примеров новой темы в обучении")
ax.set_ylabel("узнаёт новую тему")
style.title(ax, "Новая тема «питомец»: сколько примеров нужно модели", "в обучении ещё около 2 950 сообщений о старых темах")
style.save(fig, IMG / "v2_new_topic.png")

# %% [markdown]
# ## 5. Проверка ста сообщений и строка в инструкции
#
# Ошибки LLM повторяются, поэтому их видно на небольшой выборке. Человек размечает 300 сообщений, мы сверяем
# с ответами LLM и выписываем фразы, где расхождение случилось хотя бы дважды.

# %%
check = write(300, 77, rare=0.06)
wrong = check[(llm(check, 2) != check.topic) & (check.second < 0) & (check.phrase != "")]
count = wrong.phrase.value_counts()
found = list(count[count >= 2].index)
print("повторяющиеся расхождения:", {k: int(v) for k, v in count.items() if v >= 2}, "; всего разошлись", int(np.sum(llm(check, 2) != check.topic)))
better = llm(new, 1, explained=found)
acc_better = show(f"LLM, в инструкцию дописали {len(found)} правил", better)
p100 = check.head(100)
hit = np.mean(llm(p100, 2) == p100.topic)
print(f"точность LLM по первым ста сообщениям: {hit:.0%} ± {1.96 * np.sqrt(hit * (1 - hit) / 100):.0%}; по всем 300: {np.mean(llm(check, 2) == check.topic):.0%} ± {1.96 * np.std(llm(check, 2) == check.topic) / np.sqrt(300):.0%}")

# %% [markdown]
# ## 6. Каскад
#
# Маленькая модель отвечает, когда уверена. Остальное уходит в LLM. Порог уверенности — ручка между ценой и качеством.

# %%
old = write(2000, 41, fresh=0)
small = Small(old.text, people(old, 0))
own, sure = small(new.text)
acc_small = show("маленькая модель, 2 000 примеров", own)
cuts = np.concatenate([[0], np.quantile(sure, np.linspace(0.02, 0.98, 49)), [1.01]])
sent = np.array([np.mean(sure < c) for c in cuts])
mix_raw = np.array([np.mean(np.where(sure < c, raw, own) == truth) for c in cuts])
mix = np.array([np.mean(np.where(sure < c, better, own) == truth) for c in cuts])
for share in (0.1, 0.2, 0.3, 0.5, 1.0):
    i = np.argmin(np.abs(sent - share))
    print(f"  в LLM уходит {sent[i]:.0%}: верно {mix[i]:.1%} (если инструкцию не уточнять — {mix_raw[i]:.1%})")
best = int(np.argmax(mix))
print(f"  лучший каскад: в LLM {sent[best]:.0%}, верно {mix[best]:.1%}")
fig, ax = style.figure()
ax.plot(sent, mix, color=style.C1, lw=2.4)
ax.plot(sent, mix_raw, color=style.C2, lw=2.2)
ax.set_xlim(0, 1)
ax.set_ylim(0.82, 1.0)
ax.set_yticks(np.arange(0.82, 1.001, 0.04))
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("доля сообщений, которые уходят в LLM")
ax.set_ylabel("верно распознано")
ax.text(0.98, mix[-1] - 0.012, "LLM с уточнённой инструкцией", ha="right", color=style.INK, fontsize=9.5)
ax.text(0.62, 0.878, "LLM, которой дали\nтолько названия тем", ha="right", va="center", color=style.INK, fontsize=9.5)
ax.text(0.01, mix[0] - 0.012, "только маленькая модель", color=style.INK, fontsize=9.5)
style.title(ax, "Каскад: сначала маленькая модель, сомнительное — в LLM", "маленькая модель обучена на 2 000 сообщений; слева всё решает она, справа — LLM")
style.save(fig, IMG / "v2_cascade.png")

# %% [markdown]
# ## 7. LLM размечает, маленькая модель работает
#
# Берём 5 000 свежих сообщений без разметки — новые слова в них уже есть, — просим LLM их разметить и учим маленькую модель.

# %%
archive = write(5000, 55)
acc_student_raw = show("ученик LLM, инструкция без уточнений", Small(archive.text, llm(archive, 3))(new.text)[0])
acc_student = show("ученик LLM с уточнённой инструкцией", Small(archive.text, llm(archive, 3, explained=found))(new.text)[0])
fresh_own, fresh_sure = Small(archive.text, people(archive, 3))(new.text)
acc_fresh = show("та же модель, если всё разметили люди", fresh_own)
limit = np.quantile(fresh_sure, 0.1)
acc_best = show("она же, а 10% самых сомнительных — в LLM", np.where(fresh_sure < limit, better, fresh_own))
print(f"разметка 5 000 сообщений людьми по 8 ₽ — {5000 * 8:,} ₽")

# %% [markdown]
# ## 8. Деньги
#
# Цены — параметры, а не факт: порядок взят из открытых прайс-листов на 31 декабря 2026 года (доллар — условно 80 ₽), ваши будут другими.
# LLM платится за каждое сообщение. Своя модель — один раз и потом за поддержку.

# %%
PRICE = {"малая LLM": (50, 200), "средняя LLM": (160, 800), "большая LLM": (640, 3200)}      # ₽ за миллион токенов: вход, выход
SHORT, LONG = (900, 10), (6500, 500)                                                         # токенов на сообщение: инструкция с текстом, ответ
CASES = {"малая LLM, короткая инструкция": ("малая LLM", SHORT), "средняя LLM, короткая инструкция": ("средняя LLM", SHORT),
         "большая LLM, короткая инструкция": ("большая LLM", SHORT), "большая LLM, длинная инструкция и рассуждения": ("большая LLM", LONG)}
LLM_START, LLM_CARE = 40_000, 10_000                 # подключить; каждый месяц проверять и править инструкцию
OWN_START, OWN_CARE = 150_000 + 2000 * 8, 21_000     # разработка и 2 000 меток по 8 ₽; переобучение, наблюдение и сервер в месяц


def per_message(case):
    (a, b), (x, z) = PRICE[CASES[case][0]], CASES[case][1]
    return (a * x + b * z) / 1e6


def year(per_day, case=None):
    return OWN_START + 12 * OWN_CARE if case is None else LLM_START + 12 * LLM_CARE + 365 * per_day * per_message(case)


print(f"своя модель: {year(0):,.0f} ₽ за первый год при любом потоке")
for k in CASES:
    even = (year(0) - LLM_START - 12 * LLM_CARE) / (365 * per_message(k))
    print(f"  {k:<46} {per_message(k):.3f} ₽ за сообщение; 10 000 в день — {365 * 10_000 * per_message(k):>12,.0f} ₽ в год; своя модель дешевле с {even:,.0f} сообщений в день")
flow = np.logspace(1.5, 5.5, 200)
fig, ax = style.figure(size=(8.4, 4.8))
for k, color in zip([list(CASES)[0], list(CASES)[1], list(CASES)[3]], (style.C3, style.C1, style.C2)):
    ax.plot(flow, [year(v, k) for v in flow], color=color, lw=2.3)
ax.axhline(year(0), color=style.INK, lw=1.8, ls="--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e5, 3e7)
ax.set_xticks([100, 1000, 10_000, 100_000], ["100", "1 000", "10 000", "100 000"])
ax.set_yticks([1e5, 1e6, 1e7], ["100 тыс.", "1 млн", "10 млн"])
ax.minorticks_off()
ax.set_xlabel("сообщений в день")
ax.set_ylabel("₽ за первый год")
ax.text(3e5, year(0) * 0.72, "своя маленькая модель", color=style.INK, fontsize=9.5, ha="right")
ax.text(3000, 1.1e7, "большая LLM, длинная\nинструкция, рассуждения", color=style.INK, fontsize=9.5, ha="right", va="center")
ax.text(4.2e4, 4.6e6, "средняя, короткая\nинструкция", color=style.INK, fontsize=9.5, ha="right", va="center")
ax.text(3e5, 7.4e5, "малая, короткая\nинструкция", color=style.INK, fontsize=9.5, ha="right", va="center")
style.title(ax, "Сколько стоит год сортировки сообщений", "цены условные, порядок — с открытых прайс-листов; обе шкалы логарифмические")
style.save(fig, IMG / "v2_cost.png")

# %% [markdown]
# ## 9. Цена ошибки
#
# Сообщение попало не туда — его читает чужой оператор и пересылает. Пусть это 15 ₽ его времени. Поток — 10 000 в день.

# %%
MISS, DAY = 15, 10_000
cheap, mid = per_message("малая LLM, короткая инструкция"), per_message("средняя LLM, короткая инструкция")
i20 = int(np.argmin(np.abs(sent - 0.2)))
CARE = 12 * OWN_CARE
PLANS = {   # точность, ₽ за год вне зависимости от потока, ₽ за каждое сообщение
    "слова-подсказки": (acc_words, 30_000 + 12 * 5_000, 0),
    "LLM, только названия тем": (acc_llm, LLM_START + 12 * LLM_CARE, mid),
    "LLM, уточнённая инструкция": (acc_better, LLM_START + 12 * LLM_CARE + 300 * 8, mid),
    "модель, 2 000 старых меток": (acc_small, OWN_START + CARE, 0),
    "ученик LLM": (acc_student, 150_000 + 300 * 8 + 5000 * mid + CARE, 0),
    f"старая модель, {sent[i20]:.0%} в LLM": (mix[i20], OWN_START + LLM_START + 300 * 8 + CARE + 12 * LLM_CARE, sent[i20] * mid),
    "модель, 5 000 свежих меток": (acc_fresh, 150_000 + 5000 * 8 + CARE, 0),
    "она же, 10% в LLM": (acc_best, 150_000 + 5000 * 8 + CARE + LLM_START + 300 * 8 + 12 * LLM_CARE, 0.1 * mid),
}


def bill(plan, day, miss):
    a, fix, each = PLANS[plan]
    return fix + 365 * day * each, 365 * day * (1 - a) * miss


for day in (DAY, 200):
    t = pd.DataFrame([(k, PLANS[k][0], *bill(k, day, MISS)) for k in PLANS], columns=["способ", "верно", "сам способ, ₽", "ошибки, ₽"])
    t["всего, ₽"] = t["сам способ, ₽"] + t["ошибки, ₽"]
    print(f"поток {day:,} в день, средняя LLM ({mid:.3f} ₽ за сообщение), ошибка стоит {MISS} ₽, первый год:")
    print(t.to_string(index=False, formatters={"верно": "{:.1%}".format, **{c: "{:,.0f}".format for c in t.columns[2:]}}))
    print(f"  один процентный пункт ошибок = {365 * day * 0.01 * MISS:,.0f} ₽ в год; дешевле всего — {t.loc[t['всего, ₽'].idxmin(), 'способ']}")
    if day == DAY:
        table = t

fig, ax = style.figure(size=(8.6, 4.4))
pos = np.arange(len(table))[::-1]
ax.barh(pos, table["сам способ, ₽"] / 1e6, color=style.C1, height=0.6, edgecolor="white", linewidth=1.5)
ax.barh(pos, table["ошибки, ₽"] / 1e6, left=table["сам способ, ₽"] / 1e6, color=style.C2, height=0.6, edgecolor="white", linewidth=1.5)
for p, a, v in zip(pos, table["верно"], table["всего, ₽"] / 1e6):
    ax.text(v + 0.25, p, f"{style.fmt(v, 1)} млн · верно {style.pct(a)}", va="center", color=style.INK, fontsize=9.5)
ax.set_yticks(pos, table["способ"])
ax.set_xlim(0, table["всего, ₽"].max() / 1e6 * 1.28)
ax.set_xlabel("млн ₽ за первый год: синее — сам способ, оранжевое — цена ошибок")
ax.grid(axis="y", visible=False)
style.title(ax, "Полная цена восьми способов", "10 000 сообщений в день, ошибка стоит 15 ₽, средняя LLM; цены условные")
style.save(fig, IMG / "v2_total.png")

# %% [markdown]
# ## 10. Карта: что дешевле при вашем потоке и вашей цене ошибки
#
# Сведём восемь способов к четырём: слова, только LLM, своя модель, своя модель с помощью LLM.

# %%
KIND = {k: 0 if "слова" in k else 1 if k.startswith("LLM") else 3 if "в LLM" in k else 2 for k in PLANS}
days, misses = np.logspace(1.5, 5, 141), np.logspace(0, np.log10(300), 121)
total = np.array([[[sum(bill(k, d, m)) for d in days] for m in misses] for k in PLANS])
win = np.array([KIND[k] for k in PLANS])[total.argmin(0)]
from matplotlib.colors import ListedColormap

fig, ax = style.figure(size=(8.4, 4.8))
ax.pcolormesh(days, misses, win, cmap=ListedColormap([style.GREY, style.C2, style.C1, style.C3]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([100, 1000, 10_000, 100_000], ["100", "1 000", "10 000", "100 000"])
ax.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
ax.minorticks_off()
ax.grid(visible=False)
ax.set_xlabel("сообщений в день")
ax.set_ylabel("цена одной ошибки, ₽")
for kind, name in enumerate(["слова-подсказки", "только LLM", "своя модель", "своя модель,\nсомнительное — в LLM"]):
    m, d = np.where(win == kind)
    if len(m):
        ax.text(np.exp(np.log(days[d]).mean()), np.exp(np.log(misses[m]).mean()), name, ha="center", va="center", color="white" if kind else style.INK, fontweight="bold", fontsize=10.5)
        print(f"  {name!r}: {np.mean(win == kind):.0%} карты")
style.title(ax, "Какой способ дешевле всего за первый год", "условия из этого урока; точность и цены — свои для каждой задачи")
style.save(fig, IMG / "v2_map.png")

# %% [markdown]
# ## Задания
#
# 1. Увеличьте цену ошибки до 150 ₽ (сообщение о болезни в поездке ушло в маркетинг). Какой способ теперь дешевле всего и почему?
# 2. Замените среднюю LLM малой, а потом большой с длинной инструкцией. Как сдвигаются границы на карте?
# 3. Задайте `fresh=0.4` в проверочных сообщениях: язык клиентов сильно изменился. Кто пострадал сильнее и помогает ли ученик LLM?
# 4. Уберите из `found` все правила, кроме двух самых частых. Сколько точности даёт каждая строка инструкции?
