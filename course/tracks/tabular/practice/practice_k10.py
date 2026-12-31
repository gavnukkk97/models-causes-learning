"""Практика К10. Тексты: мешок слов, TF-IDF, темы, разметка и честная доля жалоб.

Запуск из корня репозитория: python course/tracks/tabular/practice/practice_k10.py
Рисунки сохраняются в course/tracks/tabular/images/.
"""

# %% [markdown]
# # К10. Тексты: о чём пишут клиенты
#
# В поддержку «Чемодана» пришло 12 000 обращений за двенадцать недель. Руководитель спрашивает: «Сколько
# из них про возврат денег и растёт ли эта доля?» Прочитать всё нельзя, а ответить надо числом.
#
# В этой практике мы:
# 1. превратим текст в таблицу: мешок слов, основы слов, TF-IDF;
# 2. поищем темы без разметки и проверим, повторяются ли они;
# 3. разметим случайные обращения вдвоём и измерим согласие;
# 4. сравним правило по ключевым словам и обученный классификатор;
# 5. увидим, что доля из классификатора смещена, и исправим её;
# 6. используем быстрого, но ошибающегося разметчика — например, языковую модель — и не дадим себя обмануть.
#
# Тексты синтетические: их собирает генератор из фраз. Настоящая тема каждого обращения известна.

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
IMG = ROOT / "course" / "tracks" / "tabular" / "images"

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score

from lib import style

style.setup()

# %% [markdown]
# ## 1. Обращения
#
# Шесть тем. Слова пересекаются нарочно, как в жизни: «деньги» есть и в возвратах, и в жалобах на цену,
# «отменили» — и про рейс, и про бронь, «жду ответа» — где угодно.

# %%
TOPICS = ["возврат", "отель", "цена", "приложение", "поддержка", "рейс"]
TEXT = {
    "возврат": ["верните деньги за отменённую бронь", "жду возврат уже {n} дней", "деньги на карту так и не пришли", "когда вернут оплату", "отменил поездку, а возврата нет", "вернули только часть суммы", "хочу вернуть билет", "обещали вернуть за неделю, прошло {n} дней", "где мои деньги", "удержали штраф при возврате", "оформил отмену, средства не поступили", "сумма возврата меньше оплаченной"],
    "отель": ["в номере было грязно", "отель не нашёл нашу бронь", "нас не заселили до вечера", "номер не похож на фотографии", "завтрак не включили, хотя обещали", "в отеле шумно и холодно", "администратор потребовал доплату при заселении", "кондиционер в номере не работал", "вместо моря окна на стройку", "заселили в другой номер", "полотенца не меняли {n} дней", "до пляжа идти {n} минут, а не пять"],
    "цена": ["цена выросла на последнем шаге", "почему такой сервисный сбор", "на другом сайте дешевле", "билет подорожал, пока вводил данные", "промокод не сработал", "скидку обещали, но не дали", "за багаж взяли отдельно", "итоговая сумма больше, чем в поиске", "списали деньги за ненужную страховку", "цены в выдаче не настоящие", "сбор за оплату картой это слишком", "кешбэк не начислили"],
    "приложение": ["приложение вылетает на оплате", "не могу войти в аккаунт", "код из смс не приходит", "экран оплаты зависает", "после обновления пропали мои билеты", "кнопка купить не нажимается", "приложение требует обновить и не обновляется", "не открывается посадочный талон", "поиск крутится и ничего не находит", "ошибка при вводе паспорта", "не сохраняются данные пассажиров", "уведомления приходят ночью"],
    "поддержка": ["поддержка не отвечает", "жду ответа {n} часов", "оператор бросил трубку", "бот отвечает одно и то же", "третий раз пишу, никто не помог", "чат закрыли без ответа", "оператор не знает правил", "обещали перезвонить и не перезвонили", "на линии ждал {n} минут", "отвечают отписками", "переключают с одного оператора на другого", "хочу поговорить с живым человеком"],
    "рейс": ["рейс отменили, что делать", "вылет перенесли на {n} часов", "опоздали на стыковку из-за задержки", "авиакомпания изменила время рейса", "нам не сообщили об отмене рейса", "самолёт задержали, пропал трансфер", "рейс перенесли на другой день", "потеряли багаж", "посадку закрыли раньше времени", "поменяли аэропорт вылета", "не хватило мест на рейсе", "в билете указан неверный терминал"],
}
START = ["", "", "", "здравствуйте, ", "добрый день, ", "помогите, ", "это ужасно, ", "очень расстроены, "]
END = ["", "", "", " спасибо", " жду ответа", " больше не буду у вас покупать", " прошу разобраться", " это нормально?"]
CITY = ["", "", "", " в Сочи", " в Казани", " из Москвы", " в Анталье", " в Ереване"]
BASE = np.array([0.10, 0.20, 0.18, 0.20, 0.12, 0.20])


def share_refund(week):
    """Доля обращений о возврате: 10% до девятой недели, дальше растёт — поменяли правила отмены."""
    return 0.10 if week < 8 else 0.10 + 0.03 * (week - 7)


def typo(s, r):
    if len(s) > 12 and r.random() < 0.25:                                        # опечатка: пропала буква
        i = r.integers(3, len(s) - 3)
        s = s[:i] + s[i + 1:]
    return s


def make_texts(per_week=1000, weeks=12, seed=0):
    r = np.random.default_rng(seed)
    out, topic, when = [], [], []
    for w in range(weeks):
        p = BASE.copy()
        p[0] = share_refund(w)
        p[1:] *= (1 - p[0]) / p[1:].sum()
        for t in r.choice(6, per_week, p=p):
            s = r.choice(TEXT[TOPICS[t]])
            if r.random() < 0.35:                                                 # вторая фраза — той же темы
                s += ", " + r.choice(TEXT[TOPICS[t]])
            if r.random() < 0.18:                                                 # или попутная жалоба на другое
                s += ", " + r.choice(TEXT[TOPICS[r.integers(6)]])
            s = s.replace("{n}", str(r.integers(2, 30)))
            out.append(typo(r.choice(START) + s + r.choice(CITY) + r.choice(END), r)); topic.append(t); when.append(w)
    return np.array(out, dtype=object), np.array(topic), np.array(when)


docs, topic, week = make_texts()
is_refund = (topic == 0).astype(int)
N = len(docs)
r = np.random.default_rng(1)
for i in r.choice(N, 5, replace=False):
    print(f"[{TOPICS[topic[i]]}] {docs[i]}")
print(f"обращений {N}, слов в среднем {np.mean([len(d.split()) for d in docs]):.1f}; настоящая доля возвратов {is_refund.mean():.3f}, по неделям", " ".join(f"{is_refund[week == w].mean():.2f}" for w in range(12)))

# %% [markdown]
# ## 2. Мешок слов и TF-IDF
#
# Строка — обращение, столбец — слово, в клетке — сколько раз встретилось. Порядок слов теряется. В русском
# у слова десяток форм, поэтому сначала отрезаем окончания. Это грубая замена настоящей лемматизации, зато
# в одну строчку и без библиотек.

# %%
ENDINGS = re.compile(r"(ами|ями|ого|его|ому|ему|ыми|ими|ают|яют|ает|яет|ует|ают|или|али|ела|ели|ить|ать|ять|еть|ой|ей|ою|ую|юю|ая|яя|ое|ее|ые|ие|ых|их|ом|ем|ам|ям|ах|ях|ов|ев|ит|ет|ут|ют|ат|ят|ла|ло|ли|ть|а|я|о|е|ы|и|у|ю|ь|й)$")
words = lambda s: re.findall(r"[а-яё]{2,}", s.lower().replace("ё", "е"))
stems = lambda s: [ENDINGS.sub("", w) if len(w) > 4 else w for w in words(s)]
STOP = set(stems("и в во на не что за из до по при от же ли бы это так уже как мы нас нам вы вас но или ее его их то все еще здравствуйте добрый день помогите спасибо прошу"))
clean = lambda s: [w for w in stems(s) if w not in STOP]
for name, f in [("слова как есть", words), ("без окончаний", stems), ("без окончаний и служебных", clean)]:
    X = CountVectorizer(analyzer=f).fit_transform(docs)
    print(f"{name:<26} столбцов {X.shape[1]:>5}, заполнено {X.nnz / X.shape[0] / X.shape[1]:.4f}")
print("пример:", docs[7], "→", clean(docs[7]))

tf = TfidfVectorizer(analyzer=clean, min_df=5, sublinear_tf=True)
X = tf.fit_transform(docs)
vocab = tf.get_feature_names_out()
idf = dict(zip(vocab, tf.idf_))
print("вес слова IDF:", ", ".join(f"{w} {idf[w]:.1f}" for w in ["ответ", "оплат", "деньг", "возврат", "промокод"] if w in idf))
q = tf.transform(["верните пожалуйста деньги за билет"])
near = np.argsort(-(X @ q.T).toarray().ravel())
seen_, shown = set(), 0
for i in near:
    if docs[i] not in seen_ and shown < 3:
        seen_.add(docs[i]); shown += 1
        print(f"похожее ({(X[i] @ q.T).toarray()[0, 0]:.2f}): {docs[i]}")

# %% [markdown]
# ## 3. Темы без разметки
#
# Тема — набор весов слов; обращение — смесь тем. Ищем шесть тем двумя способами (LDA и NMF), с разным
# случайным стартом. Число тем и их названия задаёт человек.

# %%
counts = CountVectorizer(analyzer=clean, min_df=5)
C = counts.fit_transform(docs)


def topics(kind, k, seed):
    if kind == "NMF":
        m = NMF(k, init="random", random_state=seed, max_iter=400, tol=1e-3)
        return m.fit_transform(X), m.components_
    m = LatentDirichletAllocation(k, random_state=seed, max_iter=5, learning_method="online", batch_size=2048, doc_topic_prior=0.1, topic_word_prior=0.05)
    return m.fit_transform(C), m.components_


found = {}
for kind in ("LDA", "NMF"):
    res = [topics(kind, 6, s) for s in range(6)]
    lab = [D.argmax(1) for D, _ in res]
    truth_fit = [adjusted_rand_score(topic, a) for a in lab]
    pair = [adjusted_rand_score(lab[i], lab[j]) for i in range(6) for j in range(i)]
    found[kind] = (res, lab, truth_fit)
    print(f"{kind}: совпадение с настоящими темами (ARI) по шести стартам", " ".join(f"{v:.2f}" for v in truth_fit), f"; между собой в среднем {np.mean(pair):.2f}")
kind = max(found, key=lambda k: max(found[k][2]))
b = int(np.argmax(found[kind][2]))
D, comp = found[kind][0][b]
names = counts.get_feature_names_out() if kind == "LDA" else vocab
print(f"лучший старт: {kind}")
for t in range(6):
    mine = D.argmax(1) == t
    mix = np.bincount(topic[mine], minlength=6) / mine.sum()
    print(f"тема {t + 1}: {', '.join(names[np.argsort(-comp[t])[:7]])} | обращений {mine.sum()}, из них {', '.join(f'{TOPICS[j]} {mix[j]:.0%}' for j in np.argsort(-mix)[:2])}")
lab6 = found[kind][1][b]
own = int(np.argmax([np.mean(topic[lab6 == t] == 0) for t in range(6)]))
print(f"доля «темы возвратов» без разметки {np.mean(lab6 == own):.3f} при настоящей {is_refund.mean():.3f}")

# %%
order = [0, 1, 2, 3, 4, 5]
M_ = np.array([[np.mean(lab6[topic == j] == t) for t in range(6)] for j in order])
cols = []
for j in order:                                                                  # столбцы — в порядке настоящих тем, насколько получится
    cand = [t for t in np.argsort(-M_[j]) if t not in cols]
    cols.append(cand[0])
fig, ax = style.figure(size=(8.2, 5.0))
ax.imshow(M_[:, cols], cmap=style.SEQ, vmin=0, vmax=1, aspect="auto")
for i in range(6):
    for j in range(6):
        v = M_[i, cols[j]]
        style.label(ax, j, i, f"{v:.0%}", ha="center", color="#ffffff" if v > 0.5 else style.INK)
ax.set_xticks(range(6), ["\n".join(names[np.argsort(-comp[t])[:5]]) for t in cols])
ax.set_yticks(range(6), [TOPICS[j] for j in order])
ax.grid(visible=False)
ax.set_xlabel("найденная тема: пять самых тяжёлых слов")
ax.set_ylabel("о чём обращение на самом деле")
style.title(ax, "Куда попали обращения каждой темы", f"{kind}, шесть тем, лучший из шести стартов; в строке 100%")
style.save(fig, IMG / "k10_topics.png")

# %% [markdown]
# ## 4. Разметка: два человека и согласие
#
# Берём случайные 600 обращений, их независимо читают двое. Люди тоже ошибаются: особенно когда в тексте
# две жалобы. Каппа показывает, насколько они согласны сверх случайного совпадения.

# %%
r = np.random.default_rng(3)


def human(t, r, miss=0.06, false=0.015):
    """Ответ «про возврат?» с ошибками: иногда пропустит, иногда увидит лишнее."""
    u = r.random(len(t))
    return np.where(t == 1, u >= miss, u < false).astype(int)


lot = r.permutation(N)[:600]
one, two = human(is_refund[lot], r), human(is_refund[lot], r)
agree = np.mean(one == two)
chance = one.mean() * two.mean() + (1 - one.mean()) * (1 - two.mean())
print(f"600 обращений, двое: согласны в {agree:.3f}, случайно совпали бы в {chance:.3f}, каппа {(agree - chance) / (1 - chance):.2f}; спорных {int(np.sum(one != two))}")
lazy = np.zeros(600, int)
print(f"третий всегда отвечает «нет»: согласие с первым {np.mean(one == lazy):.3f}, каппа {(np.mean(one == lazy) - (1 - one.mean())) / one.mean():.2f}")
gold = is_refund[lot]                                                            # спорные разобрали вместе — считаем итог верным

# %% [markdown]
# ## 5. Правило или модель
#
# Базовый вариант — ключевые слова. Модель — логистическая регрессия на TF-IDF, обученная на размеченных.

# %%
rest = np.setdiff1d(np.arange(N), lot)
KEY = re.compile(r"возврат|верн|деньги")
rule = np.array([bool(KEY.search(d)) for d in docs]).astype(int)


def report(name, pred):
    p, t = pred[rest], is_refund[rest]
    tp = np.sum(p * t)
    print(f"{name:<34} точность {tp / p.sum():.3f}, полнота {tp / t.sum():.3f}, доля «возвратов» {p.mean():.3f} при настоящей {t.mean():.3f}")


def learn(A, t):
    """Логистическая регрессия; признаки умножены на 4,5 — то же, что ослабить штраф за веса в 20 раз."""
    return LogisticRegression(max_iter=500).fit(4.5 * A, t)


report("правило: возврат | верн | деньги", rule)
size_f1 = {}
V = TfidfVectorizer(analyzer=clean, min_df=1, sublinear_tf=True).fit_transform(docs)
for n in (50, 100, 200, 400, 600):
    f = []
    for s in range(12):
        i = np.random.default_rng(s).permutation(N)[:n]
        if is_refund[i].sum() < 2:
            continue
        test = np.setdiff1d(rest, i)                                             # проверяем на тех, кого модель не видела
        p, t = learn(V[i], is_refund[i]).predict(4.5 * V[test]), is_refund[test]
        f.append(2 * np.sum(p * t) / (p.sum() + t.sum()))
    size_f1[n] = np.mean(f)
p, t = rule[rest], is_refund[rest]
print("F1 модели при разном числе размеченных:", "; ".join(f"{n}: {v:.2f}" for n, v in size_f1.items()), f"; у правила {2 * np.sum(p * t) / (p.sum() + t.sum()):.2f}")
model = learn(X[lot], gold)
pred = model.predict(4.5 * X)
report("модель на 600 размеченных", pred)
w = np.argsort(-model.coef_[0])[:8]
print("самые «возвратные» основы:", ", ".join(vocab[w]))

# %% [markdown]
# ## 6. Доля из классификатора — не доля
#
# Классификатор пропускает одни обращения и захватывает другие. Ошибки не обязаны сократиться. Но если на
# случайной размеченной выборке посмотреть, на сколько он ошибся, эту разницу можно прибавить:
#
# доля = средний ответ классификатора по неразмеченным + средняя разница «человек − классификатор» по
# размеченным.
#
# Размеченная выборка здесь — отдельная: на обучающей классификатор ошибается меньше обычного.

# %%
r = np.random.default_rng(5)
check = r.choice(rest, 400, replace=False)
others = np.setdiff1d(rest, check)


def corrected(auto_all, auto_lab, human_lab):
    """Доля с поправкой по размеченным и её стандартная ошибка (prediction-powered inference)."""
    d = human_lab - auto_lab
    return auto_all.mean() + d.mean(), np.sqrt(auto_all.var() / len(auto_all) + d.var(ddof=1) / len(d))


true = is_refund[rest].mean()
for name, a in [("правило", rule), ("модель", pred)]:
    est, se = corrected(a[others], a[check], is_refund[check])
    print(f"{name}: сырая доля {a[rest].mean():.3f}, с поправкой {est:.3f} ± {1.96 * se:.3f}")
h = is_refund[check]
print(f"только 400 размеченных: {h.mean():.3f} ± {1.96 * h.std(ddof=1) / 20:.3f}; настоящая {true:.3f}")
print(f"если бы и 600 обучающих пошли в прямую оценку: 1 000 прочитанных дают ±{1.96 * np.sqrt(true * (1 - true) / 1000):.3f}")

# %% [markdown]
# ## 7. Быстрый разметчик, который ошибается
#
# Языковая модель разметит все 12 000 обращений за вечер. Здесь её заменяет имитация: она находит 94%
# возвратов, но считает «возвратом» 4% остальных.
# Сравним три ответа на вопрос «какая доля про возврат»: поверить ей на слово, взять только 400
# обращений, размеченных людьми, или соединить.

# %%
SENS, FALSE, LAB = 0.94, 0.04, 400


def robot(t, r):
    u = r.random(len(t))
    return np.where(t == 1, u < SENS, u < FALSE).astype(int)


def experiment(p, n, lab, r, reader=None):
    """Один поток обращений: три оценки доли (значение, стандартная ошибка). reader — человек с ошибками."""
    t = (r.random(n) < p).astype(int)
    a = robot(t, r)
    i = np.zeros(n, bool); i[:lab] = True                                        # строки и так случайны
    h = t[i] if reader is None else reader(t[i], r)
    naive = (a.mean(), np.sqrt(a.var() / n))
    hand = (h.mean(), np.sqrt(h.var(ddof=1) / lab))
    return {"верим модели": naive, "только люди": hand, "вместе": corrected(a[~i], a[i], h)}


r = np.random.default_rng(7)
p0, runs = round(is_refund.mean(), 3), []
for _ in range(2000):
    runs.append(experiment(p0, 12_000, LAB, r))
for k in runs[0]:
    e, s = np.array([x[k][0] for x in runs]), np.array([x[k][1] for x in runs])
    print(f"{k:<13} средняя оценка {e.mean():.3f}, ширина ±{1.96 * s.mean():.3f}, интервал накрыл правду в {np.mean(np.abs(e - p0) <= 1.96 * s):.3f} случаев")
w_h, w_c = np.mean([x["только люди"][1] for x in runs]), np.mean([x["вместе"][1] for x in runs])
print(f"поправка заменяет {(w_h / w_c) ** 2:.1f}× ручной разметки: 400 вместе с моделью ≈ {400 * (w_h / w_c) ** 2:.0f} без неё")


def worth(p, sens, false, n=12_000, lab=LAB):
    """Сколько ручных обращений заменяет одно прочитанное, если рядом есть робот; меньше 1 — робот мешает."""
    raw, miss = p * sens + (1 - p) * false, p * (1 - sens) + (1 - p) * false
    return (p * (1 - p) / lab) / (raw * (1 - raw) / (n - lab) + (miss - (p - raw) ** 2) / lab)


print("одно прочитанное заменяет при ложных 4, 10, 12%:", " ".join(f"{worth(p0, SENS, f):.2f}" for f in (0.04, 0.10, 0.12)))
F = np.linspace(0, 0.2, 2001)
print("робот перестаёт помогать при ложных: " + "; ".join(f"полнота {s:.0%} — {F[np.argmax(np.array([worth(p0, s, f) for f in F]) < 1)]:.1%}" for s in (0.94, 0.80, 0.60)))
alone = [experiment(p0, 12_000, LAB, r, human)["вместе"] for _ in range(2000)]
print(f"читает один человек с ошибками из раздела 4: «вместе» в среднем {np.mean([e for e, _ in alone]):.3f}, накрыто {np.mean([abs(e - p0) <= 1.96 * s for e, s in alone]):.3f}")

fig, axes = style.figure(1, 3, size=(11, 4.2), sharey=True)
for ax, (k, c) in zip(axes, [("верим модели", style.C2), ("только люди", style.C3), ("вместе", style.C1)]):
    for j, x in enumerate(runs[:25]):
        e, s = x[k]
        ax.plot([e - 1.96 * s, e + 1.96 * s], [j, j], color=c, lw=2, alpha=0.6)
        ax.plot([e], [j], "o", color=c, ms=4)
    ax.axvline(p0, color=style.TRUTH, ls="--", lw=1.4)
    ax.set_xlim(0.07, 0.185)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", visible=False)
style.title(axes[0], "Верим модели", "12 000 ответов модели")
style.title(axes[1], "Только люди", "400 размеченных вручную")
style.title(axes[2], "Вместе", "12 000 ответов и поправка по 400")
axes[1].set_xlabel("доля обращений о возврате; 25 повторов, пунктир — правда")
style.save(fig, IMG / "k10_ppi.png")

# %% [markdown]
# ## 8. Динамика: где модель покажет рост меньше настоящего

# %%
r = np.random.default_rng(9)
auto = robot(is_refund, r)
truth_w = np.array([is_refund[week == w].mean() for w in range(12)])
raw_w = np.array([auto[week == w].mean() for w in range(12)])
fix, se_w = [], []
for w in range(12):
    i = np.where(week == w)[0]
    lab = r.choice(i, 150, replace=False)
    e, s = corrected(auto[np.setdiff1d(i, lab)], auto[lab], is_refund[lab])
    fix.append(e); se_w.append(s)
fix, se_w = np.array(fix), np.array(se_w)
early, late = slice(0, 8), slice(10, 12)
print(f"за всё время: настоящая доля {is_refund.mean():.3f}, модель как есть {auto.mean():.3f}")
print("по неделям: настоящая", " ".join(f"{v:.2f}" for v in truth_w)); print("модель как есть      ", " ".join(f"{v:.2f}" for v in raw_w)); print("с поправкой          ", " ".join(f"{v:.2f}" for v in fix))
for n, v in [("настоящая", truth_w), ("модель", raw_w), ("с поправкой", fix)]:
    print(f"{n}: недели 1–8 {v[early].mean():.3f}, недели 11–12 {v[late].mean():.3f}, рост в {v[late].mean() / v[early].mean():.2f} раза")
se_e, se_l = np.sqrt((se_w[early] ** 2).sum()) / 8, np.sqrt((se_w[late] ** 2).sum()) / 2
print(f"с поправкой: недели 1–8 {fix[early].mean():.3f} ± {1.96 * se_e:.3f}, недели 11–12 {fix[late].mean():.3f} ± {1.96 * se_l:.3f}; одна неделя ± {1.96 * se_w.mean():.3f}")
g, sg = fix[late].mean() / fix[early].mean(), np.hypot(se_l / fix[late].mean(), se_e / fix[early].mean())
print(f"рост с поправкой {g:.2f} раза, 95% интервал от {g * np.exp(-1.96 * sg):.1f} до {g * np.exp(1.96 * sg):.1f}; модель завышает на {100 * (raw_w - truth_w)[early].mean():.1f} и {100 * (raw_w - truth_w)[late].mean():.1f} пункта")
fig, ax = style.figure(size=(8.6, 4.2))
x = np.arange(1, 13)
ax.plot(x, raw_w, "o-", color=style.C2, label="модель как есть")
ax.errorbar(x, fix, yerr=1.96 * se_w, fmt="o-", color=style.C1, lw=2, elinewidth=1.4, capsize=0, label="с поправкой, 150 размеченных в неделю")
ax.plot(x, truth_w, color=style.TRUTH, ls="--", lw=1.4, label="настоящая доля")
ax.set_ylim(0, 0.33)
ax.set_xticks(x)
ax.set_xlabel("неделя")
ax.set_ylabel("доля обращений о возврате")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend(loc="upper left")
style.title(ax, "Доля обращений о возврате", "1 000 обращений в неделю; правила отмены поменяли с девятой")
style.save(fig, IMG / "k10_weeks.png")

# %% [markdown]
# ## Задания
#
# 1. Допишите в `KEY` слова, которых не хватает правилу. До какого F1 вы дойдёте за десять минут, не глядя в
#    список фраз генератора?
# 2. Ищите не шесть, а четыре и двенадцать тем. Что случилось с возвратами?
# 3. Размечайте для поправки не случайные обращения, а только те, где робот ответил «да». Куда уйдёт оценка?
# 4. При каком качестве робота поправка перестаёт экономить ручную разметку? Меняйте `SENS` и `FALSE`.
