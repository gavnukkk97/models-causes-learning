"""Практика П1. Причинный эффект как контрфакт.

Запуск из корня репозитория: python course/tracks/causal/practice/practice_c1.py
Рисунки сохраняются в course/tracks/causal/images/.
"""

# %% [markdown]
# # П1. Причинный эффект как контрфакт
#
# «Чемодан» отправил пуш «−10% на отели до воскресенья». Через неделю CRM-менеджер
# приносит цифры: среди получивших пуш купили заметно чаще, чем среди не получивших.
# Вопрос: **сколько покупок принёс пуш?**
#
# В этой практике мы:
# 1. на десяти пользователях увидим обе половины таблицы потенциальных исходов — видимую и невидимую;
# 2. на большой синтетической аудитории сравним ассоциацию в логах с настоящим эффектом;
# 3. посчитаем разность рисков, отношение рисков и отношение шансов — и для ассоциации, и для эффекта;
# 4. увидим, что отношение шансов «не схлопывается»: общее ОШ не равно ОШ в сегментах даже в A/B-тесте.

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
from matplotlib.patches import Rectangle

from lib import style
from lib.world import logistic, make_users

style.setup()


def odds(p):
    return p / (1 - p)


def measures(p1, p0):
    """Разность рисков, отношение рисков и отношение шансов для двух долей."""
    return {"RD": p1 - p0, "RR": p1 / p0, "OR": odds(p1) / odds(p0)}


# %% [markdown]
# ## 1. Десять пользователей и две половины таблицы
#
# У каждого пользователя два **потенциальных исхода**: Y(1) — купил бы он, если бы получил пуш,
# и Y(0) — купил бы, если бы не получил. В симуляции мы задаём оба. Пары (Y(0), Y(1))
# бывают четырёх типов:
#
# - «всегда» (1, 1) — купит и без пуша;
# - «никогда» (0, 0) — не купит в любом случае;
# - «убеждаемый» (0, 1) — купит только с пушем;
# - «отпугнутый» (1, 0) — купил бы, но пуш его раздражает, и он не покупает.
#
# Пуш CRM отправила пятерым самым активным. В логах для каждого виден только один исход —
# тот, что соответствует фактическому воздействию.

# %%
TYPES = {"всегда": (1, 1), "никогда": (0, 0), "убеждаемый": (0, 1), "отпугнутый": (1, 0)}
ten = pd.DataFrame({
    "имя": ["Аня", "Борис", "Вера", "Глеб", "Дина", "Егор", "Жанна", "Илья", "Карина", "Лев"],
    "активный": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    "тип": ["всегда", "всегда", "убеждаемый", "никогда", "всегда",
            "никогда", "убеждаемый", "отпугнутый", "никогда", "никогда"],
})
ten["Y0"] = ten["тип"].map(lambda t: TYPES[t][0])
ten["Y1"] = ten["тип"].map(lambda t: TYPES[t][1])
ten["A"] = ten["активный"]                       # пуш получили активные
ten["Y"] = np.where(ten["A"] == 1, ten["Y1"], ten["Y0"])   # согласованность: видим Y(A)
ten["эффект"] = ten["Y1"] - ten["Y0"]
print(ten.to_string(index=False))

ace10 = ten["Y1"].mean() - ten["Y0"].mean()
naive10 = ten.loc[ten.A == 1, "Y"].mean() - ten.loc[ten.A == 0, "Y"].mean()
print(f"\nДоля купивших, если бы пуш получили все: {ten['Y1'].mean():.1f}; если бы никто: {ten['Y0'].mean():.1f}")
print(f"Средний причинный эффект (разность рисков) на десятерых: {ace10:+.1f}")
print(f"В логах: купили {ten.loc[ten.A == 1, 'Y'].mean():.1f} получивших и {ten.loc[ten.A == 0, 'Y'].mean():.1f} не получивших;"
      f" наивная разность {naive10:+.1f}")
print("Индивидуальные эффекты:", dict(zip(ten["имя"], ten["эффект"])))

m_causal10 = measures(ten["Y1"].mean(), ten["Y0"].mean())
m_assoc10 = measures(ten.loc[ten.A == 1, "Y"].mean(), ten.loc[ten.A == 0, "Y"].mean())
print("Эффект:     RD {RD:+.2f}  RR {RR:.2f}  OR {OR:.2f}".format(**m_causal10))
print("Ассоциация: RD {RD:+.2f}  RR {RR:.2f}  OR {OR:.2f}".format(**m_assoc10))

# Нулевой средний эффект не значит «нет эффекта ни у кого»
alt = ten.copy()
alt.loc[alt["имя"] == "Жанна", ["Y0", "Y1"]] = (0, 0)
print(f"\nЕсли Жанна — «никогда»: средний эффект {alt.Y1.mean() - alt.Y0.mean():+.1f},"
      f" но у Веры {int(alt.Y1[2] - alt.Y0[2]):+d}, у Ильи {int(alt.Y1[7] - alt.Y0[7]):+d}")

# %%
fig, axes = style.figure(1, 2, size=(10, 4.6))
cols = ["пуш", "Y(0)", "Y(1)", "эффект"]
for ax, hidden in zip(axes, [False, True]):
    for i, row in ten.iterrows():
        y = 9 - i
        cells = [row.A, row.Y0, row.Y1, row["эффект"]]
        for j, v in enumerate(cells):
            unseen = hidden and ((j == 1 and row.A == 1) or (j == 2 and row.A == 0) or j == 3)
            if unseen:
                face, txt, tcol = style.GREY_LIGHT, "?", style.INK2
            elif j in (1, 2):
                face, txt, tcol = ("#cce3fd" if v == 1 else "white"), str(int(v)), style.INK
            elif j == 3:
                face = "#cce3fd" if v > 0 else ("#fde0cf" if v < 0 else "white")
                txt, tcol = (f"{int(v):+d}".replace("-", "−") if v else "0"), style.INK
            else:
                face, txt, tcol = "white", "да" if v else "нет", style.INK
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=face, edgecolor=style.GREY, lw=0.8))
            ax.text(j + 0.5, y + 0.5, txt, ha="center", va="center", color=tcol, fontsize=10)
        ax.text(-0.15, y + 0.5, row["имя"], ha="right", va="center", fontsize=10, color=style.INK)
    for j, c in enumerate(cols):
        ax.text(j + 0.5, 10.25, c, ha="center", va="bottom", fontsize=10, color=style.INK2, weight="bold")
    ax.set_xlim(-1.6, 4.05)
    ax.set_ylim(-0.1, 11.0)
    ax.axis("off")
    ax.set_title("что видно в логах" if hidden else "что знает только симуляция", fontsize=11, loc="left")
fig.suptitle("Потенциальные исходы десяти пользователей: видимая и невидимая половины",
             x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Пуш получили пятеро активных. Y(1) — покупка с пушем, Y(0) — без. Справа «?» — исходы, которых нет ни в каких логах.")
style.save(fig, IMG / "c1_table.png")

# %% [markdown]
# На десятерых: если бы пуш получили все, купили бы 5 из 10; если бы никто — 4 из 10.
# Пуш добавляет одну покупку на десять пользователей. А в логах разница огромная: 4 из 5 против 1 из 5.
# Получившие пуш — другие люди: они активнее и купили бы и без него.
#
# ## 2. Большая аудитория: ассоциация против эффекта
#
# Теперь та же логика на 200 тысячах пользователей «Чемодана». Механизм порождения данных:
#
# - вовлечённость `activity` из `make_users` повышает шанс покупки без пуша;
# - из тех, кто без пуша не купил бы, 3% «убеждаемые»; из тех, кто купил бы, 5% «отпугнутые»;
# - CRM отправляет пуш тем чаще, чем выше вовлечённость.

# %%
N = 200_000
users = make_users(N, seed=11)
r = np.random.default_rng(11)
act = users["activity"].to_numpy()

p0 = logistic(-3.2 + 1.0 * act)                    # вероятность покупки без пуша
Y0 = (r.random(N) < p0).astype(int)
persuadable = (Y0 == 0) & (r.random(N) < 0.03)     # купит только с пушем
deterred = (Y0 == 1) & (r.random(N) < 0.05)        # пуш раздражает: не купит
Y1 = np.where(persuadable, 1, np.where(deterred, 0, Y0))

pA = logistic(-1.0 + 1.5 * act)                    # CRM шлёт пуш вовлечённым
A = (r.random(N) < pA).astype(int)
Y = np.where(A == 1, Y1, Y0)                       # в логах — только один исход

share_types = {
    "всегда": np.mean((Y0 == 1) & (Y1 == 1)), "никогда": np.mean((Y0 == 0) & (Y1 == 0)),
    "убеждаемый": np.mean((Y0 == 0) & (Y1 == 1)), "отпугнутый": np.mean((Y0 == 1) & (Y1 == 0)),
}
print("Доли типов:", {k: f"{v:.2%}" for k, v in share_types.items()})
print(f"Получили пуш: {A.mean():.1%}")

risk1, risk0 = Y1.mean(), Y0.mean()
obs1, obs0 = Y[A == 1].mean(), Y[A == 0].mean()
m_causal = measures(risk1, risk0)
m_assoc = measures(obs1, obs0)
print(f"\nЭффект:     P(Y(1)=1) = {risk1:.2%}, P(Y(0)=1) = {risk0:.2%}")
print(f"Ассоциация: P(Y=1 | пуш) = {obs1:.2%}, P(Y=1 | без пуша) = {obs0:.2%}")
print("Эффект:     RD {:+.2%}  RR {:.2f}  OR {:.2f}".format(m_causal["RD"], m_causal["RR"], m_causal["OR"]))
print("Ассоциация: RD {:+.2%}  RR {:.2f}  OR {:.2f}".format(m_assoc["RD"], m_assoc["RR"], m_assoc["OR"]))
print(f"Пушей на одну дополнительную покупку (1 / RD): {1 / m_causal['RD']:.0f}")
print(f"Наивная разность больше эффекта в {m_assoc['RD'] / m_causal['RD']:.1f} раза")
# Что можно сказать о доле убеждаемых, зная только две доли (как в идеальном A/B)
lo_b, hi_b = max(0.0, risk1 - risk0), min(risk1, 1 - risk0)
print(f"Доля убеждаемых по двум долям: от {lo_b:.2%} до {hi_b:.2%}; на самом деле {share_types['убеждаемый']:.2%}")

att = (Y1[A == 1] - Y0[A == 1]).mean()
sel = Y0[A == 1].mean() - Y0[A == 0].mean()
print(f"\nРазложение из САБ 6.2: наивная разность {m_assoc['RD']:+.2%} = эффект у получивших {att:+.2%}"
      f" + различие в Y(0) {sel:+.2%}")

# Тот же мир, но пуш по монетке: ассоциация совпадает с эффектом
A_coin = (r.random(N) < 0.5).astype(int)
Y_coin = np.where(A_coin == 1, Y1, Y0)
rd_coin = Y_coin[A_coin == 1].mean() - Y_coin[A_coin == 0].mean()
print(f"Пуш по монетке: разность в логах {rd_coin:+.2%} при истинном эффекте {m_causal['RD']:+.2%}")

# %%
fig, ax = style.figure(size=(8, 4.4))
groups = [("ассоциация в логах:\nразные люди", obs1, obs0), ("эффект:\nодни и те же люди в двух мирах", risk1, risk0)]
top = max(obs1, risk1)
for gi, (name, a1, a0) in enumerate(groups):
    x0 = gi * 1.0
    ax.bar(x0 - 0.17, a0, width=0.32, color=style.GREY)
    ax.bar(x0 + 0.17, a1, width=0.32, color=style.C1)
    style.label(ax, x0 - 0.17, a0 + 0.003, style.pct(a0, 1), ha="center", va="bottom", color=style.INK2)
    style.label(ax, x0 + 0.17, a1 + 0.003, style.pct(a1, 1), ha="center", va="bottom")
    style.label(ax, x0, top * 1.22, name, ha="center", va="center", weight="bold")
ax.set_xticks([-0.17, 0.17, 0.83, 1.17], ["без пуша", "с пушем", "без пуша", "с пушем"])
ax.grid(axis="x", visible=False)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, top * 1.38)
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("доля купивших за неделю")
style.title(ax, "Доля купивших: сравнение групп в логах и сравнение двух миров",
            f"n = {N:,}".replace(",", " ") + "; пуш получили вовлечённые; seed 11")
style.note(fig, "Справа — величины, известные только в симуляции: доля купивших, если бы пуш получили все, и если бы не получил никто.")
style.save(fig, IMG / "c1_assoc.png")

# %%
dec = pd.qcut(act, 10, labels=False)
tab = pd.DataFrame({"dec": dec, "A": A, "Y0": Y0}).groupby("dec").mean()
fig, ax = style.figure(size=(8, 4.0))
xs = tab.index + 1
ax.plot(xs, tab["A"], color=style.C2, marker="o")
ax.plot(xs, tab["Y0"], color=style.C1, marker="o")
style.label(ax, 10.2, tab["A"].iloc[-1], "получили пуш", ha="left")
style.label(ax, 10.2, tab["Y0"].iloc[-1], "купили бы\nи без пуша", ha="left")
ax.set_xlim(0.5, 11.8)
ax.set_xticks(range(1, 11))
ax.set_xlabel("дециль вовлечённости (1 — самые пассивные)")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylabel("доля пользователей")
style.title(ax, "Кому CRM отправила пуш и кто купил бы без него",
            "по децилям вовлечённости; Y(0) известен только в симуляции")
style.save(fig, IMG / "c1_why.png")
print("По децилям:\n", tab.round(3).to_string())

# %% [markdown]
# Пуш получали в основном те, кто и так покупает: в верхнем дециле вовлечённости пуш
# получили почти все, и без пуша там покупает в разы больше людей, чем внизу.
# Поэтому сравнение «получили / не получили» в логах сравнивает разных людей.
#
# ## 3. Отношение шансов не схлопывается
#
# Возьмём идеальный A/B-тест: пуш по монетке, конфаундинга нет. Пусть в обоих сегментах
# пуш **утраивает шансы** покупки: ОШ = 3 и у новичков, и у постоянных. Чему равно ОШ
# для всей аудитории? Не трём.

# %%
seg_share = {"новичок": 0.6, "постоянный": 0.4}
seg_p0 = {"новичок": 0.04, "постоянный": 0.30}
OR_TRUE = 3.0


def p_from_odds(o):
    return o / (1 + o)


seg_p1 = {s: p_from_odds(OR_TRUE * odds(p)) for s, p in seg_p0.items()}
rows = []
for s in seg_share:
    rows.append((s, seg_p0[s], seg_p1[s], *measures(seg_p1[s], seg_p0[s]).values()))
P1 = sum(seg_share[s] * seg_p1[s] for s in seg_share)
P0 = sum(seg_share[s] * seg_p0[s] for s in seg_share)
rows.append(("все", P0, P1, *measures(P1, P0).values()))
coll = pd.DataFrame(rows, columns=["сегмент", "P(Y(0)=1)", "P(Y(1)=1)", "RD", "RR", "OR"]).set_index("сегмент")
print(coll.round(4).to_string())
rd_w = sum(seg_share[s] * coll.loc[s, "RD"] for s in seg_share)
print(f"Средневзвешенная RD по сегментам: {rd_w:.4f} — совпадает с общей RD {coll.loc['все', 'RD']:.4f}")

# Тот же эффект в «логах» A/B-теста: логистическая регрессия с сегментом и без
n_ab = 100_000
r2 = np.random.default_rng(12)
seg = np.where(r2.random(n_ab) < 0.6, "новичок", "постоянный")
a_ab = (r2.random(n_ab) < 0.5).astype(int)
p_ab = np.where(a_ab == 1, pd.Series(seg).map(seg_p1).to_numpy(), pd.Series(seg).map(seg_p0).to_numpy())
y_ab = (r2.random(n_ab) < p_ab).astype(int)
X_seg = sm.add_constant(np.column_stack([a_ab, (seg == "постоянный").astype(int)]))
X_raw = sm.add_constant(a_ab.astype(float))
or_cond = np.exp(sm.Logit(y_ab, X_seg).fit(disp=0).params[1])
or_marg = np.exp(sm.Logit(y_ab, X_raw).fit(disp=0).params[1])
print(f"\nA/B, n = {n_ab}: логистическая регрессия с сегментом exp(β) = {or_cond:.2f}, без сегмента {or_marg:.2f}")

# %%
fig, axes = style.figure(1, 3, size=(10, 3.8))
names = ["новичок", "постоянный", "все"]
spec = [("RD", "разность рисков", lambda v: style.fmt(100 * v, 1) + " п.п."),
        ("RR", "отношение рисков", lambda v: style.fmt(v, 2)),
        ("OR", "отношение шансов", lambda v: style.fmt(v, 2))]
for ax, (key, title, f) in zip(axes, spec):
    vals = coll.loc[names, key].to_numpy()
    colors = [style.GREY, style.GREY, style.C1]
    ax.bar(range(3), vals, color=colors, width=0.62)
    for i, v in enumerate(vals):
        style.label(ax, i, v * 1.02, f(v), ha="center", va="bottom", color=style.INK if i == 2 else style.INK2)
    ax.set_xticks(range(3), ["новички", "постоянные", "все"])
    ax.set_ylim(0, vals.max() * 1.22)
    ax.set_title(title, fontsize=11)
    if key == "RD":
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
        ax.set_ylabel("п.п.")
fig.suptitle("Меры эффекта пуша в сегментах и во всей аудитории", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
style.note(fig, "Рандомизированный пуш, новичков 60%, постоянных 40%; в обоих сегментах пуш утраивает шансы покупки. Расчёт точный, без выборки.")
style.save(fig, IMG / "c1_collapse.png")

# %% [markdown]
# Разность рисков для всех — средневзвешенная разностей в сегментах, отношение рисков —
# между отношениями в сегментах. А отношение шансов для всех (около 2,45) **меньше**, чем в
# каждом из сегментов (3). Это не конфаундинг и не ошибка: просто ОШ «в среднем по людям»
# и ОШ «для всей аудитории» — разные величины. Логистическая регрессия с контролем на
# сегмент и без него честно оценивает две разные вещи.
#
# ## Задания
#
# 1. В таблице десяти пользователей сделайте Глеба «убеждаемым», а Аню «отпугнутой».
#    Изменились ли средний эффект и то, что видно в логах? А индивидуальные эффекты?
# 2. Во втором разделе замените правило рассылки на `pA = logistic(-1.0 - 1.5 * act)` —
#    пуш получают пассивные. Какой знак у ассоциации? Может ли пуш с положительным
#    эффектом «выглядеть вредным»?
# 3. Найдите долю «отпугнутых», при которой средний эффект пуша равен нулю. Можно ли
#    тогда сказать, что пуш ни на кого не влияет?
# 4. В третьем разделе сделайте базовые конверсии сегментов одинаковыми (например, 10%
#    и 10%). Что станет с разрывом между общим ОШ и ОШ в сегментах? Почему?
