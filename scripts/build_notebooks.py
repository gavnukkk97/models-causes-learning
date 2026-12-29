"""Собирает ноутбуки notebooks/<код>.ipynb из практик course/tracks/*/practice/practice_<код>.py.

Практики пишутся в percent-формате: ячейки разделяются строками `# %%`,
текстовые ячейки — `# %% [markdown]` с текстом в комментариях. Скрипт добавляет
шапку с кнопкой Open in Colab и ячейку, которая в Colab скачивает репозиторий.

Запуск из корня репозитория: python scripts/build_notebooks.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "gavnukkk97/models-causes-learning"
REPO_DIR = REPO.split("/")[1]

SETUP = f'''# Подготовка окружения. В Colab скачиваем репозиторий курса; локально ячейка ничего не делает.
import os, sys
if "google.colab" in sys.modules:
    if not os.path.exists("{REPO_DIR}"):
        os.system("git clone -q https://github.com/{REPO}.git")
    os.chdir("{REPO_DIR}")'''


def cells_from_percent(text: str):
    cells = []
    cur_type, cur = "code", []

    def flush():
        src = "\n".join(cur).strip("\n")
        if src.strip():
            if cur_type == "markdown":
                src = "\n".join(re.sub(r"^# ?", "", line) for line in src.splitlines())
            cells.append((cur_type, src))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            cur_type = "markdown" if "[markdown]" in line else "code"
            cur = []
        else:
            cur.append(line)
    flush()
    return cells


def to_cell(kind: str, src: str):
    lines = src.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def build(practice: Path) -> Path:
    code = practice.stem.replace("practice_", "")
    text = practice.read_text(encoding="utf-8")
    # Модульная строка документации в начале файла — не ячейка
    text = re.sub(r'^"""(.*?)"""\s*', "", text, count=1, flags=re.S)
    cells = cells_from_percent(text)
    badge = (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
             f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{code}.ipynb)")
    lesson = next(practice.parent.parent.glob(f"lesson-{code}.md"), None)
    head = f"{badge}\n\nПрактика к уроку **{code.upper()}**"
    if lesson:
        first = lesson.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        rel = lesson.relative_to(ROOT).as_posix()
        head = f"{badge}\n\n# Практика: {first}\n\n[Текст урока](https://github.com/{REPO}/blob/main/{rel})"
    nb_cells = [to_cell("markdown", head), to_cell("code", SETUP)] + [to_cell(k, s) for k, s in cells]
    for i, c in enumerate(nb_cells):          # nbformat 4.5 требует id; детерминированные — чтобы пересборка не меняла файл
        c["id"] = f"{code}-{i:02d}"
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "notebooks" / f"{code}.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main(argv):
    practices = sorted(ROOT.glob("course/tracks/*/practice/practice_*.py"))
    if len(argv) > 1:
        practices = [p for p in practices if any(p.stem.endswith(a) for a in argv[1:])]
    for p in practices:
        print("ноутбук:", build(p).relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv)
