"""Проверка курса: ссылки, якоря, рисунки, обязательные разделы уроков, виджеты и практики.

python scripts/check_course.py           — весь курс
python scripts/check_course.py b1 b2     — только указанные уроки (плюс общие ссылки)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
REQUIRED = [
    "## Зачем это аналитику",
    "## Главная идея",
    "## Теория",
    "## Разбор на данных",
    "## Живой виджет",
    "## Подводные камни",
    "## В работе",
    "## Практика",
    "## Шпаргалка",
    "## Источники",
]
# Итоговый проект (Х4) устроен иначе: не урок, а задание с данными в course/capstone.
PROJECTS = {"x4"}
PROJECT_REQUIRED = [
    "## Зачем этот проект",
    "## Как устроен проект",
    "## Варианты",
    "## Данные",
    "## Что сдать",
    "## Критерии оценки",
    "## Шаблон отчёта",
    "## Источники",
]
PAGES = "https://gavnukkk97.github.io/models-causes-learning/"
FORBIDDEN = ["TODO", "TBD", "Lorem", "XXX"]


def slug(h: str) -> str:
    h = h.strip().lower()
    h = re.sub(r"[^\w\- ]", "", h)
    return h.replace(" ", "-")


def anchors(p: Path) -> set[str]:
    res, in_code = set(), False
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not in_code and line.startswith("#"):
            res.add(slug(line.lstrip("#")))
    return res


def strip_code(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return re.sub(r"`[^`\n]*`", "", text)


def main(argv):
    only = set(argv[1:])
    problems: list[str] = []
    for md in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") for part in md.relative_to(ROOT).parts):
            continue
        rel = md.relative_to(ROOT).as_posix()
        text = md.read_text(encoding="utf-8")
        body = strip_code(text)
        is_lesson = md.name.startswith("lesson-")
        code = md.stem.replace("lesson-", "") if is_lesson else None
        if only and is_lesson and code not in only:
            continue
        for url in LINK.findall(body):
            if url.startswith(PAGES):
                w = ROOT / "docs" / url[len(PAGES):].split("#")[0]
                if not w.exists():
                    problems.append(f"{rel}: нет виджета {url}")
                continue
            if url.startswith(("http://", "https://", "mailto:")):
                continue
            path, _, frag = url.partition("#")
            target = (md.parent / path).resolve() if path else md
            if not target.exists():
                problems.append(f"{rel}: битая ссылка {url}")
            elif frag and target.suffix == ".md" and frag not in anchors(target):
                problems.append(f"{rel}: нет якоря {url}")
        for bad in FORBIDDEN:
            if bad in body:
                problems.append(f"{rel}: заглушка «{bad}»")
        # GitHub снимает «\» перед знаками препинания: «\,» превращается в запятую, «\%» обрывает формулу
        for formula in re.findall(r"\$\$.+?\$\$|(?<![\$\\])\$[^$\n]+\$(?!\$)", strip_code(text), flags=re.S):
            if re.search(r"\\[!-/:-@\[-`{-~]", formula):
                problems.append(f"{rel}: формулу испортит GitHub: {formula[:60]}")
        if not is_lesson:
            continue
        if code in PROJECTS:
            for sec in PROJECT_REQUIRED:
                if not any(line.startswith(sec) for line in text.splitlines()):
                    problems.append(f"{rel}: нет раздела «{sec}»")
            if "```mermaid" not in text:
                problems.append(f"{rel}: нет схемы Mermaid")
            gens = list((ROOT / "course" / "capstone").glob("make_*.py"))
            if len(gens) < 4:
                problems.append(f"{rel}: генераторов данных course/capstone/make_*.py меньше четырёх ({len(gens)})")
            continue
        for sec in REQUIRED:
            if not any(line.startswith(sec) for line in text.splitlines()):
                problems.append(f"{rel}: нет раздела «{sec}»")
        if "```mermaid" not in text:
            problems.append(f"{rel}: нет схемы Mermaid")
        if not (md.parent / "practice" / f"practice_{code}.py").exists():
            problems.append(f"{rel}: нет практики practice_{code}.py")
        if not (ROOT / "docs" / "widgets" / f"{code}.html").exists():
            problems.append(f"{rel}: нет виджета docs/widgets/{code}.html")
        imgs = re.findall(r"!\[[^\]]*\]\((images/[^)]+)\)", text)
        if len(imgs) < 2:
            problems.append(f"{rel}: рисунков меньше двух ({len(imgs)})")
    print("проблем:", len(problems))
    for p in problems:
        print(" ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
