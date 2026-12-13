"""Prompting strategies. Each builder returns a chat (list of {role, content}).

Gemma's chat template has no real system role, so all instructions go into the user turn.
"""
from __future__ import annotations

import json
import random

import pandas as pd

FORMAT_RULES = (
    "Вимоги до відповіді: лише число, без одиниць виміру і без слів. "
    "Десятковий дріб пиши з крапкою (17.7). "
    "Якщо в умові всі числа цілі, а результат не цілий, запиши його звичайним нескоротним дробом a/b (наприклад, 9/10)."
)


def _task(row, use_skill: bool) -> str:
    head = f"Тема: {row['skill_title']}\n" if use_skill and row.get("skill_title") else ""
    return f"{head}Задача: {row['statement']}"


def zero_shot(row, use_skill=True, **_):
    msg = (
        "Розв'яжи задачу з математики для 5 класу. Не пояснюй розв'язання, "
        "напиши тільки один рядок у форматі «Відповідь: <число>».\n"
        f"{FORMAT_RULES}\n\n{_task(row, use_skill)}"
    )
    return [{"role": "user", "content": msg}]


COT_INSTR = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком: запиши кожну дію окремо, "
    "багатоцифрові обчислення виконуй у стовпчик по розрядах і перевіряй. "
    "Останній рядок: «Відповідь: <число>».\n" + FORMAT_RULES
)


def cot(row, use_skill=True, **_):
    return [{"role": "user", "content": f"{COT_INSTR}\n\n{_task(row, use_skill)}"}]


def plan_solve(row, use_skill=True, **_):
    msg = (
        "Розв'яжи задачу з математики для 5 класу.\n"
        "1) Спершу коротко склади план: що відомо, що треба знайти, які дії виконати.\n"
        "2) Потім виконай план крок за кроком, ретельно обчислюючи.\n"
        "3) Перевір результат (наприклад, оберненою дією).\n"
        "Останній рядок: «Відповідь: <число>».\n"
        f"{FORMAT_RULES}\n\n{_task(row, use_skill)}"
    )
    return [{"role": "user", "content": msg}]


def _demo_solution(ex) -> str:
    steps = json.loads(ex["steps"]) if ex.get("steps") else []
    body = f"Проміжні результати: {', '.join(steps)}.\n" if steps else ""
    return f"{body}Відповідь: {ex['answer']}"


def few_shot_cot(row, pool: pd.DataFrame, k: int = 3, use_skill=True, **_):
    """k demos of the same skill from the TRAIN part (never from validation/test)."""
    same = pool[(pool["skill"] == row["skill"]) & (pool["id"] != row["id"])]
    rng = random.Random(row["id"])
    demos = same.iloc[rng.sample(range(len(same)), min(k, len(same)))] if len(same) else same
    chat = []
    first = True
    for _, ex in demos.iterrows():
        prefix = f"{COT_INSTR}\n\n" if first else ""
        chat.append({"role": "user", "content": prefix + _task(ex, use_skill)})
        chat.append({"role": "assistant", "content": _demo_solution(ex)})
        first = False
    prefix = f"{COT_INSTR}\n\n" if first else ""
    chat.append({"role": "user", "content": prefix + _task(row, use_skill)})
    return chat


POT_INSTR = (
    "Розв'яжи задачу з математики для 5 класу, написавши програму на Python.\n"
    "- Спершу коротко (1–2 речення) поясни, які дії потрібні.\n"
    "- Потім дай один блок ```python ... ```, у якому обчислення виконуються кодом, "
    "а результат записується у змінну answer.\n"
    "- Для дробів використовуй fractions.Fraction, для десяткових чисел — decimal.Decimal або round, "
    "для НСД/НСК — math.gcd і math.lcm.\n"
    "- Не використовуй input() і зовнішні бібліотеки. Нічого не виводь, лише присвой answer."
)


def pot(row, use_skill=True, **_):
    return [{"role": "user", "content": f"{POT_INSTR}\n\n{_task(row, use_skill)}"}]


STRATEGIES = {
    "zero_shot": zero_shot,
    "cot": cot,
    "plan_solve": plan_solve,
    "few_shot_cot": few_shot_cot,
    "pot": pot,  # tool use: model writes code, we execute it
}

MAX_TOKENS = {"zero_shot": 32, "cot": 768, "plan_solve": 1024, "few_shot_cot": 768, "pot": 768}
