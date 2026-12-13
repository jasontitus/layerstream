"""Fixed hard development subset. No final or private grading here."""

from .data import _qwen4_pair
from .livecodebench import prompt

HARD = ("3696", "abc397_d", "abc389_e")


def render(family, question):
    task = prompt(question) + "\nWrite only executable code, without comments or explanation."
    if family == "qwen":
        text, _ = _qwen4_pair([dict(role="user", content=task), dict(role="assistant", content="")])
        text += "</think>"
    else:
        from exl3_mlx.dsv41_chat import prompt_text

        text = prompt_text(task, thinking=False)
    return text + "```python\n"


def public_match(qid, raw, output, expected, method):
    """One of the three problems accepts multiple witnesses."""
    from .livecodebench import matches

    if qid != "abc397_d" or expected.strip() == "-1":
        return matches(output, expected, method)
    if not output:
        return False
    import re

    tokens = output.split()
    if len(tokens) != 2 or any(not re.fullmatch(r"[+]?[0-9]{1,32}", s) for s in tokens):
        return False
    x, y = map(int, tokens)
    return x > y > 0 and x**3 - y**3 == int(raw)


def grade_public(question, response):
    import json

    from .livecodebench import extract, run_case

    code = extract(response)
    if not code:
        return "unfinished" if response["finish_reason"] != "stop" else "empty"
    method = json.loads(question["metadata"]).get("func_name")
    tests = json.loads(question["public_test_cases"])
    if not tests:
        raise ValueError("Missing public cases")
    for test in tests:
        raw = test["input"]
        output = run_case(code, method, raw)
        if not public_match(question["question_id"], raw, output, test["output"], method):
            return "failed_public"
    return "passed_public"
