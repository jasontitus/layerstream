import ast
import json
import random
import runpy
from pathlib import Path

import pytest

source = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "concise_methods.py"))
rows = list(source["examples"]())


def test_examples_are_stable_and_keep_oracles_separate():
    assert len(rows) == len({r["source_id"] for r, _ in rows}) == 12
    assert list(source["examples"]()) == rows
    for row, cases in rows:
        assert set(row) == {"source_id", "prompt", "completion"}
        assert len(cases) == 12
        assert len({json.dumps(value) for _, value in cases}) > 1
        assert row["completion"].count("```") == 2
        assert row["completion"].startswith("```python\n")
        assert row["completion"].endswith("\n```")
        assert "#" not in row["completion"]


@pytest.mark.parametrize(("row", "tests"), rows, ids=[r["source_id"] for r, _ in rows])
def test_method_matches_oracle(row, tests):
    name = row["source_id"].removeprefix("concise-method-")
    code = row["completion"].removeprefix("```python\n").removesuffix("\n```")
    tree = ast.parse(code)
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.ClassDef)
    assert tree.body[0].name == "Solution"
    assert code.splitlines()[1] in row["prompt"]
    # Only run the static Python fixtures in this repository.
    namespace = {}
    exec(compile(tree, name, "exec"), namespace)
    method = getattr(namespace["Solution"](), name)
    rng = random.Random("extra-cases-" + name)
    extra = [source["_case"](name, rng, i) for i in range(48)]
    for args, expected in tests + extra:
        assert json.dumps(method(*args)) == json.dumps(expected), args
