import runpy
from pathlib import Path

import pytest

check_pair = runpy.run_path(str(Path(__file__).parents[1] / "scripts/bench-sushi-replay.py"))[
    "check_pair"
]


def row(**kwargs):
    return (
        dict(
            ids=[3, 5, 1],
            stop=True,
            accepted=3,
            fallback=False,
            rebuilt=0,
            run="light",
            question="L",
            prompt="foo",
        )
        | kwargs
    )


def test_accepts_only_consecutive_matching_tokens():
    assert check_pair(row(), row(), row(run="base")) == 3
    assert check_pair(row(accepted=1, fallback=True, rebuilt=1), row(), row(ids=[3, 6, 1])) == 1
    with pytest.raises(ValueError, match="prefix"):
        check_pair(row(accepted=2), row(), row(ids=[3, 6, 1]))


@pytest.mark.parametrize(
    "change",
    [
        dict(stop=False),
        dict(ids=[3, 6, 1]),
        dict(run="other"),
        dict(question="different"),
        dict(prompt="other"),
        dict(rebuilt=32),
        dict(fallback=True),
    ],
)
def test_rejects_invalid_verification(change):
    with pytest.raises(ValueError):
        check_pair(row(**change), row(), row())


def test_capped_match_can_be_extended():
    assert (
        check_pair(row(accepted=2, fallback=True, rebuilt=1), row(), row(ids=[3, 5], stop=False))
        == 2
    )
