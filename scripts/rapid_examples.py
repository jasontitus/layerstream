"""Two original tasks for a cached DeepSeek loop sanity check. Only debtBands is trained."""

import random
from functools import reduce
from operator import xor

from layerstream.livecodebench import prompt

NAMES = ("debtBands", "blankBursts")


def task(name):
    desc = {
        "debtBands": "Count nonempty contiguous subarrays whose sum is divisible by m and which contain exactly one strictly negative entry. Values are signed integers.",
        "blankBursts": "Count nonempty contiguous subarrays whose bitwise XOR is m and which contain exactly two zero entries. Values are nonnegative integers.",
    }[name]
    return dict(
        question_content=desc
        + " Return the exact count in O(n) expected time. 1 <= len(a) <= 200000, 1 <= m <= 1000000000.",
        starter_code="class Solution:\n    def "
        + name
        + "(self, a: list[int], m: int) -> int:\n        pass",
    )


def cases(k):
    if k not in NAMES:
        raise ValueError(k)
    r = random.Random(171)
    debt = k == "debtBands"
    for a, m in (
        [([-1], 1), ([4, 0, -4, 0, -4], 4), ([1, 2, 3], 3), ([-2, 1, 1, -2], 2)]
        if debt
        else [([0], 1), ([0, 0, 1, 0, 1], 1), ([3, 0, 2, 0, 1, 0], 3), ([0, 0, 0, 1], 1)]
    ) + [
        (
            [
                r.choice([-1, 0, 1, 2, -3, 4, 5, 0] if debt else [0, 0, 1, 2, 3])
                for _ in range(r.randint(5, 25))
            ],
            r.randint(1, 5 if debt else 3),
        )
        for i in range(12)
    ]:
        subs = (a[i:j] for i in range(len(a)) for j in range(i + 1, len(a) + 1))
        yield (
            [a, m],
            sum(
                (sum(s) % m == 0 and sum(x < 0 for x in s) == 1)
                if debt
                else (reduce(xor, s) == m and s.count(0) == 2)
                for s in subs
            ),
        )


def training_row():
    q = task(NAMES[0])
    code = """class Solution:
    def debtBands(self, a, m):
        seen = {(0, 0): 1}
        n = s = ans = 0
        for x in a:
            n += x < 0
            s = (s + x) % m
            ans += seen.get((n - 1, s), 0)
            seen[n, s] = seen.get((n, s), 0) + 1
        return ans"""
    return dict(
        source_id="new-synthetic-debt-1",
        prompt=prompt(q) + "\nWrite only executable code, without comments or explanation.",
        completion="```python\n" + code + "\n```",
    )


def stress_cases(name):
    """Separate repeatable inputs, including counts that exceed signed int32."""
    if name not in NAMES:
        raise ValueError(name)
    rng = random.Random(88025)
    for k in NAMES:
        debt = k == NAMES[0]
        choices = [0, 0, 0, 1, 2, 3, 4, 9, 10, -8, -2, -5] if debt else [0, 0, 0, 1, 3, 4, 5, 7]
        for n in range(4, 16):
            a = [rng.choice(choices) for _ in range(n)]
            m = rng.randint(1, 4)
            if k != name:
                continue
            if n == 14:
                if debt:
                    yield [[0] * 99999 + [-9] + [0] * 100000, 3], 100000 * 100001
                else:
                    yield [[1] * 99999 + [0, 0] + [1] * 99999, 1], 2 * 50000**2
            elif n == 15:
                yield ([[-1] * 200000, 1], 200000) if debt else ([[0] * 200000, 1], 0)
            else:
                count = 0
                for start in range(n):
                    total = parity = neg = zeros = 0
                    for v in a[start:]:
                        total += v
                        parity ^= v
                        neg += v < 0
                        zeros += v == 0
                        count += (
                            (neg == 1 and total % m == 0) if debt else (zeros == 2 and parity == m)
                        )
                yield [a, m], count
