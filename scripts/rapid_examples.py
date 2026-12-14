"""Original paired diagnostics for DeepSeek loops. Only debtBands is trained."""

import random
from functools import reduce
from operator import xor

import skill_probes

from layerstream.livecodebench import prompt

NAMES = ("debtBands", "blankBursts")
TRANSFER = ("shortDebts", "balancedParity")
DEPENDENCIES = ("finishTime", "spacedWays")


def task(name):
    if name in skill_probes.PROBES:
        return skill_probes.task(name)
    if name == "finishTime":
        return dict(
            question_content="Job i takes a[i] time. For each pair [u,v] in m, job v may start only after job u finishes. Jobs are numbered from 0. Dependencies form an arbitrary DAG. Starting at time 0 with unlimited workers, return the earliest time all jobs can finish. Use linear time. 1 <= len(a) <= 200000. All times are positive integers.",
            starter_code="class Solution:\n    def finishTime(self, a: list[int], m: list[list[int]]) -> int:\n        pass",
        )
    if name == "spacedWays":
        return dict(
            question_content="Count nonempty subsets of indices in a with no two consecutive indices and selected values summing to exactly m. Count equal values at different indices separately. Return the count modulo 1000000007. Use O(len(a) * (m+1)) time. 1 <= len(a) <= 10000. All values and m are integers from 0 to 40 inclusive.",
            starter_code="class Solution:\n    def spacedWays(self, a: list[int], m: int) -> int:\n        pass",
        )
    desc = {
        "debtBands": "Count nonempty contiguous subarrays whose sum is divisible by m and which contain exactly one strictly negative entry. Values are signed integers.",
        "blankBursts": "Count nonempty contiguous subarrays whose bitwise XOR is m and which contain exactly two zero entries. Values are nonnegative integers.",
        "shortDebts": "Count nonempty contiguous subarrays of length at most m whose sum is divisible by 5 and which contain exactly two negative entries. Values are signed integers.",
        "balancedParity": "Count nonempty contiguous subarrays with equally many strictly positive and strictly negative entries, an odd number of zeros, and a sum divisible by m. Values are signed integers.",
    }[name]
    return dict(
        question_content=desc
        + " Return the exact count in O(n) expected time. 1 <= len(a) <= 200000, 1 <= m <= 1000000000.",
        starter_code="class Solution:\n    def "
        + name
        + "(self, a: list[int], m: int) -> int:\n        pass",
    )


def cases(k):
    if k in skill_probes.PROBES:
        yield from skill_probes.cases(k)
        return
    if k in DEPENDENCIES:
        yield from dependency_cases(k)
        return
    if k in TRANSFER:
        yield from transfer_cases(k)
        return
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


def dependency_cases(name, stress=False):
    """Exhaustive subsets or discrete event simulation, independent of training."""
    rng = random.Random(27183 if stress else 37183)
    if name == "finishTime":
        for n in range(1, 11 if stress else 17):
            a = [rng.randrange(1, 7) for _ in range(n)]
            order = rng.sample(range(n), n)
            edges = [
                [u, v] for i, u in enumerate(order) for v in order[i + 1 :] if rng.random() < 0.34
            ]
            rng.shuffle(edges)
            left = a.copy()
            time = 0
            while any(left):
                blocked = {v for u, v in edges if left[u]}
                for j in range(n):
                    if j not in blocked and left[j]:
                        left[j] -= 1
                time += 1
            yield [a, edges], time
        if stress:
            yield [[1] * 200000, [[i, i - 1] for i in range(1, 200000)]], 200000
            yield [[3] * 200000, []], 3
    elif name == "spacedWays":
        fixed = [] if stress else [([0], 0), ([0, 0, 0, 0], 0), ([2, 2], 4), ([2, 1, 2], 4)]
        for a, m in fixed + [
            ([rng.randrange(5) for _ in range(n)], rng.randrange(8))
            for n in range(4, 14 if stress else 16)
        ]:
            yield (
                [a, m],
                sum(
                    sum(x for i, x in enumerate(a) if mask & (1 << i)) == m
                    for mask in range(1, 1 << len(a))
                    if not mask & (mask >> 1)
                ),
            )
        if stress:
            from math import comb

            yield [[1] * 10000, 40], comb(9961, 40) % 1000000007
            yield [[0] * 10000, 0], _zero_selections(10000)
    else:
        raise ValueError(name)


def _zero_selections(n):
    # Include the empty set only while constructing shorter prefixes.
    prev, cur = 1, 2
    for _ in range(1, n):
        prev, cur = cur, (prev + cur) % 1000000007
    return (cur - 1) % 1000000007


def transfer_cases(name, stress=False):
    """Enumerate contiguous slices directly, independently of any generated solution."""
    if name not in TRANSFER:
        raise ValueError(name)
    rng = random.Random(71236 if stress else 88231)
    fixed = (
        []
        if stress
        else [
            ([0], 1),
            ([-1, -4], 2),
            ([-1, -4], 1),
            ([0, 0, 0, 0], 7),
            ([2, 0, -2, -3, 0, 3], 3),
            ([-5, 0, 5, -5, 5, 0, -5], 4),
            ([-5, -5, -5, -5, -5], 2),
            ([1, -1, 0, 0, -1, 0, 1], 20),
        ]
    )
    for a, m in fixed + [
        ([rng.choice([-5, -2, -1, 0, 0, 1, 2, 5]) for _ in range(13 + i)], 2 + i)
        for i in range(10 if stress else 8)
    ]:
        count = 0
        for start in range(len(a)):
            for end in range(start + 1, len(a) + 1):
                s = a[start:end]
                neg = sum(v < 0 for v in s)
                if name == "shortDebts":
                    count += len(s) <= m and neg == 2 and sum(s) % 5 == 0
                else:
                    count += (
                        neg == sum(v > 0 for v in s) and s.count(0) % 2 == 1 and sum(s) % m == 0
                    )
        yield [a, m], count
    if stress and name == "shortDebts":
        yield [[0] * 99999 + [-5, -5] + [0] * 99999, 200000], 100000**2
        yield [[-5] * 200000, 2], 199999
    elif stress:
        yield [[0] * 200000, 7], 100000 * 100001
        yield [[1, -1] * 100000, 1], 0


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
    if name in skill_probes.PROBES:
        yield from skill_probes.cases(name, stress=True)
        return
    if name in TRANSFER:
        yield from transfer_cases(name, stress=True)
        return
    if name in DEPENDENCIES:
        yield from dependency_cases(name, stress=True)
        return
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
