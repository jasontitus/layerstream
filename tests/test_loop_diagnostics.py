"""Cross-check the small-case oracles against scalable independent solutions."""

import heapq
import runpy
from collections import Counter
from functools import cache
from itertools import accumulate, islice
from math import inf
from pathlib import Path
from random import Random

import pytest

panel = runpy.run_path(str(Path(__file__).parents[1] / "scripts/loop_diagnostics.py"))


def quietWindows(tags, deltas, k, m):
    n = len(tags)
    prefix = [x % m for x in accumulate(deltas * 2, initial=0)]

    def at_most(limit):
        starts, counts = Counter(), Counter()
        left = total = 0
        for right, tag in enumerate(tags * 2):
            if right < n:
                starts[prefix[right]] += 1
            counts[tag] += 1
            while len(counts) > limit or right - left >= n:
                if left < n:
                    starts[prefix[left]] -= 1
                t = tags[left % n]
                counts[t] -= 1
                if not counts[t]:
                    del counts[t]
                left += 1
            total += starts[prefix[right + 1]]
        return total

    return at_most(k) - at_most(k - 1)


def phaseToll(n, arcs):
    graph = [[] for _ in range(n)]
    for u, v, c, fee in arcs:
        graph[u].extend([(v, c, fee, 0), (v, c, 0, 1)])
        graph[v].append((u, c, fee, 2))
    queue = [(0, 0, -1, 0)]
    done = set()
    while queue:
        paid, at, prev, mask = heapq.heappop(queue)
        if (at, prev, mask) in done:
            continue
        done.add((at, prev, mask))
        if at == n - 1 and mask == 3:
            return paid
        for v, c, fee, bit in graph[at]:
            if c != prev and not mask & bit:
                heapq.heappush(queue, (paid + fee, v, c, mask | bit))
    return -1


def sealCost(seals):
    a = [1, *seals, 1]

    @cache
    def solve(i, j):
        if j == i + 1:
            return 0, inf
        plain = free = inf
        for last in range(i + 1, j):
            x, xf = solve(i, last)
            y, yf = solve(last, j)
            fee = a[i] * a[j] + a[last]
            plain = min(plain, x + y + fee)
            free = min(free, xf + y + fee, x + yf + fee)
            if i and j < len(a) - 1 and a[i] % 2 != a[j] % 2:
                free = min(free, x + y)
        return plain, free

    answer = solve(0, len(a) - 1)[1]
    return -1 if answer == inf else answer


def glowPairs(glow, edges, m):
    graph = [[] for _ in glow]
    for u, v, w in edges:
        graph[u].append((v, w))
        graph[v].append((u, w))
    order = [(0, -1, 0)]
    for u, parent, _ in order:
        order.extend((v, u, w) for v, w in graph[u] if v != parent)
    hist = [Counter({(0, -x % m): 1}) for x in glow]
    total = 0
    for v, u, w in reversed(order[1:]):
        for (parity, r), count in hist[v].items():
            total += count * hist[u][parity, (-w - r) % m]
        for (parity, r), count in hist[v].items():
            hist[u][1 - parity, (r + w) % m] += count
    return total


@pytest.mark.parametrize("reference", [quietWindows, phaseToll, sealCost, glowPairs])
def test_diagnostic_oracles(reference):
    name = reference.__name__
    assert f"def {name}(self," in panel["question"](name)
    cases = panel["cases"](name)
    assert len(cases) == 12 and cases == panel["cases"](name)
    assert len({result for _, result in cases}) >= 3
    for args, expected in cases:
        assert type(expected) is int and reference(*args) == expected
    oracle = panel["_ORACLES"][name]
    for args in islice(panel["_inputs"](name, Random(1001)), 30):
        assert reference(*args) == oracle(*args)
