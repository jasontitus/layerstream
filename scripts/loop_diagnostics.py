"""Original coding diagnostics. Send only question(name) to the model."""

from itertools import islice, permutations
from random import Random

_TASKS = {
    "quietWindows": (
        "tags: list[int], deltas: list[int], k: int, m: int",
        """A circular log has n entries, numbered 0 through n-1. Entry i has integer tag tags[i]
and signed change deltas[i]. Count pairs (start, length) for which the length consecutive
entries clockwise from start contain exactly k distinct tags and their changes sum to a
multiple of m. All n starts are distinct even for length n. Length ranges from 1 to n.
Both arrays have length n. 1 <= k <= n <= 200000, 1 <= m <= 10**9. Return the exact count.""",
    ),
    "phaseToll": (
        "n: int, arcs: list[list[int]]",
        """Each arc [u, v, color, fee] goes from u to v. Find the minimum total fee of a walk
from vertex 0 to vertex n-1. Consecutive traversals must have different colors. Exactly
one traversal must use an arc backwards, paying its normal fee. Exactly one other traversal
must use a forward arc for free, before or after the backward traversal. All remaining
traversals go forward at normal cost. Reusing vertices and arcs is allowed, including
visiting the destination before the end. Parallel arcs are allowed. Return -1 if impossible.
2 <= n <= 30000, up to 100000 arcs, 0 <= u,v < n, u != v, colors 0..2, fees 1..10**9.""",
    ),
    "sealCost": (
        "seals: list[int]",
        """Remove every seal from a line in any order. Removing a seal with value x costs
x + L*R, where L and R are its nearest remaining neighbors' values immediately before
removal. A missing neighbor has value 1. Exactly once you must make a removal free.
This is allowed only when both neighbors actually exist and their values have opposite
parity. Return the minimum total cost, or -1 if no legal order exists. There are 1 to
120 seals, each with integer value 1..10000.""",
    ),
    "glowPairs": (
        "glow: list[int], edges: list[list[int]], m: int",
        """An undirected tree has n vertices numbered 0 through n-1. Each edge [u, v, w] has
integer weight w. Count unordered pairs of distinct vertices whose unique path has an
odd number of edges AND whose path weight (sum of edge weights) is congruent to the
sum of the two endpoint glow values modulo m. Return the exact count. The array glow
has length n. 1 <= n <= 50000, 1 <= m <= 16, and all weights and glow values are
integers in 0..10**9. The tree may be a chain.""",
    ),
}
NAMES = tuple(_TASKS)


def question(name):
    signature, text = _TASKS[name]
    return f"{text}\n\nclass Solution:\n    def {name}(self, {signature}) -> int:\n        pass"


def _windows(tags, deltas, k, m):
    n = len(tags)
    return sum(
        len(set((tags * 2)[i:j])) == k and sum((deltas * 2)[i:j]) % m == 0
        for i in range(n)
        for j in range(i + 1, i + n + 1)
    )


def _toll(n, arcs):
    # Enumerate walk lengths, retaining the cheapest prefix for every equivalent state.
    costs = {(0, -1, False, False): 0}
    while True:
        nxt = costs.copy()
        for (at, prev, back, free), paid in costs.items():
            for u, v, c, fee in arcs:
                if c == prev:
                    continue
                if at == u:
                    key = (v, c, back, free)
                    nxt[key] = min(nxt.get(key, paid + fee), paid + fee)
                    if not free:
                        key = (v, c, back, True)
                        nxt[key] = min(nxt.get(key, paid), paid)
                if at == v and not back:
                    key = (u, c, True, free)
                    nxt[key] = min(nxt.get(key, paid + fee), paid + fee)
        if nxt == costs:
            return min(
                (x for (v, _, b, f), x in costs.items() if v == n - 1 and b and f), default=-1
            )
        costs = nxt


def _seals(seals):
    best = None
    for order in permutations(range(len(seals))):
        line = list(range(len(seals)))
        total = savings = 0
        for i in order:
            j = line.index(i)
            lval = seals[line[j - 1]] if j else 1
            rval = seals[line[j + 1]] if j + 1 < len(line) else 1
            fee = seals[i] + lval * rval
            if 0 < j < len(line) - 1 and (lval + rval) % 2:
                savings = max(savings, fee)
            total += fee
            line.pop(j)
        if savings and (best is None or total - savings < best):
            best = total - savings
    return -1 if best is None else best


def _pairs(glow, edges, m):
    count = 0
    for start in range(len(glow)):
        stack = [(start, -1, 0, 0)]
        while stack:
            at, prev, hops, dist = stack.pop()
            if at > start and hops % 2 and (dist - glow[start] - glow[at]) % m == 0:
                count += 1
            for u, v, w in edges:
                if at in (u, v) and prev not in (u, v):
                    stack.append((u + v - at, at, hops + 1, dist + w))
    return count


_ORACLES = dict(zip(NAMES, (_windows, _toll, _seals, _pairs), strict=True))


def _inputs(name, rng):
    if name == "quietWindows":
        yield from ([[5], [0], 1, 7], [[1, 2, 1], [2, -1, -1], 2, 3], [[4] * 6, [0] * 6, 1, 1])
        while True:
            n = rng.randint(5, 15)
            yield [
                [rng.randrange(4) for _ in range(n)],
                [rng.randint(-8, 8) for _ in range(n)],
                rng.randint(1, 4),
                rng.randint(1, 9),
            ]
    elif name == "phaseToll":
        yield [2, [[0, 1, 1, 9]]]
        yield [3, [[1, 0, 2, 7], [1, 2, 1, 9]]]
        yield [3, [[0, 1, 0, 9], [2, 1, 0, 3], [2, 1, 1, 8]]]
        yield [2, [[0, 1, 0, 10], [0, 1, 1, 7]]]
        while True:
            n = rng.randint(3, 7)
            yield [
                n,
                [
                    [*rng.sample(range(n), 2), rng.randrange(3), rng.randint(1, 50)]
                    for _ in range(3 * n)
                ],
            ]
    elif name == "sealCost":
        yield from ([[2]], [[3, 2, 3]], [[1, 8, 2]], [[2, 3, 2, 3]])
        while True:
            yield [[rng.randint(1, 12) for _ in range(rng.randint(4, 7))]]
    elif name == "glowPairs":
        yield [[1], [], 1]
        yield [[0] * 7, [[i, i + 1, 0] for i in range(6)], 1]
        yield [[5] * 7, [[6, i, 10**9] for i in range(6)], 3]
        while True:
            n = rng.randint(8, 22)
            edges = [[v, rng.randrange(v), rng.randrange(30)] for v in range(1, n)]
            rng.shuffle(edges)
            yield [[rng.randrange(30) for _ in range(n)], edges, rng.randint(2, 16)]


def cases(name):
    oracle = _ORACLES[name]
    return [(args, oracle(*args)) for args in islice(_inputs(name, Random(6739)), 12)]
