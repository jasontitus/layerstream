"""Cross-check brute-force code repair tasks with other derivations."""

import math
import runpy

import pytest


@pytest.fixture
def probes(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    return runpy.run_path("scripts/constraint_probes.py")


def check(name, a):
    if name == "perimeterCells":
        w, h = a
        return w * h - max(0, w - 2) * max(0, h - 2)
    if name == "diagonalCells":
        w, h = a
        return w + h - math.gcd(w, h)
    if name == "taxicab":
        x, y, r = a
        return max(abs(x) - r, 0) + max(abs(y) - r, 0) + max(0, r - max(abs(x), abs(y)))
    if name == "parityBox":
        x, y, r = a
        return ((2 * r - 1) ** 2 + int((x + y) % 2 == 0)) // 2
    if name == "rightSteps":
        x, y, c, d = a
        return math.comb(x + y, x) - math.comb(c + d, c) * math.comb(x + y - c - d, x - c)
    if name == "transpose":
        i, w, h = a
        return (h - 1 - i % h) * w + i // h
    if name == "serpent":
        i, w, h = a
        return i if (i // w) % 2 == 0 else i + w - 1 - 2 * (i % w)
    if name == "cutPaste":
        i, x, y, n = a
        return i + y - x if i < x else i - x if i < y else i
    if name == "reflect":
        i, d, n = a
        return n - 1 - abs((i + d) % (2 * n - 2) - (n - 1))
    if name == "rotateSlice":
        i, x, y, d = a
        return x + (i - x - d) % (y - x) if x <= i < y else i
    if name == "oddPairs":
        n, k = a
        return sum(n - i for i in range(k + (k % 2 == 0), n, 2))
    if name == "triangleSum":
        n, m = a
        return max(0, min(n, (m - 1) // 2) - max(1, m - n) + 1)
    if name == "chooseBoth":
        r, b, k = a
        return math.comb(r + b, k) - math.comb(r, k) - math.comb(b, k) + (k == 0)
    if name == "dice":
        s, t = a
        return sum(
            (-1) ** i * math.comb(3, i) * math.comb(max(t - 1 - s * i, 0), 2) for i in range(4)
        )
    if name == "divisible":
        n, x, y, z = a
        return (
            n // x
            + n // y
            + n // z
            - 2 * (n // math.lcm(x, y) + n // math.lcm(x, z) + n // math.lcm(y, z))
            + 3 * (n // math.lcm(x, y, z))
        )
    if name == "setColumn":
        n, j = a
        q, r = divmod(n + 1, 2 ** (j + 1))
        return q * 2**j + max(0, r - 2**j)
    if name == "transitions":
        x, w = a
        return ((x ^ (x >> 1)) & ((1 << (w - 1)) - 1)).bit_count()
    if name == "exchange":
        x, p, q, w = a
        t = ((x >> p) ^ (x >> q)) & ((1 << w) - 1)
        return x ^ (t << p) ^ (t << q)
    if name == "trailing":
        x, w = a
        return (x ^ (x + 1)).bit_length() - 1
    if name == "rotateRight":
        x, w, k = a
        return ((x | (x << w)) >> (k % w)) % 2**w
    if name == "closest":
        x, b = a
        return (1 if x >= 0 else -1) * ((2 * abs(x) + b) // (2 * b))
    if name == "residue":
        x, b, m = a
        g = math.gcd(x, m)
        return -1 if b % g else ((b // g) * pow(x // g, -1, m // g)) % (m // g)
    if name == "strictSquare":
        return math.isqrt(max(0, a[0] - 1))
    if name == "workingDays":
        d, n = a
        return 5 * ((d + n) // 7) + min(5, (d + n) % 7) - min(5, d)
    if name == "roundTrip":
        x, y, m = a
        delta = (y - x) % m
        return delta - m if 2 * delta > m else delta
    if name == "duos":
        return min(sum(a) // 2, sum(a) - max(a))
    if name == "level":
        return max(*a[:2], (sum(a) + 1) // 2)
    if name == "minority":
        return min(*a, sum(a) // 3)
    if name == "minimumCost":
        n, k, p, b = a
        return min(n * p, n // k * b + n % k * p, ((n + k - 1) // k) * b)
    if name == "transfer":
        x, y, k = a
        diff = abs(x - y)
        return max(diff - 2 * k, abs((diff - 2 * k + 2) % 4 - 2))
    raise AssertionError(name)


def test_all_cases(probes):
    assert len(probes["TASKS"]) == 30
    for name in probes["TASKS"]:
        for args, value in probes["cases"](name, 1802, 400):
            assert value == check(name, args), (name, args, value)


def test_stock_first_gating(probes):
    eligible = runpy.run_path("scripts/depth-repairs.py")["eligible"]
    assert eligible({}, 0)
    win, loss = dict(status="pass"), dict(status="wrong")
    assert not eligible({"0": win}, 6)
    assert not eligible({"0": win}, 1)
    assert eligible({"0": loss}, 6)
    assert not eligible({"0": loss, "6": loss}, 1)
    assert eligible({"0": loss, "6": win}, 1)


def test_compositions(probes):
    import composition_probes as tasks

    formulas = {
        "undoAffine": lambda v, a, b, m: (v - b) * pow(a, -1, m) % m,
        "undoXor": lambda v, k, b, w: ((v ^ k) - b) % (1 << w),
        "zeroParent": lambda i: i | (i + 1),
        "prevBlock": lambda i: (i & (i + 1)) - 1,
        "pathTurn": lambda i: 3 * (1 << ((i + 1).bit_length() - 1)) - 3 - i,
        "treeDist": lambda i, j: 2 * ((i + 1) ^ (j + 1)).bit_length(),
        "reverseTags": lambda a, b, c, d, m: (a * d + b) % m,
        "clockSkew": lambda x, y, m: (y - x) % m or m,
        "mixedCarry": lambda a, b, u, v, k: (a + (b + k) // v) % u,
        "deleteRank": lambda i, k: i + i // (k - 1),
        "digitAbove": lambda x, p, b: x % b**p + x // b ** (p + 1) * b**p,
        "ringBuffer": lambda h, n, k, c: (h - n + k - 1) % c,
        "skipWeekend": lambda d, n: n + 2 * ((d + n) // 5),
        "reverseStride": lambda n, k, i: ((n - 1) // k - i) * k,
        "sliceLast": lambda a, b, s: a + ((a - b - 1) // (-s)) * s,
        "flipPrefix": lambda x, w, k: x ^ (((1 << k) - 1) << (w - k)),
    }
    assert tasks.TASKS.keys() == formulas.keys()
    for name, solve in formulas.items():
        for args, want in tasks.cases(name, 1802, 400):
            assert solve(*args) == want, (name, args)


def test_inverse_index_tasks(probes):
    import rank_probes

    def invert(i, k):
        return i + i // (k - 1)

    formulas = {
        "sector": invert,
        "packet": lambda j, k: 1 + invert(j - 1, k),
        "reserved": lambda i, k, r: i + (i + k - 1 - r) // (k - 1),
        "gapBlocks": lambda i, u, v: i + v * (i // u),
        "secondFilter": lambda i, a, b: invert(invert(i, b), a),
        "rowHeaders": lambda i, k: 1 + invert(i, k),
    }
    assert rank_probes.TASKS.keys() == formulas.keys()
    for name, solve in formulas.items():
        for args, expected in rank_probes.cases(name, 7339, 600):
            assert solve(*args) == expected, (name, args)


def test_survivor_boundary_grid():
    # Reproduce the two expressions observed on the zero-based survivor probe.
    # Search for the shortest prefix containing i+1 survivors, independent of
    # the block arithmetic used by both expressions.
    total = early = 0
    for k in [*range(2, 68), 97, 10**9 + 7, 2**64 + 1]:
        indices = set(range(512))
        for blocks in (1, 2, 100, 2**53 + 1, 10**24):
            indices.update(blocks * (k - 1) + delta for delta in (-1, 0, 1))
        for i in indices:
            lo, hi = 0, 2 * (i + 1)
            while lo < hi:
                mid = (lo + hi) // 2
                if mid - mid // k > i:
                    hi = mid
                else:
                    lo = mid + 1
            assert i + i // (k - 1) == lo - 1
            total += 1
            early += int(i + (i + 1) // (k - 1) != lo - 1)
    assert (total, early) == (35946, 2633)
