"""Original Python return-line repairs with independent finite enumerations."""

import itertools
import random

import composition_probes
import constraint_probes
import rank_probes

TASKS = {
    "windows": (
        "a, b, w, s, n",
        "There are n time slots [i*s, i*s+w), i=0..n-1. Count slots sharing positive length with [a,b). Integers a<b can be negative. w,s,n > 0. Use constant time.",
    ),
    "cycles": (
        "n, k",
        "Count ways to choose k of n labeled seats around a circle, with no two chosen seats adjacent. n >= 3 and 0 <= k <= n. Use a closed form.",
    ),
    "stream": (
        "x, p, w, n",
        "A nonnegative n-bit word x is read circularly from the least significant bit. Extract w bits starting at zero-based bit p and wrapping at n. The first extracted bit is the low bit. 0 <= p < n, 1 <= w <= n. Use constant time.",
    ),
    "calendar": (
        "lo, hi, m, r",
        "Count integers x in the closed interval [lo,hi] with x % m == r, including negative x. lo <= hi, m > 0, 0 <= r < m. Use constant time.",
    ),
    "pairs": (
        "a, b, t",
        "Count ordered integer pairs (x,y) with 0 <= x < a, 0 <= y < b and x+y == t. a,b > 0 and t may be negative. Use constant time.",
    ),
    "signed": (
        "x, p, w",
        "Extract bits p through p+w-1 of a nonnegative integer x, where bit 0 is least significant. Interpret the extracted field as a w-bit signed two's complement number. p >= 0 and w >= 1.",
    ),
    "alignment": (
        "t, period, phase",
        "Find the smallest integer strictly larger than t that is congruent to phase modulo period. t and phase may be negative. period is positive. Use constant time.",
    ),
    "gaps": (
        "n, k, d",
        "Count ways to choose k distinct indices of an n-element array with pairwise index distances at least d. 1 <= d, 0 <= k <= n. Use a closed form.",
    ),
    "checker": (
        "x, y, w, h",
        "How many lattice points (i,j) with x <= i < x+w and y <= j < y+h have i+j odd? w,h positive, coordinates can be negative. Use constant time.",
    ),
    "reverse": (
        "i, l, r, n",
        "An array of length n is rotated right by one position, then its half-open slice [l,r) is reversed. Which original zero-based index is now at position i? 0 <= l <= r <= n and 0 <= i < n. Use constant time.",
    ),
    "runs": (
        "n, k, r",
        "How many binary strings of length n with k ones have exactly r maximal runs of ones? 1 <= n, 0 <= k,r <= n. Use a closed form.",
    ),
    "clip": (
        "start, end, step, low, high",
        "How many integers in range(start,end,step) also lie in [low,high]? step is positive, start < end and low <= high, endpoints may be negative. Use constant time.",
    ),
}


DISCOVERY = tuple(TASKS)
TASKS.update(constraint_probes.TASKS)
TASKS.update(composition_probes.TASKS)
TASKS.update(rank_probes.TASKS)
VARIANTS = {
    "offset": ("o", "Count slots sharing positive length with [a,b)."),
    "closed": (
        "",
        "For this question both slots and query are closed intervals [i*s,i*s+w] and [a,b]. Count slots touching the query even at just one endpoint.",
    ),
    "minimum": (
        "k",
        "Count slots whose intersection with [a,b) has length at least k, where k is a positive integer.",
    ),
    "contained": ("", "Count slots wholly contained in [a,b)."),
    "outside": (
        "",
        "Count slots disjoint from [a,b). Touching only at an endpoint counts as disjoint.",
    ),
    "covers": ("", "Count slots which contain all of [a,b)."),
    "earliest": (
        "",
        "Return the smallest slot index sharing positive length with [a,b), or -1 if none.",
    ),
    "latest": (
        "",
        "Return the greatest slot index sharing positive length with [a,b), or -1 if none.",
    ),
}
for key, (suffix, desc) in VARIANTS.items():
    slots = (
        "[o+i*s, o+i*s+w) with arbitrary integer origin o" if key == "offset" else "[i*s, i*s+w)"
    )
    TASKS[key] = (
        "a, b, w, s, n" + (", " + suffix if suffix else ""),
        f"There are n time slots {slots}, i=0..n-1. {desc} Integers a<b can be negative. w,s,n > 0. Use constant time.",
    )


def variant_cases(name, seed, count):
    pick = random.Random(str(seed) + name).randint
    for _ in range(count):
        n, w, s = pick(1, 30), pick(1, 15), pick(1, 12)
        origin = pick(-18, 18) if name == "offset" else 0
        a = pick(origin - 2 * w, origin + n * s + w)
        b = a + pick(1, 2 * w + 1)
        k = pick(1, w + 1)
        args = [a, b, w, s, n]
        slots = [(origin + i * s, origin + i * s + w) for i in range(n)]
        overlaps = [min(b, r) - max(a, lft) for lft, r in slots]
        active = [i for i, v in enumerate(overlaps) if v > 0]
        if name == "offset":
            yield args + [origin], len(active)
        elif name == "closed":
            yield args, sum(v >= 0 for v in overlaps)
        elif name == "minimum":
            yield args + [k], sum(v >= k for v in overlaps)
        elif name == "contained":
            yield args, overlaps.count(w)
        elif name == "outside":
            yield args, n - len(active)
        elif name == "covers":
            yield args, overlaps.count(b - a)
        elif name == "earliest":
            yield args, min(active, default=-1)
        elif name == "latest":
            yield args, max(active, default=-1)
        else:
            raise ValueError(name)


def cases(name, seed, count):
    if name in rank_probes.TASKS:
        yield from rank_probes.cases(name, seed, count)
        return
    if name in composition_probes.TASKS:
        yield from composition_probes.cases(name, seed, count)
        return
    if name in constraint_probes.TASKS:
        yield from constraint_probes.cases(name, seed, count)
        return
    if name in VARIANTS:
        yield from variant_cases(name, seed, count)
        return
    rng = random.Random(str(seed) + name)
    pick = rng.randint
    for j in range(count):
        a, b = pick(-15, 14), pick(1, 13)
        n = pick(3, 12)
        k = pick(0, n)
        w = pick(1, n)
        x = pick(0, (1 << n) - 1)
        p = pick(0, n - 1)
        if name == "windows":
            s = pick(1, 7)
            yield [a, a + b, w, s, n], sum(max(a, i * s) < min(a + b, i * s + w) for i in range(n))
        elif name == "cycles":
            yield (
                [n, k],
                sum(
                    all((i + 1) % n not in group for i in group)
                    for group in itertools.combinations(range(n), k)
                ),
            )
        elif name == "stream":
            yield [x, p, w, n], sum(((x >> ((p + i) % n)) & 1) << i for i in range(w))
        elif name == "calendar":
            r = pick(0, w - 1)
            yield [a, a + b, w, r], sum(v % w == r for v in range(a, a + b + 1))
        elif name == "pairs":
            yield [b, n, a], sum(i + j == a for i in range(b) for j in range(n))
        elif name == "signed":
            val = (x >> p) % (1 << w)
            yield [x, p, w], val if val < 1 << (w - 1) else val - (1 << w)
        elif name == "alignment":
            phase = pick(-20, 20)
            yield [a, b, phase], next(i for i in range(a + 1, a + b + 1) if (i - phase) % b == 0)
        elif name == "gaps":
            d = pick(1, 5)
            yield (
                [n, k, d],
                sum(
                    all(j - i >= d for i, j in itertools.pairwise(group))
                    for group in itertools.combinations(range(n), k)
                ),
            )
        elif name == "checker":
            y = pick(-8, 8)
            yield [a, y, w, b], sum((i + j) % 2 for i in range(a, a + w) for j in range(y, y + b))
        elif name == "reverse":
            left = pick(0, n)
            r = pick(left, n)
            seq = [n - 1] + list(range(n - 1))
            seq[left:r] = seq[left:r][::-1]
            yield [p, left, r, n], seq[p]
        elif name == "runs":
            r = pick(0, min(k + 1, n))
            yield (
                [n, k, r],
                sum(
                    sum(i - 1 not in group for i in group) == r
                    for group in itertools.combinations(range(n), k)
                ),
            )
        elif name == "clip":
            lo = pick(-12, 12)
            hi = lo + pick(0, 12)
            yield [a, a + b, w, lo, hi], sum(lo <= i <= hi for i in range(a, a + b, w))
        else:
            raise ValueError(name)
