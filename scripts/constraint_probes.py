"""Short expression challenges. Each oracle uses small concrete instances."""

import itertools
import random

GROUPS = {
    "geometry": {
        "perimeterCells": (
            "w, h",
            "A w by h grid of unit cells has w,h >= 1. Count distinct cells on its outer border. Handle one-cell-wide grids.",
        ),
        "diagonalCells": (
            "w, h",
            "How many unit cells in a w by h grid does the straight line from (0,0) to (w,h) enter strictly inside? Touching a vertex alone does not count. w,h positive.",
        ),
        "taxicab": (
            "x, y, r",
            "Return the smallest Manhattan distance from integer point (x,y) to an integer point on the boundary of the square [-r,r] by [-r,r]. r >= 1. The point can be inside.",
        ),
        "parityBox": (
            "x, y, r",
            "Count lattice points (i,j) strictly inside a square centered at (x,y) with sides parallel to the axes and side length 2*r, for which i+j is even. r >= 1.",
        ),
        "rightSteps": (
            "a, b, c, d",
            "Starting at (0,0) move only right or up one unit at a time to (a,b). Count paths avoiding (c,d). 0 <= c <= a and 0 <= d <= b. Avoidance includes endpoints.",
        ),
    },
    "indexing": {
        "transpose": (
            "i, w, h",
            "A matrix of h rows and w columns is transposed, then each resulting row is reversed. Which original flat index ends at flat index i? All indices zero-based, row-major. w,h positive and i valid.",
        ),
        "serpent": (
            "i, w, h",
            "Visit each row of a w-column h-row grid top to bottom, going right on even rows and left on odd rows. The first cell is (0,0). Return the row-major flat index of the i-th visit, zero-based. i valid.",
        ),
        "cutPaste": (
            "i, a, b, n",
            "Move the slice [a,b) to the front of a list of length n without changing internal order. Return the new position of the original element i. Zero-based. 0 <= a <= b <= n and 0 <= i < n.",
        ),
        "reflect": (
            "i, d, n",
            "A token starts at i facing right on cells 0 through n-1. Move d unit steps, reversing direction at each endpoint without pausing. Return final position. n >= 2, d >= 0, 0 <= i < n.",
        ),
        "rotateSlice": (
            "i, a, b, d",
            "Rotate just the half-open slice [a,b) right by d positions. Return the original index now occupying index i. 0 <= a < b, d can be negative. i is a valid zero-based index, possibly outside the slice.",
        ),
    },
    "counting": {
        "oddPairs": (
            "n, k",
            "How many unordered pairs of distinct elements of 1..n have opposite parity and difference in absolute value at least k? 1 <= k <= n. Use a closed form.",
        ),
        "triangleSum": (
            "n, m",
            "Count unordered pairs of distinct positive integers at most n whose sum is exactly m. n and m are positive.",
        ),
        "chooseBoth": (
            "r, b, k",
            "There are r red objects and b blue objects, all distinct. Count k-element subsets with at least one of each color. r,b >= 0 and 0 <= k <= r+b.",
        ),
        "dice": (
            "s, t",
            "Three labeled dice each show an integer from 1 through s. Count ordered outcomes totaling t. s >= 1 and 1 <= t <= 3*s+1. Use constant time.",
        ),
        "divisible": (
            "n, a, b, c",
            "Count integers from 1 through n divisible by exactly one of the three listed divisors a,b,c. Duplicate divisors are separate tests. All inputs positive.",
        ),
    },
    "bit fields": {
        "setColumn": (
            "n, j",
            "Count integers x from 0 through n inclusive whose bit j is one. The least significant bit is bit zero. n,j >= 0. Use constant time.",
        ),
        "transitions": (
            "x, w",
            "Read nonnegative integer x as exactly w binary digits including leading zeroes. Count adjacent pairs of unequal bits. w >= 1 and x < 2**w. Use constant time.",
        ),
        "exchange": (
            "x, p, q, w",
            "Exchange the two w-bit fields starting at bit offsets p and q of nonnegative integer x. Preserve all other bits. Bit zero is least significant. p >= 0, w >= 1, q >= p+w.",
        ),
        "trailing": (
            "x, w",
            "Count consecutive one bits starting from the least significant bit of x. 0 <= x < 2**w, w >= 1. Use integer bit operations only.",
        ),
        "rotateRight": (
            "x, w, k",
            "Return a right circular rotation of the w-bit unsigned integer x by k positions. k may be negative or larger than w. w >= 1, 0 <= x < 2**w.",
        ),
    },
    "integer arithmetic": {
        "closest": (
            "a, b",
            "Round the rational a/b to the nearest integer, resolving exact ties away from zero. a may be negative and b > 0. Use integer operations only.",
        ),
        "residue": (
            "a, b, m",
            "Find the smallest nonnegative x with (a*x) % m == b, or -1 if impossible. 1 <= a, 0 <= b < m, m >= 2. You may use Python's three-argument pow.",
        ),
        "strictSquare": (
            "n",
            "Count positive perfect squares strictly smaller than integer n. n >= 0. Use exact integer operations.",
        ),
        "workingDays": (
            "d, n",
            "Day zero is a weekday numbered d, where 0=Monday through 6=Sunday. Count Monday through Friday days among the first n days including day zero if n>0. n >= 0.",
        ),
        "roundTrip": (
            "a, b, m",
            "Return the signed shortest displacement from a to b on a ring of m positions. Use a positive displacement on ties. 0 <= a,b < m and m >= 2.",
        ),
    },
    "resource allocation": {
        "duos": (
            "a, b, c",
            "There are a,b,c items in three colors. Each pair must contain two different colors. Find the maximum number of disjoint pairs. Counts are nonnegative.",
        ),
        "level": (
            "a, b, n",
            "Two bins hold a,b balls. Distribute n additional balls between them. Return the smallest possible maximum final bin size. a,b,n >= 0.",
        ),
        "minority": (
            "a, b",
            "Use nonnegative counts a,b of red and blue items. Each group needs three items, at least one of each color. Return the maximum number of disjoint groups.",
        ),
        "minimumCost": (
            "n, k, a, b",
            "Singles cost a each. A bundle of k items costs b. Find minimum cost to obtain at least n items, allowing excess. All inputs positive.",
        ),
        "transfer": (
            "a, b, k",
            "Two piles start with a and b coins. Exactly k times move one coin from either nonempty pile to the other. Return the minimum possible absolute final difference. a,b,k >= 0 and a+b > 0.",
        ),
    },
}
TASKS = {name: spec for group in GROUPS.values() for name, spec in group.items()}


def cases(name, seed, count):
    rng = random.Random(f"{seed}-{name}")
    pick = rng.randint
    for _ in range(count):
        w, h = pick(1, 12), pick(1, 12)
        i = pick(0, w * h - 1)
        n = pick(2, 22)
        k = pick(1, n)
        x, y, r = pick(-12, 12), pick(-12, 12), pick(1, 9)
        if name == "perimeterCells":
            yield (
                [w, h],
                sum(i in (0, w - 1) or j in (0, h - 1) for i in range(w) for j in range(h)),
            )
        elif name == "diagonalCells":
            yield (
                [w, h],
                sum(
                    max(i * h, j * w) < min((i + 1) * h, (j + 1) * w)
                    for i in range(w)
                    for j in range(h)
                ),
            )
        elif name == "taxicab":
            yield (
                [x, y, r],
                min(
                    abs(i - x) + abs(j - y)
                    for i in range(-r, r + 1)
                    for j in range(-r, r + 1)
                    if max(abs(i), abs(j)) == r
                ),
            )
        elif name == "parityBox":
            yield (
                [x, y, r],
                sum(
                    (i + j) % 2 == 0
                    for i in range(x - r + 1, x + r)
                    for j in range(y - r + 1, y + r)
                ),
            )
        elif name == "rightSteps":
            a, b = pick(0, 9), pick(0, 9)
            c, d = pick(0, a), pick(0, b)
            ways = {}
            for u in range(a + 1):
                for v in range(b + 1):
                    ways[u, v] = (
                        0
                        if (u, v) == (c, d)
                        else int(u == v == 0) + ways.get((u - 1, v), 0) + ways.get((u, v - 1), 0)
                    )
            yield [a, b, c, d], ways[a, b]
        elif name in ("transpose", "serpent"):
            rows = [list(range(j * w, j * w + w)) for j in range(h)]
            if name == "transpose":
                rows = [list(reversed(t)) for t in zip(*rows)]
            else:
                for row in rows[1::2]:
                    row.reverse()
            yield [i, w, h], sum(rows, [])[i]
        elif name in ("cutPaste", "rotateSlice"):
            a = pick(0, n - 1)
            b = pick(a + int(name == "rotateSlice"), n)
            j = pick(0, n - 1)
            arr = list(range(n))
            if name == "cutPaste":
                yield [j, a, b, n], (arr[a:b] + arr[:a] + arr[b:]).index(j)
            else:
                d = pick(-30, 30)
                for _ in range(abs(d)):
                    if d > 0:
                        arr.insert(a, arr.pop(b - 1))
                    else:
                        arr.insert(b - 1, arr.pop(a))
                yield [j, a, b, d], arr[j]
        elif name == "reflect":
            start = pos = pick(0, n - 1)
            d = pick(0, 4 * n)
            direction = 1
            for _ in range(d):
                if pos == n - 1:
                    direction = -1
                if pos == 0:
                    direction = 1
                pos += direction
            yield [start, d, n], pos
        elif name == "oddPairs":
            yield (
                [n, k],
                sum(
                    j - i >= k and (j - i) % 2 == 1
                    for i, j in itertools.combinations(range(1, n + 1), 2)
                ),
            )
        elif name == "triangleSum":
            m = pick(1, 2 * n + 4)
            yield [n, m], sum(i + j == m for i, j in itertools.combinations(range(1, n + 1), 2))
        elif name == "chooseBoth":
            a, b = pick(0, 6), pick(0, 6)
            k = pick(0, a + b)
            yield (
                [a, b, k],
                sum(len(set(group)) == 2 for group in itertools.combinations("r" * a + "b" * b, k)),
            )
        elif name == "dice":
            s = pick(1, 8)
            t = pick(1, 3 * s + 1)
            yield (
                [s, t],
                sum(sum(outcome) == t for outcome in itertools.product(range(1, s + 1), repeat=3)),
            )
        elif name == "divisible":
            divs = rng.choices(range(1, 10), k=3)
            yield [n, *divs], sum(sum(i % v == 0 for v in divs) == 1 for i in range(1, n + 1))
        elif name == "setColumn":
            z, j = pick(0, 1024), pick(0, 10)
            yield [z, j], sum((v >> j) & 1 for v in range(z + 1))
        elif name in ("transitions", "trailing", "rotateRight"):
            z = pick(0, (1 << w) - 1)
            bits = format(z, f"0{w}b")
            if name == "transitions":
                yield [z, w], sum(i != j for i, j in itertools.pairwise(bits))
            elif name == "trailing":
                yield [z, w], w - len(bits.rstrip("1"))
            else:
                shift = x % w
                yield [z, w, x], int(bits[-shift:] + bits[:-shift], 2)
        elif name == "exchange":
            p = pick(0, 4)
            q = p + w + pick(0, 4)
            z = pick(0, (1 << (q + w + 2)) - 1)
            bits = list(bin(z)[2:][::-1].ljust(q + w + 2, "0"))
            bits[p : p + w], bits[q : q + w] = bits[q : q + w], bits[p : p + w]
            yield [z, p, q, w], int("".join(reversed(bits)), 2)
        elif name == "closest":
            yield [x, w], min(range(-13, 14), key=lambda v: (abs(x - v * w), -abs(v)))
        elif name == "residue":
            b = pick(0, n - 1)
            yield [w, b, n], next((v for v in range(n) if v * w % n == b), -1)
        elif name == "strictSquare":
            z = pick(0, 300)
            yield [z], sum(i * i < z for i in range(1, 20))
        elif name == "workingDays":
            d, days = pick(0, 6), pick(0, 60)
            yield [d, days], sum((d + i) % 7 < 5 for i in range(days))
        elif name == "roundTrip":
            a, b = pick(0, n - 1), pick(0, n - 1)
            yield (
                [a, b, n],
                min((v for v in range(-n, n + 1) if (v + a) % n == b), key=lambda v: (abs(v), -v)),
            )
        elif name == "duos":
            a, b, c = pick(0, 9), pick(0, 9), pick(0, 9)
            yield (
                [a, b, c],
                max(
                    i + j + t
                    for i in range(a + 1)
                    for j in range(a - i + 1)
                    for t in range(c - j + 1)
                    if i + t <= b
                ),
            )
        elif name == "level":
            a, b, z = pick(0, 18), pick(0, 18), pick(0, 18)
            yield [a, b, z], min(max(a + i, b + z - i) for i in range(z + 1))
        elif name == "minority":
            a, b = pick(0, 19), pick(0, 19)
            yield (
                [a, b],
                max(
                    i + j
                    for i in range(a + 1)
                    for j in range(b + 1)
                    if 2 * i + j <= a and i + 2 * j <= b
                ),
            )
        elif name == "minimumCost":
            yield [n, k, w, h], min(i * h + max(n - i * k, 0) * w for i in range(n + 1))
        elif name == "transfer":
            a = pick(0, n)
            z = pick(0, 23)
            states = {a}
            for _ in range(z):
                states = {j for i in states for j in (i - 1, i + 1) if 0 <= j <= n}
            yield [a, n - a, z], min(abs(n - 2 * i) for i in states)
        else:
            raise ValueError(name)
