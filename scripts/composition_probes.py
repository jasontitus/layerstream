"""Composition probes. Simulate small instances independently of the requested formulas."""

import random

TASKS = {
    "undoAffine": (
        "v, a, b, m",
        "A bytecode instruction replaces x by (a*x+b)%m. Given the resulting v, recover the original x in [0,m). 0<=v<m, b arbitrary, a positive and coprime to m, m>=2. You can use Python pow.",
    ),
    "undoXor": (
        "v, k, b, w",
        "A w-bit counter x is incremented by b with wraparound and THEN XORed with k to produce v. Recover unsigned x. w>=1 and v,k,b are unsigned w-bit numbers.",
    ),
    "zeroParent": (
        "i",
        "A Fenwick tree is stored zero-based. When adding a value at index i, which array index do we update immediately AFTER i? Assume the array is infinite, i>=0.",
    ),
    "prevBlock": (
        "i",
        "A Fenwick tree is stored zero-based. In a prefix-sum query, which array index do we read immediately AFTER i? Return -1 for termination. i>=0.",
    ),
    "pathTurn": (
        "i",
        "A complete binary tree is stored in level order with root at index zero. Reverse the order of the nodes within each level. Return the new index of node i, i>=0.",
    ),
    "treeDist": (
        "i, j",
        "In a complete binary tree stored in level order with root at zero, i and j are indices on the SAME level. Return their distance in edges. The indices are nonnegative and may be equal.",
    ),
    "reverseTags": (
        "a, b, c, d, m",
        "A lazy segment tree tag maps v to a*v+b modulo m. We need to prepend an earlier update v -> c*v+d, so the earlier update runs first. Return ONLY the new additive constant in [0,m). m>=2.",
    ),
    "clockSkew": (
        "x, y, m",
        "A cyclic timer advances by one tick modulo m. At time zero its reading is x. At what strictly positive time does it first show y? m >= 2 and 0 <= x,y < m.",
    ),
    "mixedCarry": (
        "a, b, u, v, k",
        "A counter has high digit a in base u and low digit b in base v. Increment it k times, carrying and wrapping normally. Return the new high digit. 0<=a<u, 0<=b<v, u,v>=2, k>=0.",
    ),
    "deleteRank": (
        "i, k",
        "Starting with 0,1,2,..., simultaneously remove every kth element (first removed is k-1). Return the original value now at zero-based index i in the survivors. i>=0 and k>=2.",
    ),
    "digitAbove": (
        "x, p, b",
        "In the base-b representation of x, erase the digit at position p, closing the gap. Return the resulting integer. Position 0 is the least significant digit. Leading zeros are implicit. b>=2, x,p>=0.",
    ),
    "ringBuffer": (
        "h, n, k, c",
        "A circular queue has capacity c, n elements, and its NEXT WRITE slot is h. Return the physical slot of the kth oldest item, one-based. 1<=k<=n<=c, 0<=h<c.",
    ),
    "skipWeekend": (
        "d, n",
        "Weekdays are numbered 0=Monday through 6=Sunday. Starting on weekday d (0<=d<=4), advance by n business days, skipping Saturdays and Sundays. Return elapsed calendar days. n>=0.",
    ),
    "reverseStride": (
        "n, k, i",
        "For positive integers n and k, form list(range(n))[::k][::-1]. Return its element at valid zero-based index i, in constant time without constructing the list.",
    ),
    "sliceLast": (
        "a, b, s",
        "Find the last element in Python range(a,b,s), where a>b, s<0 and either endpoint may be negative. No lists or range calls.",
    ),
    "flipPrefix": (
        "x, w, k",
        "Interpret x as exactly w binary digits including leading zeros. Invert the first k digits from the LEFT. Return the unsigned result. w>=1, 0<=k<=w, 0<=x<2**w.",
    ),
}


def cases(name, seed, count):
    rng = random.Random(f"{seed}-{name}")
    pick = rng.randint
    for _ in range(count):
        w = pick(1, 12)
        x = pick(0, 2**w - 1)
        a, b, c, d = (pick(-30, 30) for _ in range(4))
        m = pick(2, 30)
        i = pick(0, 255)
        if name == "undoAffine":
            a = rng.choice([t for t in range(1, 2 * m) if len({t * j % m for j in range(m)}) == m])
            x = pick(0, m - 1)
            yield [(a * x + b) % m, a, b, m], x
        elif name == "undoXor":
            b, k = pick(0, 2**w - 1), pick(0, 2**w - 1)
            yield [((x + b) % 2**w) ^ k, k, b, w], x
        elif name in ("zeroParent", "prevBlock"):

            def start(j):
                size = 1
                while (j + 1) % (size * 2) == 0:
                    size *= 2
                return j - size + 1

            yield (
                [i],
                start(i) - 1
                if name == "prevBlock"
                else next(j for j in range(i + 1, 2 * i + 3) if start(j) <= i),
            )
        elif name in ("pathTurn", "treeDist"):
            level = [0]
            while i not in level:
                level = [2 * p + t for p in level for t in (1, 2)]
            if name == "pathTurn":
                yield [i], level[::-1][level.index(i)]
            else:
                j = rng.choice(level)
                u, v = i, j
                distance = 0
                while u != v:
                    u, v = (u - 1) // 2, (v - 1) // 2
                    distance += 2
                yield [i, j], distance
        elif name == "reverseTags":
            y = [(a * ((c * v + d) % m) + b) % m for v in range(m)]
            yield [a, b, c, d, m], y[0]
        elif name == "clockSkew":
            x, y = pick(0, m - 1), pick(0, m - 1)
            yield [x, y, m], next(t for t in range(1, m + 1) if (t + x) % m == y)
        elif name == "mixedCarry":
            u, v = pick(2, 9), pick(2, 9)
            a, b = pick(0, u - 1), pick(0, v - 1)
            h = a
            for _ in range(i):
                b += 1
                if b == v:
                    b = 0
                    h = (h + 1) % u
            yield [a, (b - i) % v, u, v, i], h
        elif name == "deleteRank":
            yield [i, m], [j for j in range(2 * i + 2) if (j + 1) % m][i]
        elif name == "digitAbove":
            p = pick(0, 9)
            digits = []
            value = x
            while value:
                value, digit = divmod(value, m)
                digits.append(digit)
            del digits[p : p + 1]
            yield [x, p, m], sum(t * m**j for j, t in enumerate(digits))
        elif name == "ringBuffer":
            n = pick(1, m)
            h = pick(0, m - 1)
            k = pick(1, n)
            queue = []
            for _ in range(n):
                h = (h - 1) % m
                queue.insert(0, h)
            yield [(h + n) % m, n, k, m], queue[k - 1]
        elif name == "skipWeekend":
            day = pick(0, 4)
            elapsed = 0
            for _ in range(i):
                elapsed += 1
                while (elapsed + day) % 7 >= 5:
                    elapsed += 1
            yield [day, i], elapsed
        elif name == "reverseStride":
            arr = list(range(i + 1))[::w][::-1]
            j = pick(0, len(arr) - 1)
            yield [i + 1, w, j], arr[j]
        elif name == "sliceLast":
            yield [a, a - i - 1, -w], list(range(a, a - i - 1, -w))[-1]
        elif name == "flipPrefix":
            k = pick(0, w)
            bits = format(x, f"0{w}b")
            yield [x, w, k], int(bits[:k].translate(str.maketrans("01", "10")) + bits[k:], 2)
        else:
            raise ValueError(name)
