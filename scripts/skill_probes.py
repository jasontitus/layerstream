"""Original small code-generation questions. Never use these as training rows."""

import itertools
import random

FAMILIES = {
    "windows": {
        "oddWidths": "Count contiguous subarrays of odd length at most m whose sum is negative.",
        "peakWindows": "Count contiguous subarrays of length exactly m whose largest element occurs exactly once.",
        "boundedJumps": "Return the largest absolute difference between two entries at index distance 1 through m inclusive. Return 0 if there is no pair.",
        "edgeWindows": "Count nonempty contiguous subarrays of length at most m whose first and last entries are both equal to the minimum of that subarray.",
    },
    "exclusions": {
        "zeroChoices": "Count nonempty subsets of indices whose selected entries sum to zero and whose size is at most m.",
        "splitSigns": "Count subsets of exactly m indices whose entries include both positive and negative values.",
        "ringChoices": "Count nonempty subsets of at most m indices with no two distinct selected indices adjacent on the circle (first and last are adjacent).",
        "separatedPicks": "Count subsets of exactly m indices with no two consecutive selected indices and nonnegative sum of selected values.",
    },
    "parity": {
        "signSwitches": "Count nonempty contiguous subarrays whose product is negative and whose length is divisible by m.",
        "twoColors": "Count nonempty contiguous subarrays with an even number of distinct values and exactly m zero entries.",
        "maskPairs": "Count unordered pairs of distinct indices whose absolute values have bitwise XOR with precisely m bits set.",
        "oddBuckets": "Count contiguous subarrays for which exactly m distinct values occur an odd number of times inside the subarray.",
    },
    "order": {
        "nearRank": "For every entry, count strictly smaller entries among the preceding m positions. Return the sum of these counts.",
        "equalRanks": "Sort entries by absolute value, preserving input order on ties. Return the sum of original zero-based indices of the first m entries, or all entries if fewer.",
        "tieDistance": "Return the number of index pairs i < j with j-i >= m for which a[i] and a[j] have equal absolute value.",
        "secondGap": "For each nonempty prefix with at least two distinct values, add m if its largest and second-largest distinct values differ by exactly m. Return the total.",
    },
    "state": {
        "bounceCount": "Start at position 0. Try adding each entry in order. If the proposed position is outside [-m,m], stay put and record one rejection. Return the number rejected.",
        "delayedReset": "Start with zero points. Before each addition, reset points to zero if their absolute value is at least m. Add each entry in order. Return the final points.",
        "cooldownHits": "Scan left to right. A positive entry scores one hit and causes the next m entries to be ignored. Zero and negative entries do nothing. Return total hits.",
        "resetBalance": "Start at zero. Add each entry in order. Whenever the result becomes strictly greater than m, negate it once. Return the final value.",
    },
    "paths": {
        "walkCoverage": "Start at index 0. Each step from index i moves to (i+a[i]) modulo len(a). How many distinct indices have been visited after m steps including the start?",
        "escapeCount": "For each start index, repeatedly jump from i to i+a[i] without wrapping. Count starts leaving the array within at most m jumps.",
        "returnTrips": "On a ring, each jump from index i goes to (i+a[i]) modulo len(a). Count start indices that return to themselves at least once during the first m jumps.",
        "sinkCount": "Each index i points to (i+a[i]) modulo len(a). Count distinct indices reached after exactly m jumps when starting from every index.",
    },
}
PROBES = {name: family for family, names in FAMILIES.items() for name in names}
DEVELOPMENT = tuple(k for names in FAMILIES.values() for k in list(names)[:2])
CONFIRMATION = tuple(list(names)[2] for names in FAMILIES.values())
FINAL = tuple(list(names)[3] for names in FAMILIES.values())


def task(name):
    family = PROBES[name]
    limit = 14 if family == "exclusions" else 60
    return dict(
        question_content=FAMILIES[family][name]
        + f" Entries are integers from -5 to 5. 1 <= len(a) <= {limit}. 1 <= m <= 6. Return the exact integer result.",
        starter_code=f"class Solution:\n    def {name}(self, a: list[int], m: int) -> int:\n        pass",
    )


def oracle(name, a, m):
    n = len(a)
    family = PROBES[name]
    if family == "exclusions":
        total = 0
        for size in range(1, min(m, n) + 1):
            for picked in itertools.combinations(range(n), size):
                values = [a[i] for i in picked]
                gap = all(j - i > 1 for i, j in itertools.pairwise(picked))
                if name == "zeroChoices":
                    total += sum(values) == 0
                elif name == "splitSigns":
                    total += size == m and min(values) < 0 < max(values)
                elif name == "ringChoices":
                    total += gap and (size == 1 or picked[-1] - picked[0] < n - 1)
                else:
                    total += size == m and gap and sum(values) >= 0
        return total
    pairs = itertools.combinations(range(n), 2)
    if name == "boundedJumps":
        return max((abs(a[i] - a[j]) for i, j in pairs if j - i <= m), default=0)
    if name == "maskPairs":
        return sum(bin(abs(a[i]) ^ abs(a[j])).count("1") == m for i, j in pairs)
    if name == "nearRank":
        return sum(j - i <= m and a[i] < a[j] for i, j in pairs)
    if name == "tieDistance":
        return sum(j - i >= m and abs(a[i]) == abs(a[j]) for i, j in pairs)
    if name == "equalRanks":
        return sum(i for _, i in sorted((abs(v), i) for i, v in enumerate(a))[:m])
    if name == "secondGap":
        ordered = [sorted(set(a[:i])) for i in range(1, n + 1)]
        return m * sum(len(b) > 1 and b[-1] - b[-2] == m for b in ordered)
    if family == "paths":
        trails = []
        for start in range(n):
            path = [start]
            for _ in range(m):
                i = path[-1]
                j = i + a[i]
                if name == "escapeCount" and not 0 <= j < n:
                    break
                path.append(j % n)
            trails.append(path)
        if name == "walkCoverage":
            return len(set(trails[0]))
        if name == "escapeCount":
            return sum(len(t) <= m for t in trails)
        if name == "returnTrips":
            return sum(t[0] in t[1:] for t in trails)
        return len({t[-1] for t in trails})
    if family == "state":
        pos = count = next_index = 0
        for i, v in enumerate(a):
            if name == "bounceCount":
                if abs(pos + v) > m:
                    count += 1
                else:
                    pos += v
            elif name == "cooldownHits":
                if i >= next_index and v > 0:
                    count += 1
                    next_index = i + m + 1
            elif name == "resetBalance":
                pos += v
                if pos > m:
                    pos = -pos
            else:
                pos = v if abs(pos) >= m else pos + v
        return count if name in {"bounceCount", "cooldownHits"} else pos
    total = 0
    for i, j in itertools.combinations(range(n + 1), 2):
        s = a[i:j]
        if name == "oddWidths":
            total += len(s) <= m and len(s) % 2 == 1 and sum(s) < 0
        elif name == "peakWindows":
            total += len(s) == m and s.count(max(s)) == 1
        elif name == "edgeWindows":
            total += len(s) <= m and s[0] == s[-1] == min(s)
        elif name == "signSwitches":
            total += len(s) % m == 0 and 0 not in s and sum(v < 0 for v in s) % 2 == 1
        elif name == "twoColors":
            total += len(set(s)) % 2 == 0 and s.count(0) == m
        elif name == "oddBuckets":
            total += sum(s.count(x) % 2 for x in set(s)) == m
        else:
            raise ValueError(name)
    return total


def cases(name, stress=False):
    rng = random.Random(f"held-v1-{name}-{stress}")
    limit = 14 if PROBES[name] == "exclusions" else 60
    fixed = [
        ([0], 1),
        ([-3], 2),
        ([2, -2, 0, 1, -1, 0], 1),
        ([0, 0, 0, 0], 2),
        ([3, -1, -1, 3, 0], 3),
        ([-5, 5, -5, 5], 6),
    ]
    inputs = [] if stress else fixed
    for i in range(12 if stress else 10):
        n = limit - i % 5 if stress else i + 3
        inputs.append(([rng.choice([-5, -3, -1, 0, 0, 1, 2, 5]) for _ in range(n)], 1 + i % 6))
    for a, m in inputs:
        yield [a, m], oracle(name, a, m)
