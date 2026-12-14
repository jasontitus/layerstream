"""Independent code-only method exercises with deterministic small-instance oracles."""

import itertools
import random

TASKS = [
    (
        "muteSample(self, changes, cap)",
        "A buffer starts at zero. Each signed integer in changes is added in order. Replace "
        "exactly one change by zero. How many choices of index keep the level in [0, cap] "
        "after every addition? Muting an existing zero is allowed. There are at most 200000 "
        "changes and cap is a nonnegative integer.",
        """        from itertools import accumulate
        levels = list(accumulate(changes))
        lo = hi = None
        valid = [True]
        for value in levels:
            valid.append(valid[-1] and 0 <= value <= cap)
        count = 0
        for i in range(len(changes) - 1, -1, -1):
            lo = levels[i] if lo is None else min(lo, levels[i])
            hi = levels[i] if hi is None else max(hi, levels[i])
            if valid[i] and hi - cap <= changes[i] <= lo:
                count += 1
        return count""",
    ),
    (
        "ferryToll(self, crossings)",
        "Each crossing [a,b,w] joins position a on one riverbank to b on the other. For each "
        "unordered pair whose positions are in strictly opposite orders on the two banks, "
        "charge the product of their weights. Ties on either bank incur no charge. Return "
        "the total. All values are integers, weights are positive, and n <= 100000.",
        """        rank = {b: i for i, b in enumerate(sorted({b for _, b, _ in crossings}), 1)}
        tree = [0] * (len(rank) + 1)
        total = answer = 0
        for a, b, w in sorted(crossings):
            j = rank[b]
            larger = total
            while j:
                larger -= tree[j]
                j -= j & -j
            answer += w * larger
            j = rank[b]
            while j < len(tree):
                tree[j] += w
                j += j & -j
            total += w
        return answer""",
    ),
    (
        "stencilOffsets(self, ring, stamp)",
        "The lowercase letters on a ring repeat clockwise forever. Count starting positions "
        "0 through len(ring)-1 where reading len(stamp) letters gives stamp exactly. The "
        "stamp may wrap several times. Count distinct starts even if their rotations agree. "
        "Both lengths are in [1, 300000]. Use linear time.",
        """        m = len(stamp)
        back = [0] * m
        j = 0
        for i in range(1, m):
            while j and stamp[j] != stamp[i]:
                j = back[j - 1]
            j += stamp[j] == stamp[i]
            back[i] = j
        count = j = 0
        for i in range(len(ring) + m - 1):
            c = ring[i % len(ring)]
            while j and stamp[j] != c:
                j = back[j - 1]
            j += stamp[j] == c
            if j == m:
                count += 1
                j = back[-1]
        return count""",
    ),
    (
        "relayClock(self, n, links)",
        "Starting at station 0 at time 0, return the earliest arrival time at n-1 or -1 "
        "if unreachable. A directed link [a,b,p,r,d] departs a at nonnegative integer "
        "times t with t mod p = r and takes d time to reach b. You may wait or depart "
        "immediately upon arrival. All entries are integers, 0 <= r < p, d >= 1. "
        "Stations are numbered 0 to n-1. Up to 100000 stations and 200000 links.",
        """        from heapq import heappop, heappush
        graph = [[] for _ in range(n)]
        for a, b, p, r, d in links:
            graph[a].append((b, p, r, d))
        dist = [float('inf')] * n
        dist[0] = 0
        queue = [(0, 0)]
        while queue:
            t, a = heappop(queue)
            if dist[a] != t:
                continue
            if a == n - 1:
                return t
            for b, p, r, d in graph[a]:
                arrival = t + (r - t) % p + d
                if arrival < dist[b]:
                    dist[b] = arrival
                    heappush(queue, (arrival, b))
        return -1""",
    ),
    (
        "singleBeam(self, size, beams)",
        "A circular display has cells 0 through size-1. A beam [a,b] lights every cell "
        "from a to b inclusive in increasing cyclic order. Equal endpoints light one "
        "cell. Return how many cells are lit by exactly one beam. Duplicate beams count "
        "individually. Integer size is in [1, 10**18], with at most 200000 beams.",
        """        from collections import Counter
        events = Counter({0: 0, size: 0})
        active = 0
        for a, b in beams:
            active += a > b
            events[a] += 1
            events[b + 1] -= 1
        left = answer = 0
        for pos in sorted(events):
            if active == 1:
                answer += pos - left
            active += events[pos]
            left = pos
        return answer""",
    ),
    (
        "pigmentPlan(self, prices, fee)",
        "Pick one pigment per day. prices[i][j] is the cost of pigment j on day i. "
        "Pay an extra fee for each pair of consecutive days using the same pigment. "
        "Return the minimum total cost. The rectangular matrix has at least one row "
        "and one column, at most 300000 entries. All costs and fee are nonnegative "
        "integers. Use linear time in the number of entries.",
        """        costs = prices[0][:]
        for row in prices[1:]:
            first = min(range(len(costs)), key=costs.__getitem__)
            best = costs[first]
            second = min((v for j, v in enumerate(costs) if j != first), default=float('inf'))
            costs = [c + min(v + fee, second if j == first else best)
                     for j, (c, v) in enumerate(zip(row, costs))]
        return min(costs)""",
    ),
    (
        "steadySpans(self, samples, limit)",
        "A sequence of signed integer sensor readings has at most 300000 entries. "
        "Count nonempty contiguous spans whose largest reading differs from their "
        "smallest by at most limit, a nonnegative integer. Count spans by position. "
        "Use O(n) time.",
        """        from collections import deque
        low, high = deque(), deque()
        start = count = 0
        for i, value in enumerate(samples):
            while low and samples[low[-1]] >= value:
                low.pop()
            while high and samples[high[-1]] <= value:
                high.pop()
            low.append(i)
            high.append(i)
            while samples[high[0]] - samples[low[0]] > limit:
                if low[0] == start:
                    low.popleft()
                if high[0] == start:
                    high.popleft()
                start += 1
            count += i - start + 1
        return count""",
    ),
    (
        "labelTrail(self, arrow)",
        "Each of n labels, numbered 0 through n-1, points to one label. From i follow "
        "arrow[i], then its arrow, and so on. For every starting label return how many "
        "distinct labels are visited before the first repetition, including the start. "
        "Return the list in label order. Self loops are allowed. Use O(n) time for "
        "1 <= n <= 200000.",
        """        n = len(arrow)
        answer = [0] * n
        for start in range(n):
            if answer[start]:
                continue
            pos = {}
            path = []
            u = start
            while not answer[u] and u not in pos:
                pos[u] = len(path)
                path.append(u)
                u = arrow[u]
            if u in pos:
                length = len(path) - pos[u]
                for v in path[pos[u]:]:
                    answer[v] = length
            for v in reversed(path):
                if not answer[v]:
                    answer[v] = 1 + answer[arrow[v]]
        return answer""",
    ),
    (
        "trimRolls(self, lengths, cuts)",
        "Each roll has a positive integer length. A cut splits one piece into two "
        "positive integer lengths. After exactly cuts cuts, what is the smallest possible "
        "length of the longest piece? Return -1 if impossible. There are 1 to 200000 "
        "rolls of length at most 10**12. cuts is a nonnegative integer.",
        """        if cuts > sum(lengths) - len(lengths):
            return -1
        lo, hi = 1, max(lengths)
        while lo < hi:
            mid = (lo + hi) // 2
            needed = sum((x - 1) // mid for x in lengths)
            if needed <= cuts:
                hi = mid
            else:
                lo = mid + 1
        return lo""",
    ),
    (
        "invoiceBundles(self, amounts, low, high)",
        "Return how many nonempty subsets of invoice indices have total amount in the "
        "closed interval [low, high]. Negative and zero amounts are allowed. Equal "
        "amounts at different indices are distinct. There are at most 36 invoices, "
        "all inputs are integers and low <= high.",
        """        from bisect import bisect_left, bisect_right
        def sums(group):
            values = [0]
            for x in group:
                values += [v + x for v in values]
            return values
        mid = len(amounts) // 2
        right = sorted(sums(amounts[mid:]))
        count = 0
        for v in sums(amounts[:mid]):
            count += bisect_right(right, high - v) - bisect_left(right, low - v)
        return count - (low <= 0 <= high)""",
    ),
    (
        "statusLamps(self, parent, setting)",
        "Lamp 0 is the root of a tree. parent[0] is -1 and lamp i > 0 has parent "
        "parent[i] in [0,i-1]. No child and parent may both be lit. setting[i] is "
        "0 for forced dark, 1 for forced lit, or -1 for free. Count valid configurations "
        "modulo 1000000007. Both arrays contain n integers, 1 <= n <= 300000.",
        """        mod = 1000000007
        dark = [int(s != 1) for s in setting]
        lit = [int(s != 0) for s in setting]
        for i in range(len(parent) - 1, 0, -1):
            p = parent[i]
            dark[p] = dark[p] * (lit[i] + dark[i]) % mod
            lit[p] = lit[p] * dark[i] % mod
        return (dark[0] + lit[0]) % mod""",
    ),
    (
        "badgeLengths(self, badges)",
        "Each badge is a nonempty lowercase string. For every badge find the shortest "
        "nonempty prefix of that badge that is not a prefix of any other badge. Return "
        "lengths in input order, using -1 if no such prefix exists. Duplicates count "
        "as different badges. The total number of letters is at most 200000.",
        """        order = sorted(range(len(badges)), key=badges.__getitem__)
        needed = [1] * len(order)
        for i, j in zip(order, order[1:]):
            a, b = badges[i], badges[j]
            k = 0
            while k < min(len(a), len(b)) and a[k] == b[k]:
                k += 1
            needed[i] = max(needed[i], k + 1)
            needed[j] = max(needed[j], k + 1)
        return [k if k <= len(s) else -1 for k, s in zip(needed, badges)]""",
    ),
]


def _case(name, rng, index):
    pick = rng.randint
    n = 1 if index == 0 else pick(2, 8)
    if name == "muteSample":
        changes = [pick(-3, 4) for _ in range(n)]
        cap = pick(0, 8)
        return [changes, cap], sum(
            all(0 <= x <= cap for x in itertools.accumulate(changes[:i] + changes[i + 1 :]))
            for i in range(n)
        )
    if name == "ferryToll":
        rows = [[pick(-2, 2), pick(-2, 2), pick(1, 8)] for _ in range(n)]
        return [rows], sum(
            w * v
            for (a, b, w), (c, d, v) in itertools.combinations(rows, 2)
            if (a - c) * (b - d) < 0
        )
    if name == "stencilOffsets":
        ring = "".join(rng.choices("ab", k=n))
        length = pick(1, 3 * n)
        start = pick(0, n - 1)
        tape = ring * 4
        stamp = tape[start : start + length] if index % 2 else "".join(rng.choices("ab", k=length))
        return [ring, stamp], sum(tape.startswith(stamp, i) for i in range(n))
    if name == "relayClock":
        links = []
        for a, b in itertools.permutations(range(n), 2):
            if pick(0, 3) == 0:
                p = pick(1, 4)
                links.append([a, b, p, pick(0, p - 1), pick(1, 5)])
        # A simple path waits at most 3 ticks and travels at most 5 ticks per link.
        reachable = [set() for _ in range(8 * n + 6)]
        reachable[0].add(0)
        for t in range(8 * n):
            if n - 1 in reachable[t]:
                return [n, links], t
            reachable[t + 1].update(reachable[t])
            for a, b, period, residue, delay in links:
                if a in reachable[t] and t % period == residue:
                    reachable[t + delay].add(b)
        return [n, links], -1
    if name == "singleBeam":
        beams = [[pick(0, n - 1), pick(0, n - 1)] for _ in range(pick(0, 5))]
        coverage = [0] * n
        for a, b in beams:
            for step in range((b - a) % n + 1):
                coverage[(a + step) % n] += 1
        return [n, beams], coverage.count(1)
    if name == "pigmentPlan":
        k = pick(1, 3)
        costs = [[pick(0, 5) for _ in range(k)] for _ in range(n)]
        fee = pick(0, 7)
        return [costs, fee], min(
            sum(costs[i][c] for i, c in enumerate(path))
            + fee * sum(a == b for a, b in itertools.pairwise(path))
            for path in itertools.product(range(k), repeat=n)
        )
    if name == "steadySpans":
        values = [pick(-4, 4) for _ in range(n)]
        limit = pick(0, 5)
        return [values, limit], sum(
            max(values[i:j]) - min(values[i:j]) <= limit
            for i, j in itertools.combinations(range(n + 1), 2)
        )
    if name == "labelTrail":
        arrow = [pick(0, n - 1) for _ in range(n)]
        counts = []
        for u in range(n):
            visited = set()
            while u not in visited:
                visited.add(u)
                u = arrow[u]
            counts.append(len(visited))
        return [arrow], counts
    if name == "trimRolls":
        lengths = [pick(1, 5) for _ in range(min(n, 3))]
        slots = [(i, j) for i, length in enumerate(lengths) for j in range(1, length)]
        cuts = pick(0, len(slots) + 1)

        def longest(selection):
            pieces = []
            for i, length in enumerate(lengths):
                edges = [0] + [j for roll, j in selection if roll == i] + [length]
                pieces.extend(b - a for a, b in itertools.pairwise(edges))
            return max(pieces)

        return [lengths, cuts], min(map(longest, itertools.combinations(slots, cuts)), default=-1)
    if name == "invoiceBundles":
        amounts = [pick(-3, 3) for _ in range(n)]
        low, high = sorted([pick(-6, 6), pick(-6, 6)])
        return [amounts, low, high], sum(
            low <= sum(subset) <= high
            for size in range(1, n + 1)
            for subset in itertools.combinations(amounts, size)
        )
    if name == "statusLamps":
        parent = [-1] + [pick(0, i - 1) for i in range(1, n)]
        setting = rng.choices([-1, -1, 0, 1], k=n)
        return [parent, setting], sum(
            all(s == -1 or s == v for s, v in zip(setting, bits))
            and all(not (bits[i] and bits[parent[i]]) for i in range(1, n))
            for bits in itertools.product(range(2), repeat=n)
        )
    if name == "badgeLengths":
        badges = ["".join(rng.choices("ab", k=pick(1, 4))) for _ in range(n)]
        return [badges], [
            next(
                (j for j in range(1, len(s) + 1) if sum(b.startswith(s[:j]) for b in badges) == 1),
                -1,
            )
            for s in badges
        ]
    raise ValueError(name)


def examples():
    """Yield JSON-serializable rows and separate (positional arguments, expected value) cases."""
    for signature, task, body in TASKS:
        name = signature.partition("(")[0]
        stub = f"class Solution:\n    def {signature}:"
        row = {
            "source_id": "concise-method-" + name,
            "prompt": (
                "Implement the method in Python 3. Return only one fenced Python code block "
                "with the complete class Solution. Omit comments, explanations and examples."
                f"\n\n{task}\n\n```python\n{stub}\n```"
            ),
            "completion": f"```python\n{stub}\n{body}\n```",
        }
        rng = random.Random("concise-v1-" + name)
        yield row, [_case(name, rng, t) for t in range(12)]
