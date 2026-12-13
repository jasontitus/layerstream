"""Independent, deterministic small-instance oracles for the pinned contest pool."""

import itertools as it
import json
import random

# Index in the pinned, screened pool and short prefix of the original task ID.
TRAIN = [3, 5, 54, 61, 77, 83, 94, 101, 113]
VALID = [1, 115]


def line(items):
    return " ".join(map(str, items)) + "\n"


def lines(rows):
    return "".join(map(line, rows))


def probe(i, trial):
    rng = random.Random(1017 + 100 * i + trial)
    pick = rng.randint
    n = pick(3, 8)
    if i == 3:
        h, w = pick(2, 10), pick(2, 10)
        cells = list(it.product(range(1, h + 1), range(1, w + 1)))
        blocked = rng.sample(cells[1:-1], pick(1, len(cells) - 2))
        dp = {(0, 1): 1}
        for x, y in cells:
            if (x, y) not in blocked:
                dp[x, y] = dp.get((x - 1, y), 0) + dp.get((x, y - 1), 0)
        return line([h, w, len(blocked)]) + lines(blocked), dp[h, w]
    if i == 5:
        a = [pick(0, 10) for _ in range(n)]
        raw = f"{n}\n" + line(a)
        ops = []
        for _ in range(pick(1, 22)):
            j, x = pick(0, n - 1), pick(0, 10)
            if pick(0, 1):
                ops.append([1, j + 1, x])
                a[j] = x
            else:
                ops.append([2, x])
                a = [max(x, v) for v in a]
        return raw + str(len(ops)) + "\n" + lines(ops), line(a)
    if i == 54:
        a, b = (
            [(1, 1), (10**13, 413), (17, 800)][trial]
            if trial < 3
            else (pick(1, 5000), pick(1, 5000))
        )
        return line([a, b]), sum(a % j for j in range(1, b + 1)) % 1_000_000_007
    if i == 61:
        size = pick(1, n)
        k = pick(1, (n + 1) // (size + 1))
        shots = rng.sample(range(1, n + 1), pick(1, n))
        possible = [
            set().union(*(range(x, x + size) for x in pos))
            for pos in it.combinations(range(1, n - size + 2), k)
            if all(y > x + size for x, y in it.pairwise(pos))
        ]
        first = next(
            (
                t
                for t in range(1, len(shots) + 1)
                if all(p.intersection(shots[:t]) for p in possible)
            ),
            -1,
        )
        return line([n, k, size]) + line([len(shots)]) + line(shots), first
    if i in (77, 94):
        pairs = list(it.combinations(range(1, n + 1), 2))
        edges = set(rng.sample(pairs, pick(0, len(pairs))))
        if i == 77:
            cost = [
                sum(len(set(edge) & set(group)) == 1 for edge in edges)
                for group in it.combinations(range(1, n + 1), 3)
                if set(it.combinations(group, 2)) <= edges
            ]
            return line([n, len(edges)]) + lines(sorted(edges)), min(cost, default=-1)
        edges.update((j, j + 1) for j in range(1, n))
        s, t = rng.sample(range(1, n + 1), 2)

        def dist(graph):
            seen = {s}
            d = 0
            while t not in seen:
                seen = seen.union(*(e for e in graph if seen.intersection(e)))
                d += 1
            return d

        return line([n, len(edges), s, t]) + lines(sorted(edges)), sum(
            dist(edges | {e}) == dist(edges) for e in set(pairs) - edges
        )
    if i == 83:
        a = [0] * n if not trial else [pick(-4, 4) for _ in range(n)]
        threshold = 0 if not trial else pick(-6, 6)
        return line([n, threshold]) + line(a), sum(
            sum(a[left:r]) < threshold for left, r in it.combinations(range(n + 1), 2)
        )
    if i == 101:
        a = [pick(0, 3) for _ in range(n)]
        target = rng.choice([0, pick(1, 80), sum(a) ** 2])
        segs = list(it.combinations(range(n + 1), 2))
        return line([target]) + "".join(map(str, a)) + "\n", sum(
            sum(x * y for x in a[left:r] for y in a[j:k]) == target
            for left, r in segs
            for j, k in segs
        )
    if i == 113:
        k = pick(1, n)
        books = [(pick(1, 7), pick(0, 1), pick(0, 1)) for _ in range(n)]
        values = [
            sum(b[0] for b in group)
            for size in range(k, n + 1)
            for group in it.combinations(books, size)
            if all(sum(b[j] for b in group) >= k for j in (1, 2))
        ]
        return line([n, k]) + lines(books), min(values, default=-1)
    if i == 1:
        m = pick(2, 5)
        languages = [set(rng.sample(range(1, m + 1), pick(0, m) if trial else 0)) for _ in range(n)]
        remaining = set(range(n))
        groups = 0
        while remaining:
            groups += 1
            stack = [remaining.pop()]
            while stack:
                j = stack.pop()
                linked = {k for k in remaining if languages[j] & languages[k]}
                remaining -= linked
                stack.extend(linked)
        return line([n, m]) + lines([len(s), *sorted(s)] for s in languages), groups - int(
            any(languages)
        )
    if i == 115:
        s = ["0", "X", "XX", "X_X", "_X0X", "0_5", "____", "25", "2_5", "X5", "_0", "5_X_"][trial]

        def valid(x):
            digs = set()
            for a, b in zip(s, str(x), strict=True):
                if a == "X":
                    digs.add(b)
                elif a != "_" and a != b:
                    return False
            return len(digs) <= 1

        return s + "\n", sum(valid(x) for x in range(0, 10 ** len(s), 25) if len(str(x)) == len(s))
    raise ValueError(i)


IDS = dict(
    zip(
        TRAIN + VALID,
        "6b456ed8b57b f7f1357ad69b 41f4752d005b 7190dca5d7e5 3c299df59313 d93d77df2101 36c5815251aa 0acd246fd97f 7118ebb0af9a c4ebd5b69731 d59fc4477cb9".split(),
        strict=True,
    )
)


def selected(dest):
    by_key = {}
    with (dest / "candidates.jsonl").open() as f:
        for record in map(json.loads, f):
            key = record["row"]["source_id"].removeprefix("codeforces-")[:12]
            if key in by_key:
                raise ValueError("Duplicate source")
            by_key[key] = record
    for i, key in IDS.items():
        r = by_key[key]
        if r["row"]["completion"] != "```python\n" + r["code"] + "\n```":
            raise ValueError("Inconsistent code")
        yield i, r


def check(program, method, tests):
    from layerstream.livecodebench import matches, run_case
    from layerstream.progression import digest

    for t, (raw, expected) in enumerate(tests):
        if not matches(run_case(program, method, raw), str(expected), method):
            raise ValueError(f"Mismatch on case {t}")
    return dict(program_sha=digest(program), tests_sha=digest(tests), count=len(tests))


def check_pool(folder):
    from layerstream.progression import digest

    for i, r in selected(folder):
        tests = r["cases"] + [probe(i, t) for t in range(12)]
        result = check(r["code"], None, tests)
        result["row_sha"] = digest(r["row"])
        print(i, result["count"], flush=True)
        (folder / f"oracle-{i}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    check_pool(Path(sys.argv[1]))
