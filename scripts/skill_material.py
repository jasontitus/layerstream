"""Independent direct-answer training exercises and small exhaustive checks."""

import argparse
import itertools
import json
import math
import random
import runpy
from pathlib import Path

from rapid_examples import DEPENDENCIES, NAMES, TRANSFER, task
from repair_probes import TASKS as REPAIRS
from skill_probes import PROBES

from layerstream import livecodebench as lcb
from layerstream.deepseek_data import Encoder
from layerstream.deepseek_eval import sha
from layerstream.eval_guard import Guard
from layerstream.loop_panel import prompt_ids
from layerstream.progression import digest

EXERCISES = {
    "shelves": (
        "",
        "The first line contains N and K. The next line contains N positive integer book widths in shelf order. Partition them into at most K consecutive shelves without reordering. Print the minimum possible largest occupied shelf width. 1 <= K <= N <= 200000.",
        """n, k = map(int, input().split())
widths = list(map(int, input().split()))
lo, hi = max(widths), sum(widths)
while lo < hi:
    mid = (lo + hi) // 2
    used, current = 1, 0
    for w in widths:
        if current + w > mid:
            used += 1
            current = 0
        current += w
    if used <= k:
        hi = mid
    else:
        lo = mid + 1
print(lo)""",
    ),
    "shuttles": (
        "",
        "Read integers N M followed by M lines u v describing one-way shuttle rides between stops numbered 1 to N. Print the fewest rides to reach stop N from stop 1 or -1 if impossible. 1 <= N <= 200000, 0 <= M <= 200000.",
        """from collections import deque
import sys
read = sys.stdin.readline
n, m = map(int, read().split())
edges = [[] for _ in range(n + 1)]
for _ in range(m):
    u, v = map(int, read().split())
    edges[u].append(v)
dist = [-1] * (n + 1)
dist[1] = 0
queue = deque([1])
while queue:
    u = queue.popleft()
    for v in edges[u]:
        if dist[v] < 0:
            dist[v] = dist[u] + 1
            queue.append(v)
print(dist[n])""",
    ),
    "carousel": (
        "carouselRoutes(self, n: int, k: int, destination: int) -> int",
        "A carousel with k seats numbered from 0 starts at seat 0. At each of n ticks it can stay or advance clockwise by one seat with wraparound. How many command strings end at destination and include at least one advance? Return the result modulo 1000000007. 1 <= n <= 10000, 1 <= k <= 50, 0 <= destination < k.",
        """        mod = 1000000007
        dp = [1] + [0] * (k - 1)
        for _ in range(n):
            dp = [(dp[i] + dp[i-1]) % mod for i in range(k)]
        return (dp[destination] - int(destination == 0)) % mod""",
    ),
    "archive": (
        "archiveMatches(self, times: list[int], labels: list[int], ttl: int) -> int",
        "A document is stored on arrival for ttl seconds. Count how many earlier documents of the same label are still stored at each arrival and return the sum. Expire documents before processing arrivals at their expiry time. Times are strictly increasing, ttl is positive, there are up to 200000 documents. Use one linear scan.",
        """        from collections import Counter, deque
        active = Counter()
        events = deque()
        result = 0
        for time, label in zip(times, labels):
            while events and events[0][0] <= time:
                _, old = events.popleft()
                active[old] -= 1
            result += active[label]
            events.append((time + ttl, label))
            active[label] += 1
        return result""",
    ),
    "switchboard": (
        "switchboard(self, events: list[int]) -> int",
        "There are three unlit bulbs numbered 0,1,2. Each entry toggles the indicated bulb. At time zero and after each event a camera records all three bulbs. Find the maximum time difference between two recordings differing only on bulb 2, or 0 if none. Use linear time.",
        """        first = {0: 0}
        mask = ans = 0
        for i, bulb in enumerate(events, 1):
            mask ^= 1 << bulb
            if mask ^ 4 in first:
                ans = max(ans, i - first[mask ^ 4])
            first.setdefault(mask, i)
        return ans""",
    ),
    "bundles": (
        "packagePrice(self, prices: list[int], quota: int) -> int",
        "A shop sells unlimited packages. A package of size i+1 costs prices[i] positive coins. Find the cheapest cost to purchase exactly quota items. There is at least one size, quota is from 0 to 10000, and there are at most 80 sizes.",
        """        dp = [0]
        for need in range(1, quota + 1):
            dp.append(min(dp[need - size] + price
                          for size, price in enumerate(prices[:need], 1)))
        return dp[quota]""",
    ),
}


def checks(key):
    rng = random.Random("skills-v1-" + key)
    for n in range(1, 17):
        if key == "shelves":
            widths = rng.choices(range(1, 18), k=n)
            k = rng.randint(1, n)
            best = min(
                max(sum(widths[i:j]) for i, j in itertools.pairwise((0, *cuts, n)))
                for cuts in itertools.combinations(range(1, n), k - 1)
            )
            yield f"{n} {k}\n" + " ".join(map(str, widths)) + "\n", best
        elif key == "shuttles":
            edges = [
                (i, j) for i in range(1, n + 1) for j in range(1, n + 1) if rng.random() < 0.16
            ]
            times = [n + 1] * (n + 1)
            times[1] = 0
            for _ in range(n):
                for i, j in edges:
                    times[j] = min(times[j], times[i] + 1)
            yield (
                f"{n} {len(edges)}\n" + "".join(f"{i} {j}\n" for i, j in edges),
                times[n] if times[n] < n else -1,
            )
        elif key == "carousel":
            k = 1 + n % 5
            goal = 0 if n % 2 == 0 else rng.randrange(k)
            yield [n, k, goal], sum(math.comb(n, i) for i in range(1, n + 1) if i % k == goal)
        elif key == "archive":
            times = sorted(rng.sample(range(2 * n), n))
            labels = rng.choices(range(3), k=n)
            ttl = rng.randint(1, n)
            yield (
                [times, labels, ttl],
                sum(
                    times[j] - times[i] < ttl and labels[i] == labels[j]
                    for i, j in itertools.combinations(range(n), 2)
                ),
            )
        elif key == "switchboard":
            events = rng.choices(range(3), k=n)
            spans = (events[i:j] for i, j in itertools.combinations(range(n + 1), 2))
            yield (
                [events],
                max(
                    (len(s) for s in spans if [s.count(i) % 2 for i in range(3)] == [0, 0, 1]),
                    default=0,
                ),
            )
        elif key == "bundles":
            prices = rng.choices(range(1, 25), k=rng.randint(1, 4))
            target = n - 1
            counts = itertools.product(*(range(1 + target // i) for i in range(1, len(prices) + 1)))
            yield (
                [prices, target],
                min(
                    sum(x * y for x, y in zip(c, prices))
                    for c in counts
                    if sum(i * v for i, v in enumerate(c, 1)) == target
                ),
            )
        else:
            raise ValueError(key)


def make(name):
    sig, desc, body = EXERCISES[name]
    q = dict(
        question_content=desc, starter_code="class Solution:\n    def " + sig + ":\n        pass"
    )
    code = "class Solution:\n    def " + sig + ":\n" + body
    if not sig:
        q["starter_code"] = ""
        code = body
    record = dict(
        source_id="direct-original-" + name,
        prompt=lcb.prompt(q) + "\nWrite only executable code, without comments or explanation.",
        completion="```python\n" + code + "\n```",
    )
    return q, record, code


def prepare(parent, out, selected, mix=None):
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate example")
    if mix and (not mix.isidentifier() or mix in EXERCISES):
        raise ValueError("Use a new mix identifier")
    api = runpy.run_path(str(Path(__file__).with_name("loop-followup.py")))
    p = api["source"](parent)
    enc = Encoder(Path(p["model"]))
    guard = Guard(lcb.load(p["bank"], entire=True))
    for _, description in REPAIRS.values():
        guard.protect(description)
    for name in NAMES + TRANSFER + DEPENDENCIES + tuple(PROBES):
        guard.methods.add(name.casefold())
        guard.protect(task(name)["question_content"])
    for path in list((out / "answers").glob("*.json")) + list(parent.glob("dev-*.json")):
        guard.protect(json.loads(path.read_text())["text"], answer=True)
    folder = out / "curriculum"
    verified = folder / "checks"
    verified.mkdir(parents=True, exist_ok=True)
    records = []
    for name in selected:
        q, row, code = make(name)
        guard.check(row, name)
        ex = enc.encode(row, "train")
        prefix = prompt_ids(p["model"], "deepseek", q)
        if ex.input_ids[: len(prefix)] != prefix or ex.seq_len > 512:
            raise ValueError("Template or length mismatch")
        tests = list(checks(name))
        method = EXERCISES[name][0].partition("(")[0]
        key = digest([row, tests, sha(Path(lcb.__file__))])
        path = verified / key
        if not path.exists():
            for args, expected in tests:
                got = lcb.run_case(code, method, api["raw"](args) if method else args)
                if got is None or got.strip() != str(expected):
                    raise ValueError(name)
            with path.open("x") as f:
                f.write(key)
        if path.read_text() != key:
            raise ValueError("Verification receipt changed")
        dest = folder / (name + ".jsonl")
        data = json.dumps(row) + "\n"
        if not dest.exists():
            with dest.open("x") as f:
                f.write(data)
        if dest.read_text() != data:
            raise ValueError("Training row changed")
        print(name, len(tests), ex.seq_len, flush=True)
        records.append(data)
    if mix:
        dest = folder / (mix + ".jsonl")
        if not dest.exists():
            with dest.open("x") as f:
                f.writelines(records)
        if dest.read_text() != "".join(records):
            raise ValueError("Existing mix differs")
        print("Prepared", dest, sha(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("rows", nargs="+", choices=EXERCISES)
    parser.add_argument("--mix")
    args = parser.parse_args()
    prepare(args.parent, args.out, args.rows, args.mix)
