"""Original method tasks. Compute targets with small-instance exhaustive solvers."""

import itertools
import json
import random

TASKS = [
    (
        "relayExpenses(self, load, roads)",
        "The n sites 0 through n-1 form a tree. Each roads entry [a,b,d] gives a two-way link of length d. For each site as hub return the sum of all loads times their respective distances to that hub, in site order. load[i] is demand at i. Up to 200000 sites, nonnegative integer demands and lengths.",
        """        n = len(load)
        g = [[] for _ in load]
        for a,b,w in roads:
            g[a].append((b,w))
            g[b].append((a,w))
        order = [0]
        parent = [-1]*n
        cost = [0]*n
        weight = load[:]
        for u in order:
            for v,w in g[u]:
                if v != parent[u]:
                    parent[v] = u
                    cost[v] = w
                    order.append(v)
        ans = [0]*n
        for v in reversed(order[1:]):
            ans[0] += cost[v]*weight[v]
            weight[parent[v]] += weight[v]
        for v in order[1:]:
            ans[v] = ans[parent[v]] + cost[v]*(weight[0]-2*weight[v])
        return ans""",
    ),
    (
        "peakShipment(self, profit, lo, hi)",
        "Return [best, start, end] for one contiguous shipment of between lo and hi items, inclusive, maximizing the sum of profit. Profits may be negative. Use zero-based half-open endpoints, breaking ties by smallest start then smallest end. 1 <= lo <= hi <= len(profit) <= 300000.",
        """        from collections import deque
        from itertools import accumulate
        sums = list(accumulate(profit, initial=0))
        q = deque()
        best = None
        for r in range(lo,len(sums)):
            i = r-lo
            while q and sums[q[-1]] > sums[i]:
                q.pop()
            q.append(i)
            while q[0] < r-hi:
                q.popleft()
            l = q[0]
            item = (sums[r]-sums[l], -l, -r)
            if best is None or item > best:
                best = item
        score,i,j = best
        return [score,-i,-j]""",
    ),
    (
        "firstInconsistency(self, n, hints)",
        "There are n unknown bits indexed from 0. Each hint [u,v,p] says their XOR at u and v equals p. Return the one-based index of the first hint that makes the prefix inconsistent or -1 if none. Self hints and duplicates are allowed. Up to 200000 bits and hints.",
        """        parent = list(range(n))
        size = [1]*n
        delta = [0]*n
        def find(u):
            if parent[u] != u:
                root,x = find(parent[u])
                delta[u] ^= x
                parent[u] = root
            return parent[u],delta[u]
        for i,(u,v,p) in enumerate(hints,1):
            a,x = find(u)
            b,y = find(v)
            link = x^y^p
            if a == b:
                if link:
                    return i
                continue
            if size[a] < size[b]:
                a,b = b,a
            parent[b] = a
            delta[b] = link
            size[a] += size[b]
        return -1""",
    ),
    (
        "dockSchedule(self, price)",
        "Assign n different ships to n distinct berths, one each. price[i][j] is an integer fee, with -1 denoting a forbidden pairing. Return [minimum total fee, number of assignments with that fee] or [-1,0] if impossible. Fees otherwise range from 0 to 1000. 1 <= n <= 17.",
        """        n = len(price)
        limit = 1<<n
        best = [float('inf')]*limit
        ways = [0]*limit
        best[0],ways[0] = 0,1
        for mask in range(limit-1):
            if not ways[mask]:
                continue
            for j,c in enumerate(price[mask.bit_count()]):
                if c < 0 or (mask>>j)&1:
                    continue
                nxt = mask | (1<<j)
                val = best[mask]+c
                if val < best[nxt]:
                    best[nxt],ways[nxt] = val,ways[mask]
                elif val == best[nxt]:
                    ways[nxt] += ways[mask]
        return [best[-1],ways[-1]] if ways[-1] else [-1,0]""",
    ),
    (
        "fuseOnce(self, masses)",
        "A belt has n positive integer masses in fixed order. Fuse adjacent pairs into their sum until one mass remains. Each fusion costs the new mass squared. You must waive the cost of exactly one fusion. Return the smallest total cost. 2 <= n <= 120.",
        """        from itertools import accumulate
        ps = list(accumulate(masses, initial=0))
        n = len(masses)
        paid = [[0]*n for _ in masses]
        free = [[float('inf')]*n for _ in masses]
        for gap in range(1,n):
            for l in range(n-gap):
                r = l+gap
                cost = (ps[r+1]-ps[l])**2
                paid[l][r] = float('inf')
                for k in range(l,r):
                    a,b = paid[l][k],paid[k+1][r]
                    paid[l][r] = min(paid[l][r],a+b+cost)
                    free[l][r] = min(free[l][r],a+b,
                        free[l][k]+b+cost,a+free[k+1][r]+cost)
        return free[0][-1]""",
    ),
    (
        "safeDispatch(self, n, links, deadline)",
        "A directed link [a,b,time,risk] takes positive integer time. A route's risk is its highest edge risk. Find the smallest possible risk from 0 to n-1 in at most deadline time, or -1 if unreachable. Nonnegative integer risks, n between 2 and 50000, up to 100000 links.",
        """        import heapq
        adj = [[] for _ in range(n)]
        for a,b,t,r in links:
            adj[a].append((b,t,r))
        def feasible(cap):
            q = [(0,0)]
            best = [deadline+1]*n
            best[0] = 0
            while q:
                d,u = heapq.heappop(q)
                if best[u] != d:
                    continue
                if u == n-1:
                    return True
                for v,t,r in adj[u]:
                    if r <= cap and d+t < best[v]:
                        best[v] = d+t
                        heapq.heappush(q,(d+t,v))
            return False
        levels = sorted({e[3] for e in links})
        l,r = 0,len(levels)
        while l < r:
            m = (l+r)//2
            if feasible(levels[m]):
                r = m
            else:
                l = m+1
        return levels[l] if l < len(levels) else -1""",
    ),
    (
        "parityCatalog(self, labels)",
        "For a string of up to 200000 lower-case letters a through j, count nonempty contiguous intervals whose letters could be rearranged into a palindrome. Count different positions separately.",
        """        seen = {0:1}
        state = total = 0
        for c in labels:
            state ^= 1 << (ord(c)-97)
            total += seen.get(state,0)
            for k in range(10):
                total += seen.get(state^(1<<k),0)
            seen[state] = seen.get(state,0)+1
        return total""",
    ),
    (
        "nightShifts(self, rates, count)",
        "Choose exactly count entries on a circular list of 3 to 10000 signed shift rates. No neighbors can both be chosen, including the first and last. Return maximum total. 1 <= count <= min(50,len(rates)//2).",
        """        def path(a):
            prev = [0]+[float('-inf')]*count
            old = prev
            for x in a:
                old,prev = prev,[0]+[max(prev[j],old[j-1]+x) for j in range(1,count+1)]
            return prev[count]
        return max(path(rates[1:]),path(rates[:-1]))""",
    ),
]


def sample(i, t):
    rng = random.Random(i * 500 + t)
    pick = rng.randint
    n = pick(3, 7)
    if i == 0:
        load = [pick(0, 5) for _ in range(n)]
        edges = [[j, pick(0, j - 1), pick(0, 5)] for j in range(1, n)]

        def cost(u, p, d):
            return load[u] * d + sum(
                cost(v, u, d + w)
                for a, b, w in edges
                for v in [a ^ b ^ u]
                if u in (a, b) and v != p
            )

        return [load, edges], [cost(u, -1, 0) for u in range(n)]
    if i == 1:
        a = [pick(-4, 4) for _ in range(n)] if t else [0] * n
        low = pick(1, n)
        h = pick(low, n)
        return [a, low, h], min(
            (
                [sum(a[j:k]), j, k]
                for j, k in itertools.combinations(range(n + 1), 2)
                if low <= k - j <= h
            ),
            key=lambda x: (-x[0], *x[1:]),
        )
    if i == 2:
        hints = [[pick(0, n - 1), pick(0, n - 1), pick(0, 1)] for _ in range(pick(1, n * 3))]
        options = list(range(1 << n))
        for j, (a, b, p) in enumerate(hints, 1):
            options = [x for x in options if ((x >> a) ^ (x >> b)) & 1 == p]
            if not options:
                return [n, hints], j
        return [n, hints], -1
    if i == 3:
        prices = [[pick(-1, 2) if t else 1 for _ in range(n)] for _ in range(n)]
        if t == 1:
            prices[0] = [-1] * n
        totals = [
            sum(values)
            for perm in itertools.permutations(range(n))
            if -1 not in (values := [prices[j][k] for j, k in enumerate(perm)])
        ]
        return [prices], [min(totals), totals.count(min(totals))] if totals else [-1, 0]
    if i == 4:
        a = [pick(1, 6) for _ in range(n)]

        def fuse(seq, total, largest):
            if len(seq) == 1:
                return total - largest
            return min(
                fuse(seq[:j] + [s] + seq[j + 2 :], total + s * s, max(largest, s * s))
                for j in range(len(seq) - 1)
                for s in [sum(seq[j : j + 2])]
            )

        return [a], fuse(a, 0, 0)
    if i == 5:
        edges = [
            [a, b, pick(1, 8), pick(0, 7)]
            for a, b in itertools.permutations(range(n), 2)
            if pick(0, 1)
        ]
        budget = pick(1, 16)

        def routes(u, seen, time, risk):
            if u == n - 1:
                yield risk
                return
            for a, b, d, r in edges:
                if u == a and b not in seen and time + d <= budget:
                    yield from routes(b, seen | {b}, time + d, max(risk, r))

        return [n, edges, budget], min(routes(0, {0}, 0, 0), default=-1)
    if i == 6:
        s = "".join(rng.choices("abcj", k=n))
        return [s], sum(
            sum(s[j:k].count(c) % 2 for c in set(s)) <= 1
            for j, k in itertools.combinations(range(n + 1), 2)
        )
    if i == 7:
        a = [pick(-6, 4) for _ in range(n)]
        k = pick(1, n // 2)
        return [a, k], max(
            sum(a[j] for j in group)
            for group in itertools.combinations(range(n), k)
            if all((j + 1) % n not in group for j in group)
        )
    raise ValueError(i)


def methods():
    for i, (signature, task, body) in enumerate(TASKS):
        name = signature.split("(")[0]
        stub = f"class Solution:\n    def {signature}:"
        code = stub + "\n" + body
        row = dict(
            source_id="original-method-" + name,
            prompt=f"Solve in Python 3. Implement this method in class Solution and return one fenced Python block.\n\n{task}\n\n```python\n{stub}\n```",
            completion=f"```python\n{code}\n```",
        )
        tests = []
        for t in range(12):
            args, result = sample(i, t)
            tests.append(("\n".join(map(json.dumps, args)), json.dumps(result)))
        yield row, code, name, tests, i >= 6
