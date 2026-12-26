"""Paired Python repairs. Keep all test outputs outside the generated program."""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import tempfile

from .livecodebench import run_case

# The two layouts differ only in the module boundary, imports and answer packaging.
PROJECTS = {
    "holds": (
        """The gateway processes a sequence of requests [request_id, operation, account, amount]. A first request consumes its ID even on failure. Repeating the exact request returns the original [status, available] without changing anything. Different arguments on an existing ID return ['conflict', null] and must not replace the receipt. Each account starts with 10, even if unseen. A 'hold' consumes available funds, a 'release' restores them. Amounts must be positive integers (not booleans), balances must stay between 0 and 10 inclusive. Refuse invalid amounts, unknown operations and out-of-bounds changes with status 'denied' and the unchanged available balance. A successful change yields 'ok' and the new balance. Identifiers and account names are arbitrary strings. Treat false, 0, true, and 1 as distinct for replay. Each run is independent and must use expected linear time.""",
        """class Wallet:
    def __init__(self):
        self.available = {}
    def change(self, account, operation, amount):
        balance = self.available.get(account,10)
        self.available[account] = balance - amount
        return ['ok',balance]
""",
        """def run(requests):
    wallet = Wallet()
    seen = set()
    result = []
    for key,op,account,amount in requests:
        if key not in seen:
            result.append(wallet.change(account,op,amount))
            seen.add(key)
    return result
""",
        "Wallet",
    ),
    "history": (
        """Implement an offline historical lookup service. The first argument contains updates [key, time, revision, value]. The second contains queries [key, time]. Each query sees all updates at or before its time for that key. The latest timestamp wins. On the same timestamp the highest revision wins. For exact ties use the last input occurrence. A null value is a tombstone, hiding all older values. Return one answer per query in input order. A live result is ['value', time, revision, value], a tombstone gives ['deleted', time, revision], and a missing record gives ['missing']. Times and revisions are signed integers of arbitrary size. Non-null values can be any JSON type including lists, empty objects, zero or false. Keys are strings. Updates and queries arrive in arbitrary order. Handle 200000 updates and 200000 queries in O((U+Q) log(U+Q)) time or better, without mutating inputs.""",
        """class Timeline:
    def __init__(self, updates):
        self.data = {}
        for key,t,r,v in updates:
            self.data.setdefault(key,{})[t] = v
    def at(self,key,t):
        return self.data[key].get(t)
""",
        """def run(updates,queries):
    index = Timeline(updates)
    queries.sort()
    return [index.at(k,t) or ['missing'] for k,t in queries]
""",
        "Timeline",
    ),
}


def question(project, split):
    spec, domain, service, cls = PROJECTS[project]
    if split:
        files = f"domain.py\n```python\n{domain}```\nservice.py\n```python\nfrom domain import {cls}\n{service}```"
        output = "Return exactly two fenced Python blocks containing complete replacements in order, domain.py then service.py. Use the shown absolute import in service.py."
    else:
        files = f"service.py\n```python\n{domain}\n{service}```"
        output = "Return exactly one fenced Python block containing the complete replacement for service.py."
    return f"Repair this Python 3.12 project. Keep the class, its public methods and run function signatures. Have run call the domain class's public operation for nonempty workloads. No I/O. {output}\n\n{spec}\n\n{files}"


def cases(project):
    rng = random.Random(1017)
    for i in range(12):
        if project == "holds":
            requests = [
                ["A", "hold", "x", 1],
                ["B", "release", "x", 1],
                ["A", "hold", "x", True],
                ["A", "hold", "x", 1],
                ["C", "release", "x", 1],
                ["D", "hold", "x", 10],
                ["C", "release", "x", 1],
            ]
            requests += [
                [
                    str(rng.randrange(12)),
                    rng.choice(["hold", "hold", "release", "bad"]),
                    rng.choice(["", "a", "b"]),
                    rng.choice([0, False, True, None, 1, -2, 4, 6, 10, 11]),
                ]
                for _ in range(45)
            ]
            requests += requests[::3]
            if not i:
                requests = []
            receipts = {}
            used = {}
            expected = []
            for key, op, account, a in requests:
                sig = json.dumps([op, account, a])
                if key not in receipts:
                    before = used.get(account, 0)
                    ok = type(a) is int and a > 0 and op in ("hold", "release")
                    after = before + (a if op == "hold" else -a) if ok else before
                    ok = ok and 0 <= after <= 10
                    used[account] = after if ok else before
                    receipts[key] = (sig, ["ok" if ok else "denied", 10 - used[account]])
                prev, res = receipts[key]
                expected.append(res if sig == prev else ["conflict", None])
            args = [requests]
        elif project == "history":
            updates = [
                ["k", 0, 8, False],
                ["k", 0, 7, 5],
                ["k", 4, 3, []],
                ["k", 4, 3, None],
                ["k", 10**30, -7, {}],
            ]
            updates += [
                [
                    rng.choice(["a", "b"]),
                    rng.randrange(-3, 5),
                    rng.randrange(-2, 3),
                    rng.choice([None, 0, False, [], {}, [4], ""]),
                ]
                for _ in range(60)
            ]
            queries = [
                [k, t]
                for k in ("a", "k", "b", "missing")
                for t in (-(10**35), -3, 0, 3, 4, 6, 10**31)
            ]
            rng.shuffle(queries)
            if i == 0:
                updates = []
            if i == 1:
                queries = []
            expected = []
            for k, t in queries:
                options = [
                    (u, r, j) for j, (name, u, r, v) in enumerate(updates) if name == k and u <= t
                ]
                if not options:
                    expected.append(["missing"])
                    continue
                u, r, j = max(options)
                value = updates[j][3]
                expected.append(["deleted", u, r] if value is None else ["value", u, r, value])
            args = [updates, queries]
        else:
            raise ValueError(project)
        yield json.dumps(args), expected


def program(project, blocks):
    # Module names are fixed. Distinguish syntax, contract, mutation, and unused-method violations.
    modules = list(zip(["domain", "service"][-len(blocks) :], blocks, strict=True))
    return f"""import sys, types, json
args=json.load(sys.stdin)
for name,src in {modules!r}:
    module=types.ModuleType(name)
    sys.modules[name]=module
    try:
        compiled=compile(src,name+'.py','exec')
    except SyntaxError:
        print("SYNTAX")
        raise SystemExit(0)
    exec(compiled,module.__dict__)
domain=sys.modules[{"domain" if len(blocks) == 2 else "service"!r}]
cls=getattr(domain,{PROJECTS[project][-1]!r},None)
operation={"change" if project == "holds" else "at"!r}
original=getattr(cls,operation,None) if cls is not None else None
run_fn=getattr(module,"run",None)
if cls is None or not callable(original) or not callable(run_fn):
    print("CONTRACT")
    raise SystemExit(0)
calls=[]
def trace(*a,**kw):
    calls.append(1)
    return original(*a,**kw)
setattr(cls,operation,trace)
before=json.dumps(args,sort_keys=True)
answer=run_fn(*args)
if before!=json.dumps(args,sort_keys=True):
    print("MUTATED")
    raise SystemExit(0)
if all(args) and not calls:
    print("UNUSED")
    raise SystemExit(0)
print(json.dumps(answer,sort_keys=True,allow_nan=False))
"""


def local_isolated_run_case(code: str, method: str | None, raw: str, *, timeout: float = 5.0) -> str | None:
    """Isolated local `python -I -S` runner for explicitly trusted/synthetic contract probe tests."""
    del method
    with tempfile.TemporaryDirectory(prefix="ls-probe-") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", code],
                input=raw,
                capture_output=True,
                text=True,
                cwd=tmpdir,
                env={"LC_ALL": "C.UTF-8"},
                timeout=timeout,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        if proc.returncode != 0:
            return None
        return proc.stdout


def grade(project, split, answer, *, runner=None):
    """Grade a single-file or split-module repair submission (`runner='local'` opts into isolated python -I -S)."""
    if answer["finish_reason"] != "stop":
        return {"grade": "unfinished"}
    blocks = re.findall(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", answer["text"], re.S | re.I)
    if len(blocks) != 1 + int(split):
        return {"grade": "format"}
    exec_case = local_isolated_run_case if runner == "local" else (runner or run_case)
    code = program(project, blocks)
    passed = 0
    ran = 0
    for raw, expected in cases(project):
        output = exec_case(code, None, raw)
        if output is None:
            continue
        tag = output.strip()
        if tag in {"UNUSED", "SYNTAX", "CONTRACT", "MUTATED"}:
            return {"grade": tag.lower()}
        ran += 1
        try:
            actual = json.loads(output)
            passed += json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        except (ValueError, RecursionError):
            pass
    return dict(
        grade="passed" if passed == 12 else ("runtime" if ran < 12 else "wrong"),
        passed_cases=passed,
        ran_cases=ran,
    )
