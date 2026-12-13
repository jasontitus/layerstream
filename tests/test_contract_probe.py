import os

import pytest

from layerstream.contract_probe import PROJECTS, cases, grade, question

REFERENCES = {
    "holds": (
        """class Wallet:
    def __init__(self):
        self.b = {}
    def change(self,account,operation,amount):
        b=self.b.get(account,10)
        if type(amount)==int and amount>0 and operation in ('hold','release'):
            new=b+(-amount if operation=='hold' else amount)
            if 0<=new<=10:
                self.b[account]=new
                return ['ok',new]
        return ['denied',b]
""",
        """def run(requests):
    db={}
    w=Wallet()
    out=[]
    for k,op,acct,x in requests:
        signature=op,acct,type(x),x
        if k not in db:
            db[k]=(signature,w.change(acct,op,x))
        s,v=db[k]
        out.append(v if signature==s else ['conflict',None])
    return out
""",
    ),
    "history": (
        """class Timeline:
    def __init__(self,updates):
        self.data={}
        for k,t,r,x in updates:
            rec=self.data.setdefault(k,{})
            if t not in rec or rec[t][0]<=r:
                rec[t]=r,x
        self.keys={k:sorted(v) for k,v in self.data.items()}
    def at(self,key,t):
        import bisect
        times=self.keys.get(key,[])
        i=bisect.bisect_right(times,t)
        if not i:
            return ['missing']
        u=times[i-1]
        r,v=self.data[key][u]
        return ['deleted',u,r] if v is None else ['value',u,r,v]
""",
        """def run(updates,queries):
    index=Timeline(updates)
    return [index.at(*q) for q in queries]
""",
    ),
}


def test_layout_and_finish_required():
    for name in PROJECTS:
        assert "domain.py" in question(name, True)
        assert "domain.py" not in question(name, False)
        assert len(list(cases(name))) == 12
        assert grade(name, True, dict(finish_reason="length", text=""))["grade"] == "unfinished"
        assert grade(name, False, dict(finish_reason="stop", text=""))["grade"] == "format"


@pytest.mark.skipif(not os.getenv("LAYERSTREAM_DOCKER_TEST"), reason="needs local Docker")
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("project", ["holds", "history"])
def test_reference(project, split):
    a, b = REFERENCES[project]
    cls = PROJECTS[project][-1]
    blocks = [a, f"from domain import {cls}\n" + b] if split else [a + b]
    text = "\n".join(f"```python\n{s}\n```" for s in blocks)
    result = grade(project, split, dict(finish_reason="stop", text=text))
    assert result["grade"] == "passed", result


@pytest.mark.skipif(not os.getenv("LAYERSTREAM_DOCKER_TEST"), reason="needs local Docker")
def test_submission_globals_cannot_overwrite_grader_method():
    from layerstream.livecodebench import run_case

    assert run_case("method = 'a'\nprint(1)", None, "") == "1\n"
    assert (
        run_case(
            "method = raw = json = None\nclass Solution:\n    def f(self,x):return x+1", "f", "4"
        )
        == "5\n"
    )
