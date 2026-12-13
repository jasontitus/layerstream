"""Test Studio's native queue, recorded evaluations and Lab in a disposable workspace.

Requires a local Playwright install on Node's module path and Google Chrome.
No user browser profile, model, trial, or persistent service is used.
"""

import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

from layerstream.native_hub import Broker
from layerstream.server import StudioHTTPServer

UI = """
const { chromium }=require("playwright");
const assert=require("node:assert/strict");
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true});
try{
  const page=await browser.newPage({viewport:{width:1350,height:890}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.setDefaultTimeout(12000);
  // Reliably exercise navigation while the asynchronous hardware probe is pending.
  let release;
  const gate = new Promise(resolve=>{release=resolve});
  await page.route('**/api/hardware', async route=>{await gate; await route.continue()});
  await page.goto(process.argv[1],{waitUntil:'domcontentloaded'});
  await page.locator('[data-page=Cluster]').click();
  await page.locator('#nvWorkers').getByText('No native devices',{exact:false}).waitFor();
  await page.locator('#nvJoin summary').click();
  await page.fill('#nvUrl','https://worker.example:8794');
  await page.fill('#nvName','device1');
  await page.selectOption('#nvPool','wan');
  assert.equal(await page.inputValue('#nvKinds'),'trial');
  await page.fill('#nvModels','qwen4');
  await page.click('#nvPair');
  await page.locator('#nvSecret').waitFor();
  const pair=JSON.parse(await page.inputValue('#nvToken'));
  assert.equal(pair.name,'device1');
  assert.equal(pair.token.length,43);
  await page.click('#nvHide');
  assert.equal(await page.inputValue('#nvToken'),'');
  await page.locator('#nvJoin summary').click();
  await page.getByText('Send a trial or evaluation',{exact:true}).click();
  await page.selectOption('#nvTask','eval');
  assert.equal(await page.isVisible('#nvRank'),false);
  await page.selectOption('#nvTask','train');
  assert.equal(await page.isVisible('#nvRank'),true);
  await page.locator('[data-native=inspect]').first().click();
  await page.locator('#nvClose').click();
  await page.locator('[data-native=cancel]').first().click();
  await page.click('#accept');
  await page.locator('#nvJobs').getByText('cancelled',{exact:true}).waitFor();
  release();
  await page.locator('#run option').nth(1).waitFor({state:'attached'});
  assert.equal(await page.isVisible('#cluster'),true);
  await page.locator('[data-native=revoke]').click();
  await page.click('#accept');
  await page.locator('#nvWorkers').getByText('No native devices',{exact:false}).waitFor();
  // A pairing response arriving after closing the panel must stay secret.
  let returnPair;
  const pending = new Promise(resolve=>{returnPair=resolve});
  await page.route('**/api/native_service/pair',async route=>{await pending;await route.continue()});
  await page.locator('#nvJoin summary').click();
  await page.fill('#nvName','device2');
  await page.click('#nvPair');
  await page.locator('#nvJoin summary').click();
  returnPair();
  await page.locator('[data-native=revoke]').waitFor();
  await page.locator('#nvJoin summary').click();
  assert.equal(await page.inputValue('#nvToken'),'');
  assert.equal(await page.isVisible('#nvSecret'),false);
  await page.locator('[data-native=revoke]').click();
  await page.click('#accept');
  await page.locator('#nvWorkers').getByText('No native devices',{exact:false}).waitFor();
  await page.locator('[data-page=Training]').click();
  await page.locator('input[name=native_workspace]').waitFor({state:'attached'});
  assert.equal(await page.inputValue('input[name=native_workspace]'),'');
  await page.locator('[data-page=Lab]').click();
  await page.locator('#labRuns input').nth(1).waitFor();
  await page.click('#labCompareBtn');
  await page.locator('#labScores').getByText('Lost match',{exact:true}).waitFor();
  await page.check('[data-protect=a]');
  await page.click('#labCompareBtn');
  await page.locator('#labScores').getByText(/Lost protected/).waitFor();
  await page.click('[data-pane=Playground]');
  await page.getByText('Grade the answers',{exact:true}).click();
  await page.selectOption('#labRule','number');
  assert.equal(await page.isVisible('#labTolerance'),true);
  await page.selectOption('#labRule','exact');
  assert.equal(await page.isVisible('#labTolerance'),false);
  await page.locator('[data-page=Evaluations]').click();
  await page.selectOption('#run',{label:'improved'});
  await page.locator('#questionScores').getByText(/2 exact matches out of 2/).waitFor();
  await page.selectOption('#bankStep','1');
  await page.locator('#questionScores').getByText(/1 exact matches out of 2/).waitFor();
  await page.selectOption('#bankStep','');
  await page.selectOption('#compareRun',{label:'regression'});
  await page.locator('#questionScores').getByText(/1 added · 1 removed/).waitFor();
  await page.locator('#questionScores').getByText('New match',{exact:true}).waitFor();
  await page.selectOption('#engine','llamacpp');
  assert.equal(await page.isVisible('#runnerPrompts'),true);
  await page.selectOption('#engine','builtin');
  assert.equal(await page.isVisible('#runnerPrompts'),false);
  assert.equal(await page.inputValue('#evaluate [name=generate]'),'answers');
  await page.selectOption('#generate','0');
  await page.locator('#results').getByText('Frozen one',{exact:true}).waitFor();
  await page.locator('#results').getByText('Trained one',{exact:true}).waitFor();
  await page.locator('#results').getByText('Next',{exact:true}).click();
  await page.locator('#results').getByText('Trained four',{exact:true}).waitFor();
  const answers=page.locator('#history .answer-pair');
  assert.equal(await answers.count(),3);
  assert.equal(await answers.first().getByText('Answer <one>',{exact:true}).isVisible(),true);
  assert.equal(await answers.first().getByText('Tuned one',{exact:true}).isVisible(),true);
  assert.equal(await answers.first().getByText('Expected one',{exact:true}).isVisible(),false);
  await answers.first().getByText('Reference answer').click();
  assert.equal(await answers.first().getByText('Expected one',{exact:true}).isVisible(),true);
  await page.locator('#history').getByText('Next',{exact:true}).click();
  await page.locator('#history').getByText('Tuned four',{exact:true}).waitFor();
  await page.locator('#history').getByText('Token limit reached',{exact:true}).waitFor();
  assert.equal(await page.locator('#history table').count(),0);
  await page.locator('#history').getByText('Generation cache',{exact:true}).click();
  await page.locator('#history').getByText('Histories reused',{exact:true}).waitFor();
  await page.setViewportSize({width:390,height:844});
  const columns=answers.first().locator('.fields > div');
  assert.ok((await columns.first().boundingBox()).y < (await columns.last().boundingBox()).y);
  await page.setViewportSize({width:1350,height:890});
  assert.equal((await columns.first().boundingBox()).y,(await columns.last().boundingBox()).y);
  async function submit(){
    const response=page.waitForResponse(r=>r.url().endsWith('/api/eval'));
    await page.click('#score');
    assert.equal((await response).status(),202);
  }
  await submit();
  await page.selectOption('#generate','both');
  await page.selectOption('[name=scope]','first');
  await page.fill('#evaluate [name=count]','4');
  await page.fill('#evaluate [name=tokens]','128');
  await submit();
  await page.selectOption('[name=scope]','-1');
  await page.selectOption('#generate','answers');
  await page.getByText(/trailing empty <think>/).waitFor();
  await submit();
  await page.locator('#history').getByText('Generating answers',{exact:true}).waitFor();
  await page.locator('#history').getByText('2 / 8',{exact:true}).waitFor();
  assert.equal(await page.isDisabled('#score'),true);
  // Synthetic experiments verify payloads and rendered variants without launching training.
  const previews=[];
  await page.route('**/api/datasets',route=>route.fulfill({json:[
    {objective:'sft',version:'abcdef1234',name:'Sample',counts:{train:8},notes:''},
  ]}));
  await page.route('**/api/experiments/*',route=>{
    const action=route.request().url().split('/').at(-1);
    if(action==='list')return route.fulfill({json:[{id:'sample',created:20,template:'sample',count:2}]});
    if(action==='report')return route.fulfill({json:{
      id:'sample',template:'sample',questions:2,steps:4,comparisons:[],
      trials:['Original','Changed'].map(label=>({
        label,rank:4,rate:0.0001,seed:42,attempts:[],state:'completed',evaluated:4,step:4,nll:1,
        answers:['A','B'].map(q=>({prompt:'Question '+q,base_output:'Base '+q,
          adapter_output:label+' <'+q+'>',adapter_truncated:q==='B' && label==='Changed'})),
      })),
    }});
    if(action==='preview'){
      previews.push(route.request().postDataJSON());
      return route.fulfill({json:{count:2,steps:4,questions:2,cached:10,needed:10,bytes:4096,draws:[],signature:'test'}});
    }
    return route.abort();
  });
  await page.locator('[data-page=Experiments]').click();
  await page.locator('#xp-generate').waitFor();
  assert.equal(await page.isChecked('#xp-generate'),false);
  await page.getByText('Preview experiment',{exact:true}).click();
  await page.locator('#xp-launch').waitFor();
  assert.ok(!previews[0].generate_bank);
  await page.check('#xp-generate');
  assert.equal(await page.inputValue('#xp-answer-tokens'),'16');
  assert.equal(await page.isVisible('#xp-launch'),false);
  await page.fill('#xp-answer-tokens','32');
  await page.getByText('Preview experiment',{exact:true}).click();
  await page.locator('#xp-launch').waitFor();
  assert.equal(previews[1].generate_bank,true);
  assert.equal(previews[1].answer_tokens,32);
  await page.selectOption('#xp-answer-index','1');
  for(const text of ['Base B','Original <B>','Changed <B>','Token limit reached'])
    await page.locator('#xp-answer-view').getByText(text,{exact:true}).waitFor();
  await page.locator('[data-page=Cluster]').click();
  await page.selectOption('#nvRun',{label:'improved'});
  await page.selectOption('#nvTask','eval');
  await page.fill('#nvAlias','qwen4');
  assert.equal(await page.innerText('#nvSend'),'Review evaluation');
  await page.click('#nvSend');
  assert.equal(await page.innerText('#accept'),'Queue evaluation');
  await page.locator('#promptBody').getByText(/private validation rows/).waitFor();
  await page.click('#cancel');
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({browser:browser.version(),pair:true,revoke:true,inspect:true,cancel:true,
    startup_navigation:true,late_credential_hidden:true,lab_rules:true,question_bank:true,evaluation_review:true,
    generated_answers:true,saved_answers:true,generation_progress:true,mobile_layout:true,experiment_answers:true,js_errors:errors}));
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
"""


def recorded_run(root, name):
    """Two runs share validation questions, with one changed training row."""
    run = root / "runs" / name
    run.mkdir(parents=True)
    improved = name == "improved"
    config = dict(
        model="example",
        backend="mlx",
        objective="sft",
        steps=2,
        data="train.jsonl",
        output_dir=str(run),
    )
    rows = [dict(id=k, prompt="Question " + k, answer=k, overlap=False) for k in ("a", "b")]
    bank = dict(id="shared", train_count=2, train_ids=["one", name], rows=rows)
    status = dict(state="completed", step=2, updated_at=20, plan=dict(model_type="qwen4_moe_text"))
    for filename, obj in (("run_config", config), ("status", status), ("questions", bank)):
        (run / (filename + ".json")).write_text(json.dumps(obj))
    with (run / "events.jsonl").open("w") as events:
        for step in range(3):
            questions = [
                dict(nll=0.5, exact=improved or step < 2),
                dict(nll=1.5 - 0.25 * step, exact=step == 2),
            ]
            event = dict(ts=10 + step, event="validation", step=step, questions=questions)
            print(json.dumps(event), file=events)
    if improved:
        job = run / "evaluations" / "001"
        job.mkdir(parents=True)
        spec = dict(engine="builtin", generate=-1, answers_only=True)
        saved = dict(id=job.name, state="completed", request=spec, created=20)
        (job / "status.json").write_text(json.dumps(saved))
        scores = {}
        for label in ("base", "final"):
            comparisons = [
                dict(
                    prompt="Prompt " + item,
                    expected="Expected " + item,
                    output=f"Answer <{item}>" if label == "base" else "Tuned " + item,
                    truncated=item == "four" and label == "final",
                )
                for item in ("one", "two", "three", "four")
            ]
            scores[label] = dict(comparisons=comparisons)
        stats = dict(
            questions=4, prefix_passes=5, hits=6, misses=7, answer_hits=1, bytes_written=1234
        )
        report = dict(dataset="Synthetic", rows=4, dropped=0, scores=scores, generation=stats)
        (job / "report.json").write_text(json.dumps(report))
        recorded = dict(
            base=dict(nll=1),
            adapter=dict(nll=0.8),
            generation=stats,
            num_evaluated=4,
            comparisons=[
                dict(
                    prompt="Prompt " + item,
                    base_output="Frozen " + item,
                    adapter_output="Trained " + item,
                )
                for item in ("one", "two", "three", "four")
            ],
        )
        (run / "eval_report.json").write_text(json.dumps(dict(builtin=recorded)))


def main():
    with tempfile.TemporaryDirectory(prefix="native-ui-") as tmp:
        for name in ("improved", "regression"):
            recorded_run(Path(tmp), name)
        broker = Broker(tmp)
        broker.submit(
            kind="head",
            model="example",
            spec=dict(rows=1, width=1, vocab=2, dtype="f16", scale=1),
            inputs=dict(weight=bytes(4), targets=bytes(4), x=bytes(4)),
        )
        with StudioHTTPServer(("127.0.0.1", 0), workspace_dir=Path(tmp)) as server:
            requests = []

            def capture(run, request):
                requests.append((request["generate"], request["tokens"], request["answers_only"]))
                if request["answers_only"]:
                    job = run / "evaluations" / "002"
                    job.mkdir()
                    saved = dict(
                        id=job.name,
                        state="running",
                        request=request,
                        created=22,
                        pid=os.getpid(),
                        done=2,
                        total=8,
                        phase="Generating answers",
                    )
                    (job / "status.json").write_text(json.dumps(saved))
                return dict(id="002")

            server.supervisor.evaluate = capture
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = "http://127.0.0.1:" + str(server.server_port)
                raw = subprocess.check_output(["node", "-e", UI, url], text=True, timeout=60)
                result = json.loads(raw)
                assert requests == [(0, 16, False), (4, 128, False), (-1, 128, True)]
                assert not broker.status()["workers"] and [
                    job["state"] for job in broker.status()["jobs"]
                ] == ["cancelled"]
                print(json.dumps(result))
            finally:
                server.shutdown()
                thread.join(timeout=5)


if __name__ == "__main__":
    main()
