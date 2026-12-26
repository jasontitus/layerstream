# Learning from deployment feedback

A deployment can report whether an answer passed a check and how long the response took. A local reviewer can turn a failed response into a correction, preference pair or regression question. Feedback never starts a training run.

## Start the collector

The collector is a separate, opt-in process. Use the same workspace as Studio and a new private token file outside the workspace.

```sh
layerstream collect-feedback --workspace . --token-file "$HOME/.layerstream-feedback-token"
```

The service creates the token file if absent. It requires an owner-only file. Keep the token on a trusted application server and send it as a bearer credential. Use a separate token for each LayerStream service. Stop the collector and replace the file to rotate the credential, then restart.

The default listener is `127.0.0.1:8793`. For a private network specify `--host`, `--cert` and `--key` together, using a certificate trusted by the sender. Keep Studio local. The collector accepts writes only. It provides no event search, training controls or review access. Use a firewall and rate limits appropriate to the deployment. Treat all reports as untrusted input, even from authenticated clients.

## Report a rating

Send one JSON object per request to `POST /v1/feedback`. For example, this local Python snippet submits one rating without text.

```python
import json
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

token = (Path.home() / ".layerstream-feedback-token").read_text().strip()
rating = {
    "deployment": "support-v3",
    "event_id": uuid.uuid4().hex,
    "passed": False,
    "latency_ms": 842,
}
request = Request(
    "http://127.0.0.1:8793/v1/feedback",
    data=json.dumps(rating).encode(),
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
)
with urlopen(request, timeout=10) as response:
    print(json.load(response))
```

Choose a stable public deployment label, up to 64 letters, digits, periods, underscores or hyphens, starting with a letter or digit. Generate an opaque event ID of up to 128 letters, digits, underscores or hyphens. Reuse the ID for retries. The collector deduplicates by deployment and event ID while that event is retained. Use no customer identifiers. Send a Boolean rating and elapsed milliseconds from 0 through 86,400,000. Keep the rating rule and latency definition consistent. Send successful and failed ratings to estimate a pass rate.

## Share a failure for review

Only send material cleared for reuse. To accept text, start the collector with `--allow-text`. For an explicitly authorized failure only, add all three fields shown here before sending the request.

```python
rating.update(
    share_for_training=True,
    prompt="Which month follows April?",
    response="December",
)
```

Each text field allows up to 8,000 characters. The question must be nonempty. The entire JSON payload must fit in 64 KiB. The collector rejects unknown fields, text on a passing event, text without affirmative permission and text when collection is disabled. A successful submission returns a JSON `status` value.

| Status | Meaning |
| --- | --- |
| `metric` | Rating and latency recorded |
| `pending` | Failed pair available for local review |
| `redacted` | Both text fields discarded, rating and latency retained |
| `duplicate` | Existing event left unchanged |

Patterns for emails, phone numbers, common credentials and some identifiers trigger removal of both text fields. They can miss private information. Remove sensitive material at the source before transmitting it. No raw event ID, IP address or bearer token is saved in the feedback database.

## Review and measure changes

Open **Lab → Feedback → Production feedback**. The table compares the latest group of ratings for each deployment with the preceding equal-sized group. With 200 or more events each group has 100 ratings. With fewer events each gets half the available ratings rounded down. An isolated rating has no comparison. P95 uses the nearest rank of the reported response times. A rise in latency or fall in pass rate can also reflect different traffic, selection bias or changes to how ratings were collected.

1. Choose a pending failure in Studio (or run `layerstream feedback --workspace . list` and `layerstream feedback open <ID>` from the CLI). Studio offers the oldest 100 first. Dismiss irrelevant or sensitive material.
2. Enter a reviewer name and corrected answer (`layerstream feedback review <ID> --kind sft|dpo|regression|dismiss --reviewer NAME --answer "..."`). Choose a training correction for supervised tuning, a preference pair to teach the model which answer is better, or a regression question for validation. Preference pairs retain the failed response as the rejected answer.
3. Save to **Reviewed collections**, then export the collection (`layerstream feedback export --kind sft|dpo|regression`) and import its JSONL path in **Data**. Combine it with existing examples, check the splits and save a new version. Compare the resulting run on the same question bank.
4. Lab checks the original question against known held-out questions across saved datasets, runs, Auto-tune plans and experiments on save and export, stripping chat template wrappers and normalizing words, case and whitespace. Independently check for deep paraphrases and leaked answers before training.

The local SQLite database is under `runs/.production/`. Retention covers the most recent 10,000 events across deployments, including pending failures. Events older than 30 days are removed on the next database access. Reviewing or dismissing removes both text fields from the intake row. Approved Lab records, exports, dataset versions and backups have separate lifetimes. Protect the workspace and backups accordingly.
