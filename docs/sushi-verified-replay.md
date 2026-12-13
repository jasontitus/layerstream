# Verified greedy replay for DeepSeek V4.1 Flash 1017

Use this local experiment when the only changed weights are LoRA factors on layer 39 of the 40-layer Sushi STQ 1.75 bpw pack, revision 2. The verifier never accepts an old answer by similarity. Sushi computes every output ID, including the stop ID, with the requested adapter and its reserved-token mask.

## Current Sushi branch

Use the [verified-replay branch on the Sushi fork](https://github.com/jasontitus/sushi/tree/codex/layerstream-verified-replay). Commit [3a62bc59](https://github.com/jasontitus/sushi/commit/3a62bc597ce15fdbc6ca4bdac56e7a284e1e5c43) ports the implementation to upstream 81f6adee. Build that branch using its ReleaseFast instructions. Use the resulting `zig-out/bin/sushi` as the binary in the examples below. The replay worker requires a streamed pack, no DSpark, no loop and no KV offload. It permits at most 3,072 recorded predictions across eight slots. Choose a smaller bank if the combined limit would be exceeded.

On a 64 GiB M2 Max, a 24 GiB engine budget was enough for a smoke test using two slots and a trained final-layer adapter. Verification matched fresh token IDs and stopping behavior for 8→12 and 40→44 token extensions, including fallback beyond a 32-token checkpoint. The original longer pilot below used the older build. Repeat the [branch test](https://github.com/jasontitus/sushi/blob/codex/layerstream-verified-replay/tests/dsv41/test_replay.py) before relying on a different engine or pack.

## Historical patch and pilot reproduction

The [patch](../patches/sushi-dsv41-verified-replay.patch) targets the existing DeepSeek LoRA fork in the sibling directory. The current fork already contains the port. Apply the following patch only to the legacy fork. To reproduce in another checkout of that fork with its MLX libraries staged, run these commands from the LayerStream root. Apply the patch once.

```sh
sushi=../sushi-dsv41-lora-up2
(cd "$sushi" && git apply --check ../layerstream/patches/sushi-dsv41-verified-replay.patch &&
 git apply ../layerstream/patches/sushi-dsv41-verified-replay.patch &&
 .zig-toolchain/zig build -Doptimize=ReleaseFast -Dcpu=apple_m1 --prefix zig-out-bank)
```

Prepare the [pinned question bank and adapter](deepseek-livecodebench.md). Use a new report path per run. This command also performs an independent full-model decode for each comparison, so it takes longer than a warm verification.

```sh
export PYTHONPATH="$PWD/src:$PWD/../mlx-stq-trainer/src"
.venv/bin/python scripts/bench-sushi-replay.py \
  --binary ../sushi-dsv41-lora-up2/zig-out-bank/bin/sushi \
  --model models/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
  --indices 0 14 7 12 4 15 2 --code-first --plain-indices 0 --plain-limit 64 \
  --tokens 192 --budget 28 --runs runs/ds41-lcb-single \
  --out runs/replay-comparison.jsonl
```

Supply multiple run directories after `--runs` to measure several edits against one recorded path per question. With `--record-first-adapter`, the first run provides the proposal. Otherwise the base model does. The script checks dataset separation, adapter identity, completion length, every token ID and the stopping condition. A mismatch fails the command. Keep the JSONL private. It includes prompts, answers, local paths and the exact IDs.

The seeded questions have an assistant opening Python fence appended to the prompt to encourage code immediately. The marker is displayed in the response but excluded from timing token counts. A length-capped answer is only a verified fragment. This benchmark measures generation equivalence. Use separate sandboxed grading for correctness.

## Using the warm session

The local worker runs inside Sushi's inference thread after model loading. It uses the serving loader, the native STQ layer and head functions, and the masked greedy sampler. It uses serial expert routing for both verification and its fresh reference. It rejects lossy expert substitution, DSpark and adapters touching earlier layers. The protocol is local stdin/stdout, launched with `SUSHI_DSV41_REPLAY_STDIN=1` and the flags in the [benchmark driver](../scripts/bench-sushi-replay.py). Keep the shell environment variable scoped to that subprocess. No HTTP replay endpoint is installed. Keep external callers away from the raw protocol as it accepts a local adapter directory.

For the LLM-driven data loop, see the [agent workflow](agent-data-loop.md). Each request has an optional integer `slot` (0–7, default 0). A new recording replaces only that slot. The sum of retained steps in other slots plus the requested new limit must fit 3,072 steps.

After a JSON ready message, send newline-delimited JSON objects. Each carries `prompt` as the complete array of chat token IDs, `limit` as the maximum number of decoding steps including stop, and `mode`. To use LoRA supply `adapter` and the hexadecimal `sha256` of its safetensors file. Omit both for the base model. Use the same tokenizer, template and model throughout. Close stdin to end the session.

| Mode | Work |
|---|---|
| `record` | Generate with the full model and replace the selected in-memory path. |
| `verify` | Check the current adapter against that path. Continue with the full model on a miss or if the caller extends the limit. |
| `fresh` | Reset state and generate without reading the recorded path. |

Each reply gives `ids`, `stop`, `accepted`, `fallback`, `rebuilt` and elapsed `ns`. The returned IDs include the stop token when present. The driver measures wall time through the complete reply. A fast interactive client can call verify alone after recording. Keep fresh checks as controls when changing kernels, precision, model revision, devices or budgets.

The frozen cache contains the input streams of layer 39, attention picks from the earlier indexer, shared compressed rows from layer 20 and a frozen checkpoint every 32 steps. Layer 39 always rebuilds its own window. After a miss the old path stops being valid. Sushi restores the preceding frozen checkpoint with the current adapter's window and checks up to 31 intervening steps before continuing. A disagreement during reconstruction aborts the session.

Limits are 2,048 prompt tokens, 1,536 generated steps and 3,072 combined. The bank retains up to eight questions and processes requests serially. Closing the worker releases all answer checkpoints. Prompt state and weights still require the full local pack. This does not add arbitrary continuations to a suffix-only worker. Tuning earlier layers requires moving the cache boundary and checking all shared attention dependencies again.

## Pilot results

On an M2 Max with 64 GB and the 28 GiB SSD budget, the light Python adapter matched fresh generation on all seven questions. Rechecking took 19.14 s versus 276.93 s fresh after a 279.64 s initial recording. Three answers stopped naturally and four were capped. Two additional 64-step stress comparisons with a stronger code-first adapter both changed the first token and still matched fresh decoding in 29.45 s combined versus 46.50 s. The prompt checkpoint accounted for the remaining opportunity on those immediate misses. These are sums over individual warm requests, with one measurement per case.

The trainer's dense BF16 projection changed four winners in 304 positions when fed the same native head inputs. At two earlier base discrepancies, substituting the native hidden inputs alone restored the expected tokens. Keep both the frozen computation and the output head consistent. A separate budget probe found differences in hidden states as early as the first generated position. Do not combine results from different engine settings as a single tuning comparison.
