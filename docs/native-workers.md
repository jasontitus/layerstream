# Native workers for cached training

**Start with independent trials.** Run the same held-out questions against several training sets or adapter choices, one trial per desktop. Devices can leave without interrupting another worker's optimizer. A nearby phone or tablet can also help compute part of an update. This second mode waits for the device and is experimental.

| Worker | Accepted work | Execution |
|---|---|---|
| [Mac menu bar helper](../native/apple/README.md) | Output-head loss and hidden gradients, dense LoRA gradients | Metal Performance Shaders or Accelerate |
| [iPhone and iPad app](../native/apple/README.md) | Same two operations while the app stays foregrounded | Metal or Accelerate with cache and thermal limits |
| [Apple Silicon desktop worker](../native/desktop/README.md) | Both operations, complete cached trials and final-adapter evaluations | MLX |
| [Windows or Linux desktop worker](../native/desktop/README.md) | Both operations, complete cached trials and final-adapter evaluations | PyTorch with CUDA on supported hardware |
| Desktop CPU | Both tensor operations and numerical reference checks | NumPy |
| [Browser worker](network-workers.md#join-from-a-browser) | Small 64-column LoRA gradient tile | JavaScript or WebGPU, separate protocol |

The Mac menu bar helper and the full MLX worker are separate programs. For a spare Mac with enough memory, run the full worker. The coordinator currently uses the POSIX LayerStream CLI. Workers initiate connections. They need no shared folder, incoming port, or Studio credentials.

## Using an 8 GB M1 mini

Start with a short independent Qwen4 trial or a cached reference-answer evaluation. Use one final layer (boundary 39), rank 4, batch 1, and sequences up to 80 tokens. Use the desktop MLX worker for these jobs. The menu bar app handles individual gradient operations only. Full answer generation still requires a complete inference model.

* Allow 10–15 GiB of free SSD for a small Qwen4 worker. The local STQ pack needs 3.54 GiB for its layer-39 weights and metadata, or 3.92 GiB with layer 38 too. A 1,000-example BF16 boundary cache at 80 tokens per example adds roughly 1.22 GiB before working copies. The full pack can remain on the producer.
* Use the pairing flow below. With local metadata and permission to receive weights, use `--backend mlx --memory-gb 5 --disk-gb 8 --model qwen4=/path/to/metadata --receive-model qwen4`. Request 5 GiB for the job. The worker needs at least that much available before claiming it. On an Apple Silicon machine with at least 8 GiB physical RAM, a 5 GiB available budget leaves 1 GiB for host buffers and caps MLX at 4 GiB. The quota covers cached downloads, so leave additional disk space for scratch. If the machine is busy, limit it to gradient tasks or data preparation.
* Tested in a separate MLX process on a 64 GiB M2 Max using the above limits. The first evaluation downloaded 3,785,085,035 bytes including the candidate and cached inputs. Repeating it downloaded no inputs. Training needed another 2,410,942 bytes. Two four-update trials returned identical 427,598-byte adapters with no further input downloads on the repeat. A physical M1 was not timed. Use `scripts/bench-native-trial.py --run runs/NAME --steps 4 --memory-gb 5 --disk-gb 8 --include-weights` with a recent short, cached layer-39 run.
* For DeepSeek, the separate [MLX ring and state handoff](deepseek-livecodebench.md) need 4.56 GiB of layer-39 files including globals and tokenizer metadata on each consumer. At 512 positions the BF16 state and auxiliary tensors occupy about 21.64 MiB per example, or 21.1 GiB per 1,000 examples before copies. Do not budget for just the model files. This is a separate training path from the desktop job queue. The optimized short-row path was tested on a physical 8 GB M1 mini. With prompt expert skipping and small expert chunks it peaked at 2.99 GiB of MLX allocations and 3.43 GiB of process memory for two short solo workloads without persistent expert caching. Longer rows and other configurations need a new fit check. See the [device plan](cluster-plan.md).

## Start a session

1. Run the coordinator from the same workspace as Studio. Provide an HTTPS certificate trusted by the devices. The sample address is a placeholder for a reachable coordinator. Use a private network or VPN between sites. Only expose the worker service to the trusted devices. Keep Studio on loopback.

```sh
layerstream native-hub --host trainer.local --port 8794 --cert cert.pem --key key.pem
```

2. Start Studio from the same directory and open **Cluster → Native workers → Pair a device**. Enter the HTTPS service URL, a unique name, the connection type and allowed tasks. Whole trials require an explicit model alias such as `qwen4`. Select **Internet** for a remote machine. The bucket controls job eligibility and does not determine physical location. A remote pairing defaults to whole trials. The `qrcode` Python package enables QR display, for example `uv run --with qrcode layerstream ui`. Paste the pairing JSON in the Apple app or use the CLI below.

```sh
layerstream native-pair lab-mac --pool wan --models qwen4 --kinds trial \
  --url https://trainer.example:8794 --out "$HOME/lab-mac.pair.json"
```

3. Install LayerStream on the worker. Transfer the pairing file privately, outside the repo. On Unix it must belong to the worker's user and have mode 600. Or run `pair --name lab-mac --url https://trainer.example:8794` and enter the token at the prompt. The Windows launcher supports the same arguments.

```sh
python -m layerstream.native_worker pair --pair-file "$HOME/lab-mac.pair.json"
python -m layerstream.native_worker run --backend mlx --memory-gb 24 --disk-gb 20 \
  --model qwen4=/path/to/exact-pack --rate 0.6 --mbps 100 --rtt-ms 60
```

Use `--backend cuda` on compatible Linux or Windows GPUs. Choose a model supported by that backend. The Sushi Qwen4 STQ loader currently requires MLX. A CUDA worker can still process generic tensor jobs for that trainer. Allow enough *available* RAM and device memory for the requested budget. Start with smaller budgets on busy hosts. The quota applies to persistent inputs. Allow extra space for temporary training files and checkpoints.

4. Open **Send a trial or evaluation**. Pick a completed run with a retained cache, the worker's model alias and backend. Choose a pool. Leave worker name blank for automatic assignment. Change rank, update count or target projections for a fresh trial, or select **Score final adapter** to send only the validation bank, its states and final adapter. Review the disclosure before submitting. View each result in the queue.

```sh
layerstream native-trial runs/example --model qwen4 --backend mlx --memory-gb 24 \
  --pool wan --steps 4 --lora-rank 4 --targets q_proj,v_proj
layerstream native-trial runs/example --model qwen4 --backend mlx --memory-gb 24 \
  --pool wan --evaluate-only
layerstream native-status
layerstream native-result JOB_ID --out ./artifacts/trial-1
```

Trial output includes a PEFT-layout safetensors adapter, config and question report. Evaluate-only output contains the base and tuned token loss, exact-match flags and adapter checksum. A model's native runner may require a different adapter format. Review remote results independently. They are never promoted or loaded automatically.

## What moves over the network

The model alias maps to an existing local checkpoint on each worker. **Use the same revision and tokenizer everywhere.** To provision missing weights, place trusted config, tokenizer and safetensors index files on the worker. Enable `--receive-model qwen4` there and `--include-weights` on the submission. Both sides must agree. The worker derives the suffix, final norm and head filenames from the trusted index. A shard can contain unrelated tensors. Check the model license before sharing. For stronger identity checks, preinstall the local digest list described in the [desktop guide](../native/desktop/README.md).

The broker snapshots each input under its SHA-256 digest. Desktop clients resume interrupted downloads and reuse content across jobs within a pairing. Changing a few examples creates a new manifest and JSONL, plus the missing cache rows. Trials start a fresh process and optimizer. Cached files avoid download cost but the worker still has to set up the backend. The desktop tensor runtime stays warm for nearby jobs for about 60 idle seconds by default. Use `--keep-tensors 0` to disable reuse.

**When is a remote computer useful?** For one queued job, estimate seconds as `missing_bytes × 8 / downlink + result_bytes × 8 / uplink + requests × RTT + setup + compute`. Rates are in bits per second. Count requests for separate files. A one-hour session with one initial transfer of 3.9 GiB plus 300.53 MiB costs at least six minutes at 100 Mbps. A worker running at half the coordinator's speed could then add roughly 27 coordinator-minutes of work with a full queue, before startup, validation, responses and idle time. If the connection only uploads at 10 Mbps, sending those inputs takes almost the entire hour. Stage them in advance or send them from a faster network. These are arithmetic scenarios.

After staging, a 217,088-parameter FP32 adapter is about 0.83 MiB before headers. Returning one after a trial is inexpensive compared with moving gradients repeatedly during each step. Use remote capacity for sweeps and scoring, especially while local training continues. For a single experiment waiting on every answer, the slowest required response still determines completion time.

## Scheduling and failure handling

* Workers advertise available memory, disk, cache quota and contents, implementation, enabled operations, checkpoint aliases and optional transfer grants. Manual speed, bandwidth and latency estimates guide placement. Use a conservative estimate of the slower link direction. The scheduler prefers an idle eligible worker with a lower estimated completion time, then lets other capable workers claim queued work after four seconds.
* A lease lasts 120 seconds and active workers renew it. Abandoned leases are requeued up to three total attempts. Failed computations return an error. Cancellation or revocation rejects further access through that lease. A running worker may take time to notice. An incompatible job can wait indefinitely for an eligible worker.
* Each job has its own owner and output directory. The broker accepts only required input downloads and declared outputs for active leases. No shell, model path or arbitrary job definition is accepted from remote clients. Existing Stage/Cluster shared-filesystem workers remain separate.
* Pause or stop on the device. Use `layerstream native-cancel JOB_ID` or `layerstream native-revoke NAME` at the coordinator. Revocation cannot erase downloaded files. To replace a token, revoke the old one before pairing again.
* The private `.layerstream-native/` directory includes training examples, weights, activations, adapter factors, gradients and results. They are sensitive and stored as plaintext. Use encrypted storage and protect both ends. Export needed results before removing them. With workers, submitters and training stopped, preview cleanup with `layerstream native-prune --hours 24`. Add `--apply` to remove eligible records and unreferenced blobs. Clear worker caches separately.

For measured timing, memory, traffic and reproducibility see [Qwen4 worker validation](native-validation.md).

## Limits on trials

Use local JSONL files under the coordinator workspace and ordinary cached LoRA SFT, with a fixed boundary and a matching two-dimensional cache per example. The current trial profile accepts up to 128 training examples, 32 validation examples, 128 updates, rank 1–64 and 4096 tokens per example. A fresh trial starts from the base with one example per update. Its seed, rank, alpha and target list can be changed. Rank changes preserve alpha/rank by default. The available layer interval comes from the template boundary and frozen tail. Changing the boundary requires a compatible cache. The seven desktop projection names are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`. Supported sites depend on the model implementation. The external DeepSeek engine, arbitrary routed expert training, DPO, loop training and full suffix updates are outside this profile.

## Split part of an update across local devices

Enable the service and pair LAN workers with `--kinds head` or `--kinds lora`. In **Training** set a native workspace and model alias, or add the following options to a compatible training command. A blank workspace disables sharing. Copied templates and adaptive experiments disable sharing by default.

```sh
# MLX · frozen output projection, supervised cross entropy and dHidden
layerstream train --config experiment.json --backend mlx --native-workspace . \
  --native-model qwen4 --native-target head --native-rows 32 --native-timeout 300

# Torch · one selected dense adapter backward call, row-sharded
layerstream train --config experiment.json --backend torch --native-workspace . \
  --native-model llama --native-target model.layers.19.self_attn.q_proj --native-rows 128
```

* MLX sends a decoded FP32 projection once, then supervised states and target IDs per job. The Qwen4 projection alone is 1.89 GiB. On 100 Mbps the ideal first transfer takes about 163 seconds, so the default 300-second deadline leaves room for setup. For slower links increase the deadline or pre-stage. A warm four-token call with width 2048 exchanges roughly 64 KiB of tensor data. The trainer applies the returned gradients to the same suffix forward pass that produced those states. By default it checks each gradient and the mean loss against the original local head. STQ SFT uses FP32 logits for this calculation on both paths. Nonlinear or softcapped heads need a dedicated implementation.
* Torch sends the selected adapter's factors, input states and upstream gradients. It sums factor gradients across microbatches and joins hidden gradients in row order. Use a complete site to pin one layer, a suffix such as `q_proj` to rotate matching layers, or blank to rotate all eligible dense sites. The base path and optimizer stay local.
* Both integrations require explicit backend selection and LoRA SFT without dropout, warm starts or browser tiles. Late or invalid contributions abort the step before the optimizer updates. Local verification repeats arithmetic. `--native-trust-results` skips independent gradient checks and should be reserved for validated workers. Neither mode has a guaranteed speed advantage. They distribute one operation, not whole-model data parallel training.

For separate tensor jobs, use `layerstream native-submit manifest.json --pool lan` with `kind`, `model`, `spec` and an `inputs` map of filenames relative to the manifest. Use `native-result JOB_ID --verify` for an independent CPU check. See the [protocol and layouts](native-wire.md).
