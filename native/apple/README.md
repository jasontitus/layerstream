# Apple gradient helpers

Use **MobileHelper** on an iPhone or iPad and **MacHelper** in the Mac menu bar. Both pull one leased task at a time from a trusted [native coordinator](../../docs/native-wire.md). Each can return an output-head gradient or the three gradients of a dense LoRA projection. The training process owns the optimizer and checkpoint. These clients do not run full training trials or automatically attach to an arbitrary running trainer. The coordinator needs an eligible task in its queue.

## Install

Use Xcode with the macOS 14 and iOS 17 SDKs or newer, plus XcodeGen. The app targets share the Swift sources directly, with no third-party code in the binary.

```sh
cd native/apple
xcodegen generate
open LayerStreamHelper.xcodeproj
```

Select **MacHelper** and **My Mac**, or **MobileHelper** and your connected iPhone or iPad. In Signing & Capabilities select your development team and change the bundle ID if needed. Build and run. MacHelper appears as a waveform in the menu bar. For a permanent signing change, edit `project.yml` before regenerating the project.

## Pair once per device

Start the native hub on the trusted coordinator with a TLS certificate whose hostname matches the HTTPS origin and whose issuer the device trusts. For example, replace the IP, hostname and file paths below with your own. Use the same workspace for the hub, pairing and job submission.

```sh
layerstream native-hub --workspace . --host 192.168.1.10 --port 8794 \
  --cert /path/to/fullchain.pem --key /path/to/key.pem
```

In another terminal issue a separate private credential per device.

```sh
layerstream native-pair ipad --workspace . --pool lan --kinds head lora \
  --url https://trainer.example.org:8794 --out ipad-private.json --qr
```

QR generation requires the coordinator's optional `qrcode` dependency. Omit `--qr` to use the JSON file alone. Keep the file and QR code private.

1. Use **Scan QR** on a supported iPhone or iPad, **Paste pairing** with the contents of the private JSON file, or fill in the URL, name and token manually. Confirm the coordinator address and worker name before starting.
2. Choose whether to save the token in this device’s Keychain. The app saves it after the first successful claim response. Use **Load saved token** to retrieve it after relaunch. Unchecking the option does not delete an existing credential. **Forget token** removes the credential for the current origin and worker name.
3. Select task types, working memory and cache size. The initial settings are 512 MiB of working memory and 2 GiB of disk cache. Under **Scheduling estimates**, enter your estimated speed relative to the coordinator, link throughput and round-trip latency. These estimates are manual. A separate local speed test is available below.
4. Tap **Start helping**. Check `layerstream native-status --workspace .` on the coordinator. The completed count changes after the coordinator acknowledges a result.
5. Select **Pause** before clearing cached inputs. To retire a device also revoke its credential with `layerstream native-revoke ipad --workspace .`.

Use a trusted network. Anyone with a paired credential can receive private training tensors. Both apps require HTTPS and reject redirects. They rely on the operating system’s trust store. The Safari helper and its pairing token use a separate service.

## Running unattended

- **iPhone and iPad** keep the foreground screen awake with a black background and minimal controls. They do not change system brightness. Screen lock, losing foreground activity or a memory warning pauses work. Cellular transfers are disabled. Allow local network access for a LAN hub.
- **Mac** keeps working with the menu closed and requests that idle system sleep be deferred. The display can sleep. Quit from the menu to stop.
- Both pause at serious or critical thermal pressure. Resume manually after cooling. Pause cancels transfers and stops at the next cancellation check, usually between matrix operations or vocabulary blocks. A dispatched GPU or CPU operation may finish first.
- A claim waits for up to ten seconds. An idle worker honors the hub’s retry delay and a successful task triggers an immediate next claim. A heartbeat renews the lease every 30 seconds. The hub can reclaim unfinished work after lease expiry, normally 120 seconds after the last renewal. Transient network failures use bounded reconnect delays. A stale result is discarded.

## Computation and limits

**Automatic** selects Metal Performance Shaders for larger matrix products and Accelerate for small products, with CPU fallback on Metal errors. **Metal** forces MPS. **Accelerate** uses CPU BLAS. Both use Float32 matrix products and Float64 accumulation between vocabulary tiles. Hardware and reduction order can affect the last digits. Keep coordinator verification enabled until you have checked the results on your own devices.

For a head task, inputs are already-decoded Float16 or Float32 vocabulary weights, Float32 hidden rows and UInt32 target IDs. Online softmax updates the running maximum, denominator and weighted sum of rows of the weight matrix. It computes summed cross entropy and the gradient with respect to the hidden rows without keeping the whole vocabulary matrix or all logits in memory. Increase the cache if the decoded head plus task inputs do not fit. A quantized pack's file size does not tell you the decoded head size.

For LoRA, the adapter is `scale × x A B`. From the incoming derivative the client computes `dB`, `dA` and the adapter contribution to `dx`. Scale is applied once. The client does not divide gradients by batch size.

The local limits are 8,192 rows, 131,072 input or output features, 1,048,576 vocabulary entries, rank 1,024, 16 GiB per input and 256 MiB per output. Smaller configured budgets take precedence. The app also limits advertised working memory to a third of physical memory, and on iOS leaves 128 MiB of the current process headroom unadvertised. Working memory is an estimate. Frameworks, transfers and the OS can use extra memory.

Cache entries are scoped by coordinator and token in the app's Caches directory. The client verifies sizes and SHA-256 on download and before the first reuse in a session. It checks size and modification time on subsequent reuse. Old entries are evicted as needed. Up to 2,048 cached hashes are advertised. A changed token starts a new cache scope. **Clear cached inputs** removes all scopes on that installation. Token revocation alone leaves local files intact. Large downloads interrupted before verification restart from the beginning.

The first weight transfer and reading a large head for each task may outweigh the compute saved. For example, 248,320 vocabulary rows of 2,048 Float32 weights occupy 2,034,237,440 bytes. Transferring them at 100 Mbps takes at least 163 seconds. Allow enough time for that transfer in the training timeout. Heartbeats extend a lease but cannot extend the trainer's time budget.

## Validation

`Package.swift` exposes the shared implementation for local tests. When the host is available, `swift test` in this directory exercises tiny analytical gradients, split vocabulary blocks in both precisions, malformed job limits, and Metal versus Accelerate where supported. For device verification, pair a test device with a dedicated workspace, submit small synthetic manifests through `native-submit`, and use `native-result --verify` before sending private work. Test pause and lease expiry on the same setup.

### Optional Mac benchmarks

Run only on an idle Mac. From the repository root, these commands measure separate parts of the worker path.

```sh
(cd native/apple && LAYERSTREAM_APPLE_BENCHMARK=1 swift test -c release -j 1 --filter LayerStreamBenchmarks/testProducts)
.venv/bin/python native/apple/Tests/bench_hub.py
```

Both fixtures use synthetic Float32 tensors with 160 rows and width 2,048. The LoRA projection has 2,048 outputs and rank 4. The sampled head has 8,192 vocabulary rows, much smaller than a full Qwen4 vocabulary.

- **APPLE_COMPUTE** reports per-engine median and p95 elapsed milliseconds and rows per second after one warm-up. It measures 21 LoRA backward passes and five head passes, including local weight reads for the head. It checks the warm-up and last result against a separate dense Float64 BLAS reference outside the timed intervals.
- **APPLE_TLS** uses the Python hub, the Swift worker and an isolated temporary cache. Pass `--backend metal` or `--backend accelerate` for one engine. Each engine handles two jobs of each kind, reusing adapter matrices or head weights on the second job with fresh per-row inputs. Timings start when the broker receives a claim and end when it records completion. This excludes the initial TLS handshake, queue preparation and the separate CPU verification pass. The fixture requires OpenSSL and permission to bind an ephemeral loopback port. A temporary CA is trusted only by that SwiftPM session for its exact loopback endpoint. The fixture installs no certificates and uses no existing credentials.

A worst tolerance ratio above one means verification failed. These local measurements cannot establish network latency, whole-run speedup or iPhone performance.

## Measure device speed

Open **Device speed → Run speed test** on an unpaired or paused worker. It uses synthetic inputs and the same gradient kernels as normal jobs. Let the app stay in the foreground. Compare the reported medians for the CPU and Metal on the operation you need. They exclude networking and do not change your scheduling estimates. The short test includes three rank-4 projections and an 8,192-row vocabulary. The opt-in extended test also stages one temporary FP16 head at a time with the full dimensions of Qwen4 and DeepSeek.

For reproducible developer tests, generate the Xcode project, choose your team, and use a paired, unlocked test phone with Developer Mode enabled. From the repository root set `TEAM` to your development team ID, `DEVICE` to the phone ID from `xcrun devicectl list devices`, and `LAN` to the Mac’s private IPv4 address.

```bash
(cd native/apple && xcodegen generate)
xcodebuild -project native/apple/LayerStreamHelper.xcodeproj -scheme MobileHelper \
  -configuration Release -destination 'generic/platform=iOS' \
  -derivedDataPath "$PWD/runs/iphone/DerivedData" DEVELOPMENT_TEAM="$TEAM" \
  'SWIFT_ACTIVE_COMPILATION_CONDITIONS=$(inherited) LAYERSTREAM_DEVICE_BENCH' build
xcrun devicectl device install app --device "$DEVICE" \
  runs/iphone/DerivedData/Build/Products/Release-iphoneos/MobileHelper.app
DEVICECTL_CHILD_LAYERSTREAM_SPEED_TEST=full xcrun devicectl device process launch \
  --device "$DEVICE" --terminate-existing org.layerstream.helper.mobile
# Wait for “Speed test complete” before copying.
xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier org.layerstream.helper.mobile --source Documents/speed.json \
  --destination runs/iphone/device-results.json
(cd native/apple && LAYERSTREAM_SPEED_TEST=full swift test -c release --filter DeviceThroughputTests)
.venv/bin/python native/apple/Tests/bench_hub.py --device "$DEVICE" --host "$LAN"
```

Allow Local Network on first use. If an iOS prompt pauses the worker, relaunch the Wi-Fi test after granting permission. Leave the app visible, and leave the pairing form blank. The Wi-Fi harness launches the app with a temporary test credential, a dedicated cache and a test-only trust anchor scoped to the server and port. It uses a private LAN address and an ephemeral port. It leaves the system trust store and Keychain unchanged. A normal Xcode build omits the special launch handling and test trust code. Reinstall a normal build after testing.

For an end-to-end test with an existing Qwen4 practice run, use the command below. It sends the decoded FP32 head, supervised hidden rows and target token IDs to the selected phone. Only run it with a device you trust. It keeps the rest of the model on the Mac. The first trial checks results against local gradients. Omit `--verified-only` to run the same updates again with local verification disabled, once you trust the worker.

```bash
.venv/bin/python scripts/bench-native-head.py --device "$DEVICE" --host "$LAN" \
  --template runs/question-bank-distance --steps 4 --verified-only
```
