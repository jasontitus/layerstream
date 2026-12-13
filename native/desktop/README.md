# Desktop contributor

Use a private account and an isolated Python 3.11+ environment on Windows, Linux or an Apple Silicon Mac. From the repository root, activate a virtual environment with LayerStream installed. The Windows and Linux CUDA backends require a compatible PyTorch CUDA build. The CPU backend handles projection and output head work. Trial replay requires MLX or CUDA.

## Pair once

Enroll the worker on a trusted coordinator first. Use its exact assigned name. Enter the private token at the prompt, outside the shell history.

```sh
python -m layerstream.native_worker pair --url https://trainer.example:8794 --name workshop
python -m layerstream.native_worker run --backend auto --memory-gb 4 --disk-gb 8
```

A private JSON file containing `url`, `name`, and `token` can be imported with `pair --pair-file PATH`. Avoid shared directories and remove the original pairing file after import. POSIX requires owner-only permissions. Windows protects the saved credential with per-user DPAPI. The saved profile defaults to `~/.layerstream/desktop`. Supply `--home PATH` before the subcommand to use a different private profile. Re-pair after revocation. Use `run --ca PATH` for a private CA. Unencrypted HTTP is limited to a 127.0.0.1 tunnel endpoint. No redirects or inbound worker listeners are used.

## Choose what to share

A default worker accepts only head and LoRA tensor jobs. Trial replay requires a model alias explicitly mapped to a local pack. Match the coordinator's alias, checkpoint and tokenizer. Here is a sample Apple Silicon configuration. Adjust the path and budgets to the local machine.

```sh
python -m layerstream.native_worker run --backend mlx --memory-gb 16 --disk-gb 24 --threads 2 --model qwen4="$HOME/.sushi/models/Qwen4-35B-A3B-Sushi-STQ-4bpw"
```

To permit receiving suffix and output weight shards for this alias, add `--receive-model qwen4`. Keep trusted copies of `config.json`, `model.safetensors.index.json`, and `tokenizer.json` or `tokenizer-compat/tokenizer.json` in the mapped local directory. These files must match the coordinator byte for byte. The worker derives the permitted shard filenames from its own index. Each download is verified against the sender's SHA-256. For independent verification, put a trusted `layerstream-sha256.json` object mapping every required shard filename to its lowercase SHA-256 in that directory. Hard links on the private worker filesystem are required for staged weights. The local model directory is never modified. A whole shard can include additional tensors, including prefix layers.

Trials run one at a time in fresh processes. Memory limits bound advertised capacity and the trial's planner target. The worker also monitors child resident memory, including mapped pages, and sets the CUDA allocator or available MLX limit. A check can lag a sudden allocation. Keep OS headroom. The disk budget covers retained input blobs, including validation and training data. Keep additional free space for transient checkpoints, exports and backend files. `--max-steps`, `--max-seq`, `--max-seconds` and `--threads` limit accepted tasks and process resources. Rate, bandwidth and latency estimates are manual inputs via `--rate`, `--mbps`, and `--rtt-ms`. There is no speed test.

The cache is plaintext and private to the pairing. A re-pair creates another namespace. To remove cached data, stop the worker and remove that pairing's local blob directory. The coordinator keeps its own copies. Use trusted machines and encrypted storage. Revoke a lost device at the coordinator.

## Launch

`LayerStream.cmd` on Windows and `LayerStream.command` on macOS or Linux use the repository's virtual environment when available. They accept the same arguments as the module. With no arguments they start a paired, tensor-only worker. For an optional tray icon, install `pystray` and `Pillow` in that environment and add `run --tray`. The tray lets you pause, resume or quit after the current job. Otherwise stop with Ctrl+C. `--once` polls once and exits after any assigned work. To start automatically, add a shortcut to the paired launcher to your desktop's login items or startup applications. No login entries are installed automatically.
