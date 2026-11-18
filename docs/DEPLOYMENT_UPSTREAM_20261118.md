# Validated API deployment — 2026-11-18

Follow-up: the client context differences recorded below were subsequently
resolved by the separately authorized
[Harness context synchronization](HARNESS_CONTEXT_20261118.md), preserving keys
and output budgets.

Installed the API built and tested from `07c6bec860e18394239c2cc45ec86618ec119155`
into `C:/Users/Jerry/llama.cpp/Qwenox/build/gdec-api-win.exe`.
Its SHA-256 is
`3cd2dae0b7dec251396ac7e5143ac020ea1732aae6ad5a94425dd65add0a3b6f`.
The existing `build/qwenox-win.exe` symbolic link still resolves to this file.
This delivers the [selected upstream Responses fixes](UPSTREAM_PRIORITY_20261118.md).

Only the API executable was replaced. The validated benchmark remains a development
artifact; this deployment did not previously contain a benchmark executable.
The inference engine, launcher, native supervisor, Harness helper, memory probe,
GPU DLLs, model weights and seven Harness configurations were preserved.

## Backup and rollback

Backup:
`C:/Users/Jerry/llama.cpp/Qwenox/backups/upstream-api-20261118T062956Z/`.

It contains the old API, configuration snapshots, `manifest.json`, and
`ROLLBACK.txt`. To roll back the program, stop the model and exit the launcher,
then restore the backed-up `build/gdec-api-win.exe` to the same deployment path.
The alias does not need replacement. Configuration restoration is not required
for an ordinary program rollback.

## Deployed validation

All three saved profiles were selected through the deployed launcher's configuration
route and started through its normal native supervisor. Actual running executable
paths and deployed HIP/rocBLAS/hipBLASLt DLL paths were verified.

| Saved profile | Request context | Concurrency | Actual KV pool | Prefill chunk | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Flash HGN · 384K | 393216 | 2 | 786432 | 8192 | Passed |
| Flash GGUF · UD-IQ4_XS · 256K | 393216 | 2 | 786432 | 8192 | Passed |
| 27B HGN · 256K | 262144 | 2 | 524288 | 512 | Passed |

The GGUF profile's existing name still says 256K; its saved value was already
384K before this update. The 27B profile already used automatic 512K total KV.
Neither was renamed or retuned during deployment.

For each model:

- Seven Harness adapters used their saved credentials for authenticated model
  discovery and short Chat Completions: DeepSeek Harness, OpenCode, Hermes,
  ZCode, WorkBuddy AI, Octop and GitHub Copilot. All 21 client/model combinations
  passed. These are real API requests using saved configuration, not complete
  GUI Agent sessions inside each application.
- The deployed launcher conversation proxy returned `QWENOX_DEPLOY_OK`.
  Request history, memory resources, request-override reads and metrics remained
  accessible.
- A streamed Responses arithmetic request returned `42`, a reasoning output
  item, reasoning delta events and positive reasoning-token usage, with the
  expected completed terminal event. Missing-key requests were rejected with 401.
- Startup, stop and port release passed. Only short prompts were used; large
  configured capacities are not evidence of long-context quality or throughput.

To protect persisted history and prompt caches, the short-request validation
launcher temporarily disabled token/history/SSD-cache writes and RAM checkpoints
in its own environment. All three separate startup checks also passed with the
original cache settings (GGUF 40.0 s, 27B 31.0 s, Flash HGN 34.8 s). These are
single observed startup times, not benchmark results. The final launcher
inspection used its normal environment.

## Preserved state and existing client capacity differences

`service.conf`, its pre-existing `.bak`, model profiles and request overrides
were restored byte-for-byte after exercising profile switching. Protected
executable, DLL, request-history and token-cache hashes and the client configuration
fingerprints matched the pre-update snapshot after both validation phases.

Existing client context settings differ from two launcher profiles:

| Model | Context recorded in the Harness configurations | Saved launcher context |
| --- | ---: | ---: |
| Flash HGN | 384K | 384K |
| Flash GGUF | 256K | 384K |
| 27B HGN | 8K | 256K |

These differences predate the deployment. They do not prevent the verified short
requests but can limit what a client sends. They were not synchronized because
this deployment explicitly preserves existing configuration. API keys and model
IDs were not changed.

The original selected model is Flash HGN · 384K. The initial state was launcher
and model stopped; verification restores that state. No long-context tests ran.

Detailed receipt:
`C:/Users/Jerry/llama.cpp/Qwenox/deployment-upstream-api-20261118.json`.
Local validation scripts/logs:
`C:/Users/Jerry/Projects/Qwenox/build/deploy-upstream-20261118/`.
