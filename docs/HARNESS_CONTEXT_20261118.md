# Harness context synchronization — 2026-11-18

Synchronized the three existing local Qwenox model entries across DeepSeek Harness,
OpenCode, Hermes, ZCode, WorkBuddy AI, Octop and GitHub Copilot. Existing model IDs,
provider identities, API URL, API keys and output budgets were retained.

| Model | Context before | Context after | Client entries modified |
| --- | ---: | ---: | ---: |
| `qwen3.8-27b-hgn` | 8192 | 262144 (256K) | 7 |
| `qwen3.8-flash-next` | 393216 | 393216 (384K) | 0; all 7 already current |
| `qwen3.8-flash-next-gguf` | 262144 | 393216 (384K) | 7 |

The deployed launcher's existing preview/apply/verify routes performed the work.
Synchronization requests did not enable `sync_api_key`. A preflight allowed only
context, input-limit and matching display-name changes; any output-budget or
credential change would have stopped the operation.

## Preserved budgets and verification

For clients with separate input/output budgets, input plus output equals the new
total context. In WorkBuddy, Octop and Copilot the resulting budgets are:

| Model | Input limit | Preserved output budget | Total |
| --- | ---: | ---: | ---: |
| 27B HGN | 260096 | 2048 | 262144 |
| Flash HGN | 376832 | 16384 | 393216 |
| Flash GGUF | 391168 | 2048 | 393216 |

DeepSeek, OpenCode and ZCode retain their existing 2048-token output budgets for
27B/GGUF and 32768-token output budgets for Flash HGN. Hermes has no separately
declared output budget in these model entries; its other generation settings
were preserved by full semantic comparison.

- Full JSON/YAML semantic comparison and scoped SQLite row comparison confirmed
  only expected capacity/display fields changed. SQLite integrity checks passed.
- Saved client authentication headers, including Copilot's system-stored
  credential, were compared before/after in memory and were identical. Secrets
  were not written to request/response reports or exported from the system store.
- All 21 client/model configurations now produce a `current` preview with no
  remaining changes.
- All 21 combinations passed authenticated model discovery and a short generated
  Chat Completions reply using saved client credentials. This checks real API
  connectivity, not complete GUI Agent sessions in each Harness. Already-open
  clients should reload their configuration or restart before relying on the new
  context limits.
- The three saved deployment profiles and original selected Flash HGN configuration
  were restored byte-for-byte after temporary model switching. Runtime/helper/DLL,
  request-history and token-cache hashes matched the initial snapshot. Test process
  environment disabled persistent cache/history writes; no runtime setting was
  retained from testing. The original launcher/model stopped state was restored.
- No long-context test was run. Context metadata and short-request success do not
  establish quality or performance near the configured limit.

## Rollback and evidence

Master backup:
`C:/Users/Jerry/llama.cpp/Qwenox/backups/harness-context-20261118T065503Z/`.
It contains all seven pre-sync client snapshots (SQLite online backups), runtime
configuration snapshots, a receipt and `rollback.ps1`.

Two scoped native-sync backups contain the actual modified fields:

- 27B: `backups/harness-sync-20261118T065507Z-88950ab2/`
- GGUF: `backups/harness-sync-20261118T065512Z-f345e5a9/`

All 14 client backup checksums were verified. After closing the relevant clients,
run the master `rollback.ps1` to restore both batches in reverse order, or use
`-Client opencode` (etc.) to restore one client. The script uses the deployed
helper's field-scoped restore and does not overwrite entire live databases.
Its PowerShell syntax was checked; production rollback was not executed.

Detailed receipt: `C:/Users/Jerry/llama.cpp/Qwenox/harness-context-20261118.json`.
Local script/logs: `build/harness-context-20261118/` (ignored).
