# Upstream selection — 2026-11-18

Subsequent authorized deployment is documented in
[DEPLOYMENT_UPSTREAM_20261118.md](DEPLOYMENT_UPSTREAM_20261118.md).
The source-selection boundary below describes the earlier integration request.

Reviewed official range:
[`4cb0312..b8a4059`](https://github.com/IIIIIllllIIIIIlllll/Qwenox/compare/4cb03125fda8e601dba4030cdb95310f9cc63da6...b8a405908b1819600d70ffe056054215773db9af),
25 commits. `git fetch origin --prune` obtained the changes, and a subsequent
`git ls-remote origin refs/heads/main` confirmed the same tip,
`b8a405908b1819600d70ffe056054215773db9af` (`v0.1.3`).

Maintained starting point: `30e91a5165da5f0e50765b76a4c3286ba834f78d`, branch
`codex/qwen38-27b`. This is a selective source backport, not a fast-forward,
release, push, or installed-runtime update.

## Selected changes

| Official commit | Maintained result |
| --- | --- |
| [`0e5826a`](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/0e5826a7ae6fa4c2717abad0c46c2eee9fa71406) | Responses reasoning output and SSE events, cached/reasoning usage details, custom-tool history replay, protocol-specific streamed failure terminal |
| [`74837f6`](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/74837f642529a51e8b18e8101bc23eb1c23407e8) | Bounded hex formatting and a larger temporary buffer avoid GCC's format-truncation diagnostic; string representation is unchanged |
| [`97aa927`](https://github.com/IIIIIllllIIIIIlllll/Qwenox/commit/97aa9271b7a7b1cbc7eb3a259796aaf5178c666b) | Compile benchmark tokenizer as a host object on Windows/Linux, then link it into the HIP executable; remove the direct `.cpp` include from the HIP translation unit |

### Responses contract and retained local behavior

- Reasoning is the first output item, with `summary` and replayable `content`.
  SSE emits the `reasoning_summary_part` / `reasoning_summary_text` event chain,
  then closes the reasoning item before starting the message or function call.
  UTF-8 deltas remain well formed. A replay uses the existing
  `preserve_thinking` template policy.
- `input_tokens_details.cached_tokens` comes from the engine. The
  `output_tokens_details.reasoning_tokens` count follows upstream's **retokenized
  visible reasoning** convention, excluding the closing marker; it is not a
  measurement of all original reasoning/control token IDs. We cap it at the
  engine's total generated count and include zero-valued details consistently.
  Total input/output accounting remains unchanged.
- `custom_tool_call` and `custom_tool_call_output` history normalizes into the
  existing assistant/tool message path. Raw input is wrapped as an `input`
  argument. Unlike upstream's permissive missing/null-input case, the maintained
  implementation requires a string, including an allowed empty string.
  **This adds history replay, not generation of custom/freeform tools**;
  unsupported custom tool declarations still follow the pre-existing behavior.
- A failed generation after SSE starts ends with one `response.failed`, with
  error details on the response object. Before streaming starts, HTTP JSON error
  status remains available. A genuine length limit stays `response.incomplete`.
- The maintained same-slot tool-call continuation, strict schema diagnostics,
  cancellation/drain, tool-output images, authenticated API, and all other API
  formats remain in place. The upstream generation guard is not substituted for
  our generation path.

## Other new commits

| Commits | Decision and reason |
| --- | --- |
| `b3fd5c3`, `e255133`, `91c7b54` | Defer external GGUF PLE tables and their settings. Useful follow-up, but requires the maintained native launcher's environment forwarding, profile validation, memory inspection, PLE reader lifetime and snapshot identity to agree. Current embedded GGUF/HGN PLE paths remain unchanged; no gain from changing table precision is asserted. |
| `8c8deff`, `8b03b41` | Defer arena-backed ViT workspace and split-pool admission. These address a real class of upstream memory admission failures, but need a separate adaptation to the maintained allocator, memory estimate and concurrent-slot lifecycle, with image admission/allocation-failure tests. Do not change the validated arena slack or call the old estimate a measured OOM. |
| `c7b54d6` | Do not replace ownership policy. The maintained launcher already uses an owned kill-on-close job and preserves externally started services. Upstream now adopts external API processes and uses API-owned engine supervision, a different lifecycle contract. |
| `ac720f5` | Defer 200 ms tray performance snapshots. This targets upstream's `perfsnap`/overlay path; the maintained unified launcher uses API live/history telemetry. It is not an inference-kernel speed optimization. |
| `27f6f9c` | Defer default parallel device LTO until a dedicated compiler/numerical comparison. Our build does not include upstream's NPU auto-enable mechanism, so its default-off NPU correction is not needed here. |
| `a9d09bf`, `9e8a673` | Defer VERSIONINFO/resource-generation and icon-source refactoring. They require adapting our different executable set, resource paths and SDK fallback; no inference/API correctness fix depends on them. |
| `6e50fc6`, `c95d254`, `cfcaa66` | Do not replace custom UI with upstream assets. Qwenox branding and removal of character artwork are already covered by the maintained launcher redesign; the old-console entry remains removed. |
| `b60c534`, `33ab6c2`, `56b6b8e` | No CI/release pipeline adoption. Upstream's package and tag-publish workflow does not represent our custom runtime/helper artifacts or release validation policy. |
| `eac7259`, `ff2a53b` | Superseded experiment and its revert; adopt the final `97aa927` host-object solution instead. |
| `cf01b0e`, `273758e`, `2cc574c`, `b8a4059` | Release version markers, not runtime fixes. Do not relabel the maintained fork as an unmodified official release. |

## Validation

- Baseline API was built from the starting maintained source before editing.
  Candidate API built with AMD Clang 24 and the existing pinned WebP library.
- `api_responses_reasoning_test.py`: 158 candidate assertions with one slot;
  160 with two slots, including two baseline contrast assertions. Covers actual
  wire output/history, Unicode fragments, reasoning-only/length/strict-tool
  failures, cache usage, stream ordering and JSON-vs-SSE failure status.
  The baseline demonstrably drops reasoning output and rejects custom history.
- Existing suites passed: full API regression (90 checks), same-slot tool repair
  (395), strict tool-failure diagnostics (495), Messages (26), authentication
  (59), disconnect/drain (49), literal-token/cache protection (36), and live
  metrics (6). Counts are suite assertions/PASS checks, not model requests.
- Windows benchmark built successfully with a separately compiled tokenizer
  object and the existing gfx1151 compiler/runtime dependencies. No-argument
  startup exits 0; invalid arguments return the expected usage and exit 2.
  Existing `hgn_v2.h` ignored-`frexp`-result warnings remain. Both build scripts
  pass Bash syntax checks. Linux/GCC 11 compilation was not rerun locally.
- Flash HGN, Flash GGUF and 27B HGN each passed 12 real-model requests:
  baseline/candidate, non-stream/SSE, ordinary answer/tool call/reasoning answer
  (36 requests total). Normalized answers, tool arguments and terminal status
  matched baseline; candidate reasoning items and positive reasoning usage were
  checked separately. Each isolated service used an 8192-token capacity and a
  16384-token shared pool, with short prompts, persistent cache writes disabled,
  and the deployed HIP/rocBLAS/hipBLASLt DLL locations verified. This does not
  validate 8K/32K input throughput or full-context quality.
- Production executable, configuration, profile, DLL, request-history and token
  cache hashes matched before/after. No production service was initially active;
  all owned test services were stopped after verification. Model verification is recorded in
  `docs/benchmarks/upstream-priority-20261118.json` and local raw results under
  `build/upstream-priority-20261118/live/`.

## Scope and artifacts

GPU inference kernels, dequantization, WMMA, speculative decoding, paged/shared
KV, model weights and daily configurations are unchanged. The safe
`GDEC_V2_HT_DEQ_EXACT=1` path and the three Flash optimization flags remain intact.
Launcher console tools, copyable API/model fields and Harness synchronization
are untouched. Pre-existing untracked `docs/design/` is not part of this change.

Candidate binaries, exact build commands, baseline contrast, logs and SHA-256
identities are retained under `build/upstream-priority-20261118/` (ignored).
No files are installed into `C:/Users/Jerry/llama.cpp/Qwenox`. No long-context
test or performance improvement is claimed from this API/build integration.
