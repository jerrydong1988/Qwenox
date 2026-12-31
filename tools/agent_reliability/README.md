# Agent reliability fixtures (R18–R23)

These tests execute real, bounded local tools against a synthetic 1,002-row ledger
or a small Python-function exercise. They are not an Octop integration, a benchmark
of private customer records, or a general-purpose tool executor.

The fixture and client descend from R14/R17. R18 fixes SQLite authorization for
CTE `count(*)`, declares the submission shape explicitly, and adds an optional
bounded recovery policy for `invalid_tool_call`. The statistical acceptance
oracle is unchanged. `amounts-v2` changes invoice and payment amounts and has a
separate recomputed oracle. No reference answer is returned to the model.
Each new ledger run stores its variant in `run.json` so later rescoring uses the
saved dataset rather than the evaluator process's current variant setting.

## Offline checks

Python 3.10+ and the standard library are sufficient. From the repository root:

```text
python -B tools/agent_reliability/test_fixture_cpu.py
python -B tools/agent_reliability/test_cte.py
python -B tools/agent_reliability/test_variant.py
python -B tools/agent_reliability/test_r14_agent_client_cpu.py
python -B tools/agent_reliability/test_recovery.py
python -B tools/agent_reliability/test_recovery_loop.py
```

These commands do not contact a model. Temporary fixture files are confined to
this directory and cleaned up; reports go to stdout. Keep the reference parser
and test oracle out of an actual agent's tool-accessible resources.

## Isolated model run

Start a separate engine/API on loopback engine port 18870 and API port 18871.
Use the matching API with request statistics enabled, no admin overrides, and
no other clients. Select serial or MTP in the engine before the run. The client
checks the actual drafter and token accounting in each completed request's
statistics; `--mode` is an expected mode, not a server reconfiguration request.
The Windows machine-specific process ownership/launch driver is not included.

Example for an already-running MTP instance:

```text
python -B tools/agent_reliability/r14_agent_client.py --run --mode 1 --identity local-r18-mtp --scenario all --repeat 1 --reasoning true --max-turns 24 --max-tokens 4096 --tool-repair 2 --fixture-variant base --output tools/agent_reliability/runs/mtp-base.json --work-dir tools/agent_reliability/runs/mtp-base
```

Omit `--run` for an offline argument preview. Both output paths must be new.
Use `--fixture-variant amounts-v2` for the altered ledger, and `--mode 0` only
after launching a serial instance. Requests use greedy sampling. Reasoning and
recovery are explicit options; their defaults remain off. The 24-round limit
includes failed generation attempts; each call has its own output budget.

## What recovery guarantees

`tool_recovery.py` only produces feedback after an explicit `invalid_tool_call`
response. The client discards that response's partial calls and never executes
them. It allows at most two distinct-error regenerations per task, stops on a
repeated diagnostic, and does not reinterpret tool names or modify arguments.
Network failures, timeouts and `length` are not automatically retried. Successful
earlier tool results remain in the conversation; no prior side effect is replayed.

This policy must be implemented by a consumer to apply to that consumer. Changing
the engine API alone does not add this recovery loop to Octop or another client.
Streaming consumers must wait for successful completion of the whole response
before executing calls: the API still sends argument deltas before validation.

The API validator handles common schema types, required/properties/items,
enum/const, additionalProperties, and fully supported allOf/anyOf/oneOf branches.
It is output validation, not constrained decoding or full JSON Schema support;
unresolved references and unsupported constraints still need consumer validation.

## Acceptance and timing

Successful lifecycle completion is not business success. The client requires a
natural final response, actual required tool use, a stored submission and an
independent exact-value/type check for the ledger. Code repair additionally runs
private cases. The ledger scorer rejects extra fields, wrong integers and
incorrect exclusion counts; both submitted shapes are also checked by the API.

Task wall time includes all turns, tool execution and recovery; it excludes model
loading and independent scoring. Phase throughput uses uncached prompt tokens
and engine phase times, not accumulated context/cache-hit totals. Failed attempts
are retained under `failed_reqstat` and must be included when aggregating cost.
See [the R18 report](../../docs/R18_TASK_RELIABILITY.md) for the tested scope and
limits; a few fixed tasks are not a broad success-rate estimate.

## R23 bounded output recovery and source verification

R23 adds an opt-in evaluation wrapper. The legacy client keeps its original
behavior unless the wrapper supplies the new budget options. The inference
engine/API binaries, model weights and daily deployment are unchanged.

For an already running isolated MTP instance on the ports above, each command
below performs actual model calls (there is no offline-preview mode in this
wrapper). Give every run new output and work paths:

```text
python -B tools/agent_reliability/r23_client.py --variant r23-d --scenario office --policy fixed8192 --delivery-guard --identity local-r23-d-office-fixed --output tools/agent_reliability/runs/local-r23-d-office-fixed.json --work-dir tools/agent_reliability/runs/local-r23-d-office-fixed
```

Use `--policy adaptive4096` and fresh paths to start with a 4096-token cap, then
allow one verified `length` regeneration at up to 8192 tokens. It reuses the valid
message history, discards the incomplete assistant response without executing
any of its tools, and retains the larger cap afterward. A larger cap permits
more output; it does not force that amount to be generated. Regeneration costs
extra and may produce different text, even with greedy sampling. Context or
total-budget exhaustion, unclear `length`, and transport failures do not retry.

`--delivery-guard` applies only to `office`: an independent SQL computation checks
the submission against the declared source contract before accepted storage.
Rejected attempts remain in the audit files, with only failed field names
returned to the agent. Two rejections stop the task; source mutation or checker
failure blocks delivery immediately. The original Python scorer still runs
independently afterward. This checker does not apply to arbitrary XLSX files,
does not validate HTML/PPTX layouts and is not installed into Octop by these
changes. Code tasks retain public tests and separate final private grading.

Offline checks for these additions:

```text
python -B tools/agent_reliability/test_budget_recovery.py
python -B tools/agent_reliability/test_ledger_verifier.py
python -B tools/agent_reliability/test_r23_report.py
```

The R23 wrapper fixes greedy sampling, thinking enabled, 24 API attempts, 65536
generated tokens per task, and a 1800-second request-admission limit. Already
running requests are not interrupted by that admission limit. For reproducible
paired tests, use the same arithmetic profile, fresh engine/API processes, no
overrides and no other clients. The Windows process-ownership driver remains
machine-specific and is not included. `r23_report.py` reads that driver's frozen
evidence manifest; it makes no model calls and never reruns failed cases.

See [R23 protocol and results](../../docs/TASK_RELIABILITY_R23.md). Primary policy
pairs, selected exact regressions and timing repeats have separate denominators.

## File edits and completion (client side)

The P0 API can reject unsafe tool arguments, but the client owns the actual
files. Use `file_agent.run_edit_task` for a **single task** with the existing
`read_file(path)` and `edit_file(path, old_string, new_string)` tool schemas.
It accepts a transport callback, for example:

```python
result = run_edit_task(
    request=chat, model=model, messages=messages, tools=tools, fmt="json",
    targets=allowed_file_ids, snapshot=sandbox.read_bytes,
    dispatch=sandbox.dispatch, verify=check_public_contract,
    confirmation=sandbox.confirm_empty_edit,
)
```

- The host supplies the allowlist, not the model. Give each target exactly one
  stable ID. The snapshot callback returns current UTF-8 **bytes**. A read
  returns `{"ok": true, "content": ...}` (CRLF exposed as LF). An edit replaces
  one unique literal and keeps the original newline convention. A confirmed
  success returns `{"ok": true}`. An error result must mean no write occurred.
- The host still enforces path and link safety, write permissions, exclusive
  ownership or compare-and-write, size limits, and independent deletion
  confirmation. Do not forward a confirmation from generated tool arguments.
  The client checks snapshots, but cannot make an external filesystem write
  atomic. Do not share a guard across conversations. Use an exclusive sandbox.
- `request(body)` returns an HTTP status and a parsed, complete, non-streaming
  Chat Completions envelope. The default XML profile uses automatic tool
  choice. For JSON file tasks offering `read_file`, the first request names
  that tool. The model supplies the path. Later turns use automatic choice.
  Set `first_read=False` for automatic choice throughout or `True` to request
  a named first read in either format.
- A completed turn may contain one call or up to four distinct allowlisted
  reads. Set `allow_read_batch=False` for single-call mode. The API flag
  `parallel_tool_calls` lets the model propose a batch. The client validates
  the complete turn before dispatch and executes reads serially under the
  task lock. A partial or stale batch gives no read permits for those files.
  The host must expose side-effect-free reads. Mixed batches, multiple writes,
  duplicate IDs within a batch, duplicate paths, ambiguous arguments and
  truncated responses never dispatch a prefix. Existing write checks and
  host-owned deletion authorization still apply to every individual edit.
- A replay of the last successful edit against its own result, or a no-op,
  stops with `duplicate_write`. A proposal that would restore an earlier
  recorded version of that file stops with `write_oscillation`. Unexpected
  write outcomes stop with `write_uncertain`. Review before authorizing a
  deliberate rollback as a new task. These stops are **not** success. A
  rejected busy write does not enter history. A version mismatch requires
  another read. Version checks compare exact bytes, not normalized ASTs.
- The independent verifier takes a read-only mapping of target IDs to bytes.
  It must use trusted acceptance criteria and return the boolean True only for
  the complete task. Never pass a hidden grading oracle or execute arbitrary
  model output. After every target has a current read, and again after the
  verifier passes, all versions must still match. Then `verified_complete`
  stops the loop immediately. No extra model confirmation is requested.
  A bare DONE, a missing verifier, a failed test, or an exception cannot
  certify success. Callers should retain `accepted` digests and revalidate
  them before delivery if another process can change the files.

The R14/R23 **code** runner uses the same revision history for its fixed
`parser.py` exercise. It ends an in-flight tool batch after a duplicate,
cycle, uncertain write, or verified submission. A verified submission
requires the prerequisite reads, baseline test, changed source, successful
public tests against the current version, and a stored positive submission.
The independent final grader, including private tests, still determines task
success. The office path is unchanged. These client checks are not installed
automatically in external applications.

```text
python -B tools/agent_reliability/test_edit_guard.py
python -B tools/agent_reliability/test_code_action_guard.py
```

## Disposable DeepSeek Harness checks

`harness_headless.run_headless` is a Windows test adapter for DSH headless
(native registry, tested with 0.4.1-alpha.1). Use trusted UTF-8 fixtures,
a new directory below a private scratch root, the installed CLI path and
an isolated, unauthenticated Qwenox Flash Next loopback test port. Keep one
writer per workspace. The caller owns the scratch directory and its cleanup.
From the repository root a test can call the adapter as follows.

```python
from tools.agent_reliability.harness_headless import run_headless


def check_client(cli_path, scratch_root, api_port, fmt):
    outcome = run_headless(
        cli_path, scratch_root / fmt, api_port,
        {"src/range.py": b"def in_range(x, lo, hi):\n    return lo < x < hi\n"},
        "Read src/range.py, make the lower bound inclusive using edit, then read it again.",
        fmt, lambda files: b"lo <= x < hi" in files["src/range.py"],
    )
    assert outcome["completed"], outcome["failures"]
    assert outcome["files"]["src/range.py"] == (
        b"def in_range(x, lo, hi):\n    return lo <= x < hi\n"
    )
```

The adapter creates a private profile and workspace, starts a loopback
provider with a per-session token, and launches the installed CLI. Its
model-facing prompt is specific to this one task. It checks the original
user message, selects the native read/edit subset, enumerates fixture paths,
and summarizes validated receipts without DSH's absolute workspace paths or
unavailable tools. XML and JSON select the Qwenox tool-call format. The
bridge buffers each non-streaming response before emitting SSE to DSH.
DSH performs the native operations. Each edit needs a matching full read
and one unique nonempty replacement. This profile has no deletion grant.
A failed or stale receipt stops the session. A trusted local verifier can
send a labeled completion receipt to DSH after all current files are read.
Check `completed` and the final files independently of CLI exit status.

This is an opt-in native-tool integration test. It does not install a
provider, change desktop or PTC defaults, provide transactional file locks,
or support untrusted workspaces. Keep raw event logs private.
Run the offline checks from the repository root.

```text
python -B tools/agent_reliability/test_read_policy.py
python -B tools/agent_reliability/test_harness_policy.py
```
