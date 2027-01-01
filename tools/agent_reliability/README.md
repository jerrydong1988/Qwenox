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

## Verified multi-tool workflows

Use `verified_workflow.run_verified` only for bounded tasks with an explicit
ordered plan. The host owns the plan, schema registry, dispatcher and final
oracle. Never take any of these from a model message. For open-ended tasks
keep the normal client flow and supply an independent task verifier.

- Pass the original task string and a sequence of `Step(name, admit, verify)`.
  The admission callback receives arguments and a copy of committed receipts.
  It must validate types, permissions, source versions and dependencies.
  The verifier receives those arguments, the returned value and prior receipts.
  Both callbacks must explicitly return True.
- The generator takes a fresh Chat Completions payload. Return one fully
  assembled response including its finish reason. Never dispatch tools in the
  generator or stream provisional output as a successful result.
- The trusted dispatcher receives call ID, name and arguments. Perform the
  operation under the existing sandbox. Return exactly `tool_call_id`, `name`,
  `ok` and `result` from the actual execution. Use the ID for persistent
  idempotency if the caller can restart. Without a journal, tracking is session-local.
- Derive `expected_answer(receipts)` from independent checks of the final state.
  Only the expected nonempty string can pass, with surrounding whitespace
  ignored. Check `completed` before consuming `answer`. Unconfirmed
  operations require reconciliation before starting a new session.
- One shared repair is available for a missing call, selected pre-dispatch
  protocol failures, or an incorrect final answer. Use `repairs=0` to disable.
  Never resubmit an uncertain dispatch. A failed final answer never triggers
  a second write.

The workspace-backed DSH adapter also checks the complete request and receipt
sequence, the actual CLI tool inputs and the final file state. It stops
with `unverified_final` on ordinary text before the file verifier succeeds.
Read-only probes without a verifier cannot issue a completion verdict.
These checks do not authenticate a compromised host and do not modify installed
clients or globally intercept arbitrary API requests.

## Durable execution (opt in)

Pass a trusted local SQLite path, a stable business operation ID and a
contract revision to all competing workers. Never obtain these from model
output. Reuse the same ID even if a new model turn produces another call ID.

~~~python
from pathlib import Path
from workflow_journal import Journal
from verified_workflow import run_verified

journal = Journal(Path(private_directory).resolve() / "journal.sqlite",
                  operation_id, "order-check-v1", resume_only=restarting)
verdict = run_verified(task, tools, steps, generate, dispatch, expected_answer,
                       journal=journal, lookup=lookup_committed_result)
~~~

The journal binds the task, ordered tools, step names and revision. Change the
revision when validators or dispatcher semantics change. Store it outside
the model workspace. Only use a private, durable local directory with reliable
SQLite locking. It contains plaintext arguments, results and answers. The
checksum detects accidental corruption, not tampering. Keep the database
and its recovery files until no worker can resume that business operation.
Use resume_only=True after restart to reject a missing database or record.

A conditional transaction reserves the next step before external dispatch.
No database lock spans model or tool I/O. A competing worker with an obsolete
snapshot cannot dispatch. Verified receipts are saved before the next model
request. Reentry rechecks receipts using side-effect-free callbacks. Admission
must support replay of already committed steps. Completed runs revalidate the
final answer without another model request.

Pending means the operation may already have happened. Never expire this
state automatically. Optional lookup(id, name, arguments) must only query
authoritative durable evidence for this exact operation and return the original
envelope. Without proof, stop and investigate. Do not use dispatch as lookup.
Use external idempotency keys as well. An external side effect and a SQLite
commit are separate operations, so exactly-once delivery cannot be guaranteed.

For run_headless(..., journal=journal), the unit is the whole DSH session.
A verified session records result and input hashes. Reentry checks the same
workspace against the final file digests and verifier. Interrupted DSH sessions
stay blocked for reconciliation, with no implicit replay or per-tool resumption.
Use a separate ID for each session and keep its private workspace.

## Offline checks

The Agent CPU workflow runs the same offline suite on Windows and Ubuntu
with Python 3.12. Run it in a fresh checkout with the standard library only.
No engine, installed Harness, API key or model is needed.

```text
python -B -X utf8 tools/agent_reliability/run_offline.py
```

The runner discovers test_*.py modules, runs each in a separate process and
also executes five standalone scripts. Register any new script-only checks
in SCRIPTS. A missing required module, empty unittest suite, timeout or
nonzero exit fails the job.

Individual checks from the repository root:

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

### R23 provenance v2

Before launching any clients, run the command below from the same checkout
and merge both JSON fields into the driver's frozen manifest. Preserve the
manifest independently of the results. Never regenerate it from the cases.

```text
python -B tools/agent_reliability/r23_provenance.py
python -B tools/agent_reliability/r23_report.py EVIDENCE --output report.json
```

The driver must record provenance_version=2 and the exact client_sources
mapping. Hashes cover raw file bytes, including line endings. The client
records the same inventory at fixture load. The report compares every case
against the frozen inventory, including the R14 and fixture hashes. This
checks consistency and cannot authenticate an independently replaced manifest.
The external process driver is outside this repository.

Use --legacy-v1 only to replay original unversioned raw evidence with the
old seven-file case inventory and nine-file manifest. Its source_coverage
is legacy-incomplete. Old published summaries stay unchanged. Mixed or
partial inventories are invalid even with --partial. A complete campaign
still requires all 22 registered cases. Do not use Python -O.

finish_counts includes unsuccessful tasks. successful_finish_counts separates
natural_final from verified_submission after independent grading. An early
stop may fail hidden checks. For a passing early stop the report also binds
the stored submission and latest passing public test to the graded revision.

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
- Both file guards check every possible literal start, including overlaps.
  For example, `aa` in `aaa` starts at offsets 0 and 1, so no edit is
  dispatched. Repeating the last committed edit on its resulting version
  stops with `duplicate_write`, even when the old text has disappeared.
  This check precedes missing-text feedback and consumes no retry budget.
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
(tested with 0.4.1-alpha.1). Use trusted UTF-8 fixtures,
a new directory below a private scratch root, a trusted CLI path and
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
provider with a per-session token, and launches the CLI. It verifies the
original task, enumerates fixture paths and checks file versions and tool
receipts. DSH performs all file operations. An edit needs a matching full
read and one unique nonempty replacement. No deletion authority is granted.
Only the host verifier can send the labeled completion receipt after all
current files have been read. Check the returned files and `completed`
independently of CLI exit status.

The adapter requires a unique receipt for each dispatched call. The file
bytes and the path-specific DSH acknowledgement must agree. Negative flags,
missing results and mixed read batches with a failed member close the session.
The current DSH host warning is tolerated only as a known suffix. Source
text such as "Error:" in a numbered file read remains data.

After the CLI exits, the adapter reconciles JSONL call IDs, names, result
hashes, turn status and the final verifier message. A CLI completion line
alone is provisional. Require completed=true from the adapter. If unconfirmed
is true, inspect the private workspace before retrying. An edit may have
reached disk even though the operation failed. No rollback or replay is
attempted. Recheck the receipt format when upgrading DSH.

### Registry and transport

| Call options | Model-facing functions | DSH dispatch |
|---|---|---|
| Defaults | read, edit | Native read and edit, buffered nonstream response converted to SSE |
| `streaming=True` | read, edit | Validated Qwenox SSE frames sent to native tools |
| `ptc=True` | read, edit | Host translates each approved operation into one fixed run_code statement |
| `direct_ptc=True` | run_code only | The model supplies both code and description, original validated SSE frames go to DSH |

Direct mode implies PTC and streaming. Leave the DSH registry defaults in
place and require its outer run_code declaration plus the read and edit
bindings. The provider sees a compact file-task prompt, allowed paths and
a restricted schema. Its only fields are nonempty description and code.
Do not supply other program arguments or issue SDK bindings as top-level
functions. JSON names run_code on the first request by default. XML starts
with auto. Set `first_run_code=False` for auto throughout or True for an
explicit initial choice. The model still selects every argument. A rejected
default JSON prefix can be regenerated in auto with the same sole tool.

For example, replace the call in the previous example with the following.

```python
outcome = run_headless(
    cli_path, scratch_root / ("direct-" + fmt), api_port,
    {"src/range.py": b"def in_range(x, lo, hi):\n    return lo < x < hi\n"},
    "Edit src/range.py so the lower bound is inclusive. Verify with read.",
    fmt, lambda files: b"lo <= x < hi" in files["src/range.py"],
    direct_ptc=True,
)
```

Only a single inspected operation on a literal object is permitted in
each program. Example model arguments for a read follow.

```json
{"description":"Read the range source file","code":"inspect(await tools.read({file_path:'src/range.py'}));"}
```

`ptc_program.py` recognizes a small grammar without evaluating JavaScript.
The validation view is checked by the same file guard as the translated
profile. Never substitute generated fields, auto-correct a path, strip
unknown options or execute part of a rejected batch. Only distinct reads
may share a turn. Edits require a matching, current read and one unique
nonempty old string. Empty replacements are forbidden. The adapter records
canonical argument hashes so client events can be checked independently.

For an unexecuted, complete proposal the existing two-diagnostic budget is
shared between API errors and narrowly scoped feedback. Examples include
a quoting mistake, absent old text, an edit before post-write readback,
or a set of otherwise valid actions that cannot share a turn. A repeat
diagnostic stops the loop. Invalid permissions, ambiguous matches, changed
versions, partial SSE, uncertain writes and refusals do not authorize retries.
The adapter never forwards tool calls before the full turn has passed checks.
A visible stream error can arrive after HTTP 200. No low latency claim
follows from using the streaming protocol.

### Direct PTC syntax recovery

On an explicit JSON framing rejection before any dispatch, the adapter can
request one file read instead of a batch. With verified read context, it
asks for a single operation and minimal unique text with correctly escaped
quotes. No rejected code or prior partial call is used as an executable
proposal. The original bounded retry and duplicate-diagnostic limits apply.

A misplaced closing brace in a single literal edit is a syntax error. It can
trigger regeneration only after a read and with a fresh call ID. It is never
rewritten, trimmed or evaluated. Extra statements, unsupported escapes,
ambiguous matches and uncertain writes remain blocked.

### Ambiguous edits

Count possible start positions, including overlapping matches. Multiple
matches stop the session before dispatch. The local edit guard retains
`error=not_unique` and the exact count. Its terminal reason is
`ambiguous_edit`. A missing literal follows the existing recovery rules.

The headless adapter returns `completed=false` and exposes a diagnostic
with `dispatched=false`. A local `ambiguous_edit` has `minimum_matches=2`.
A single rejected `inspect('AMBIGUOUS')` marker after a read produces
`model_reported_ambiguity` without claiming a verified match count.
Neither path evaluates the marker, executes the edit, or retries the turn.
Both return a local HTTP 400 with an AMBIGUOUS message. No source, absolute
path or proposed replacement appears in that message. Earlier confirmed
writes are unaffected. Inspect the workspace before a new attempt.

### Windows PTC worker

The installed Electron CLI can start while its confined Node worker cannot
resolve an entry point under AppData. For the desktop dsh.cmd layout, the
PTC profiles stage only the matching bundled process.js as ptc-worker.mjs
beside the disposable profile, outside the editable workspace and private
temp directory. The runtime patch sets only the node-script launch carrier
and bootstrapPath. The executable remains the installed DeepSeek Harness.exe.
The member digest is checked against the same app.asar before use and the
staged file is rechecked after exit. This is an integrity check within an
already trusted installation. Recreate the run directory for every invocation.

No installer, ACL change, sandbox exemption, registry switch, persistent
configuration change or elevation is required for this path. The host may
report partial Windows file enforcement. Keep all fixtures private and
disposable. The adapter is scoped to headless file tasks and does not install
or enable a system-wide desktop provider.

The JSON profile uses compact tool receipts after a verified read. It keeps
the entire source as quoted tool data, labels its relative path and removes
redundant field descriptions. Only display line endings are normalized.
The user task, strict keys, allowed paths and byte comparisons are retained.
No refusal is converted into a write or treated as successful completion.

### Cooperating file writers

`versioned_file.VersionedFile` is an opt-in storage primitive for trusted
private test files. The host authorizes the operation, obtains a version
from a prior complete read, and supplies the exact replacement bytes.

```python
from tools.agent_reliability.versioned_file import VersionedFile, version

target = VersionedFile(workspace, "src/config.py")
before = target.read()
# Obtain approved_bytes from the authorized host edit path.
target.replace(version(before), approved_bytes)
```

All participating processes must use this protocol. It uses a stable
per-file OS lock in a reserved sibling `.qwenox-txn` directory and compares
the version while holding that lock. On contention, a caller may retry
only a known non-write. On version mismatch discard previous read permits.
After an interrupted or uncertain operation stop the task, run `recover()`
under the lock and re-read. `not_started` and `prior_intact` indicate that
the previous operation was not published. `committed` means the new bytes
are present. `clean` alone cannot prove whether an earlier write succeeded.
Recheck the task contract before continuing. No edits are automatically
replayed. Unknown versions or journal conflicts raise `RecoveryRequired`
and require review. Leave the lock directory in place during use.

This is a single-file protocol for disposable workspaces. Native DSH edits
use the separate single-writer adapter. The protocol provides no isolation
from unrelated editors, metadata preservation, directory durability after
power failure, multi-file transactions or protection in hostile directories.
Do not point these tests at an installed profile or a working project.

Run the offline checks from the repository root.

```text
python -B tools/agent_reliability/test_read_policy.py
python -B tools/agent_reliability/test_harness_policy.py
python -B tools/agent_reliability/test_receipts.py
python -B tools/agent_reliability/test_qwenox_stream.py
python -B tools/agent_reliability/test_versioned_file.py
python -B tools/agent_reliability/test_unique_edit.py
python -B tools/agent_reliability/test_ptc_program.py
python -B tools/agent_reliability/test_ptc_worker.py
```
