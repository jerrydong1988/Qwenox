# Integrated launcher runtime tools

The launcher owns a single operating surface for model launch configuration,
Harness synchronization, runtime metrics, request history, chat tests, memory
inspection and request overrides. The header and launcher tray no longer link
to the legacy API dashboard. Existing API dashboard routes remain available to
old bookmarks; this change does not require replacing the inference binary.

The overview shows the OpenAI-compatible Base URL (including `/v1`) and wire
model ID with separate copy buttons. While a service is active these values
come from its observed endpoint/health, even if a different next-start profile
is selected. While stopped they come from saved settings, with an explicit
startup notice; unconfirmed startup values are not substituted from a draft.

Runtime pages address the **running service**, not a newly selected or edited
next-start profile. The local bridge uses the launcher's saved running API
credential without returning it to JavaScript. It refuses non-loopback launcher
bindings, invalid Host headers and cross-origin management requests. Writes and
chat requests include a service-generation identity; stale override forms also
compare the original table before replacing it.

- **Requests:** UTC date range, aggregate measurements, up to the latest 1000
  records and expandable timing/cache/draft details. The date-range aggregate
  can include older records beyond the displayed recent limit. Request-stat
  files contain measurements, not the user's prompt or answer text.
- **Chat:** text conversation, optional system prompt, sampling/thinking
  parameters, separate reasoning/answer display, timings and override feedback.
  Conversation is held in page memory only. Stop aborts the browser request;
  the bridge closes its API connection, including while waiting for prefill.
  Failed or cancelled partial responses are excluded from subsequent context.
- **Memory:** explicit idle-time collection of allocation accounting, pinned
  memory, process residency and HIP counters. These measures are not summed as
  independent physical VRAM, particularly on UMA systems.
- **Request overrides:** Client / Default / Force, with Force cap semantics for
  output length. Saved policy affects subsequent requests from all clients and
  is independent of model-profile settings. Persistence failure is displayed
  separately from immediate runtime application. An optional management key is
  held only in page memory, cleared after save or service changes.

Validation commands:

```text
node tools/launcher_console_test.cjs
python tools/launcher_console_test.py --launcher PATH/launcher_settings.exe
python tools/launcher_web_test.py --launcher PATH/launcher_settings.exe
python tools/launcher_metrics_test.py --launcher PATH/launcher_settings.exe
```

The console bridge tests use an isolated synthetic HTTP service: credentials,
runtime target pinning, stale-write rejection, bounded query parameters,
chunked Unicode SSE, API errors and disconnect cancellation. Deployment also
requires a short real-model stream, memory/history reads and an unchanged-policy
save/readback; it does not require long-context input tests.
