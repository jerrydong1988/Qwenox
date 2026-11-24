#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/tools/service_processes.sh"
source "$root/tools/bundled_runtime.sh"
work=$(mktemp -d "${TMPDIR:-/tmp}/qwenox-runtime.XXXXXXXX")
pids=()
cleanup() {
  local pid
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  rm -f -- "$work/qwenox-engine" "$work/gdec-api" "$work/serve_api.py" "$work/other.py"
  rmdir -- "$work/rocblas/library/gfx1151" "$work/rocblas/library" "$work/rocblas" \
            "$work/hipblaslt/library/gfx1151" "$work/hipblaslt/library" "$work/hipblaslt" \
            "$work" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for name in qwenox-engine gdec-api; do
  cp -- "$(command -v sleep)" "$work/$name"
  "$work/$name" 30 & pids+=("$!")
done
printf 'import time\ntime.sleep(30)\n' >"$work/serve_api.py"
cp -- "$work/serve_api.py" "$work/other.py"
python3 -u -W ignore -- "$work/serve_api.py" & pids+=("$!")
python3 "$work/other.py" "$work/qwenox-engine" "$work/serve_api.py" & pids+=("$!")
python3 -c 'import time; time.sleep(30)' "$work/serve_api.py" & pids+=("$!")
tail -f "$work/qwenox-engine" >/dev/null & pids+=("$!")

# Wait for exec rather than sampling a just-forked shell. Only inspect the
# fixture PIDs, so an unrelated service in the test environment is immaterial.
for attempt in {1..50}; do
  procs=$(running_service_processes || :)
  if grep -q "^${pids[0]} qwenox-engine$" <<<"$procs" &&
     grep -q "^${pids[1]} gdec-api$" <<<"$procs" &&
     grep -q "^${pids[2]} .*serve_api.py$" <<<"$procs"; then break; fi
  sleep .05
done
for pid in "${pids[@]:0:3}"; do grep -q "^$pid " <<<"$procs" || exit 1; done
for pid in "${pids[@]:3}"; do
  if grep -q "^$pid " <<<"$procs"; then echo "Unexpected service PID $pid" >&2; exit 1; fi
done

mkdir -p "$work"/{rocblas,hipblaslt}/library
for layout in flat rocblas mixed nested; do
  case "$layout" in
    rocblas) mkdir "$work/rocblas/library/gfx1151" ;;
    mixed) rmdir "$work/rocblas/library/gfx1151"; mkdir "$work/hipblaslt/library/gfx1151" ;;
    nested) mkdir "$work/rocblas/library/gfx1151" ;;
  esac
  export LD_LIBRARY_PATH=/existing
  use_bundled_runtime "$work" gfx1151
  ro="$work/rocblas/library"; lt="$work/hipblaslt/library"
  if [[ $layout == rocblas || $layout == nested ]]; then ro+=/gfx1151; fi
  if [[ $layout == mixed || $layout == nested ]]; then lt+=/gfx1151; fi
  [[ $ROCBLAS_TENSILE_LIBPATH == "$ro" && $HIPBLASLT_TENSILE_LIBPATH == "$lt" &&
     $LD_LIBRARY_PATH == "$work:/existing" ]]
done
if use_bundled_runtime "$work" ../gfx1151 2>/dev/null; then exit 1; fi
echo 'PASS service identity, legacy Python entry point, and four ROCm database layouts'
