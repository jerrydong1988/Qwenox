"""Run CPU-only checks from any working directory in fresh Python processes."""
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
SCRIPTS = {'test_cte', 'test_fixture_cpu', 'test_r22_variants', 'test_recovery', 'test_variant'}
REQUIRED = SCRIPTS | {'test_r23_provenance', 'test_r23_report', 'test_code_action_guard',
                      'test_workflow_journal', 'test_verified_workflow', 'test_unique_edit', 'test_receipts', 'test_versioned_file'}


def main():
    files = sorted(HERE.glob('test_*.py'))
    missing = REQUIRED - {p.stem for p in files}
    if missing or not __debug__:
        raise RuntimeError(f'Expected assertions and full suite. Missing: {sorted(missing)}')
    failed = []
    total = 0
    for path in files:
        script = path.stem in SCRIPTS
        args = [path.name] if script else ['-m', 'unittest', '-v', path.stem]
        result = subprocess.run([sys.executable, '-B', '-X', 'utf8', *args], cwd=HERE,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=120, encoding='utf8', errors='replace')
        count = re.search(r'^Ran (\d+) tests? in ', result.stdout, re.M)
        n = int(count[1]) if count else 0
        if result.returncode or (not script and not n):
            failed.append(path.name)
            print(result.stdout)
        total += n
        print(path.name, 'script' if script else n, 'FAIL' if path.name in failed else 'OK', flush=True)
    print(sys.version.split()[0], sys.platform, 'unit tests:', total, 'scripts:', len(SCRIPTS), 'failed:', failed)
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
