"""
Tests/_checks.py
================
The pass/fail helper the script suites share. A suite calls `check` (or
`_assert`, the same with the condition first) for each thing it tests, and ends
with ``sys.exit(finish())``. A failed check is recorded and the suite carries
on, so one run shows every failure; `conftest.py` reads `failures` to fail the
test when a suite is run under plain `pytest` instead.
"""

failures: list[str] = []
_passed = 0


def _assert(cond, name, detail="") -> None:
    global _passed
    detail = str(detail)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if cond:
        _passed += 1
    else:
        failures.append(f"{name}: {detail}" if detail else name)


def check(name, ok, detail="") -> None:
    _assert(ok, name, detail)


def finish() -> int:
    """Print the summary; the exit code for the suite."""
    print(f"\n{_passed}/{_passed + len(failures)} checks passed")
    for f in failures:
        print(f"  FAIL  {f}")
    return 1 if failures else 0
