"""Shared pytest configuration.

Two conveniences while the library is being built:

1. A test that hits `raise NotImplementedError` is reported as SKIPPED ("not implemented yet")
   instead of FAILED. CI stays green while you work, and real bugs still show up as failures.
2. Every run ends with a progress table showing how many tests pass in each module.
"""
from collections import defaultdict

import pytest

NOT_IMPLEMENTED = "not implemented yet"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, NOT_IMPLEMENTED)


def pytest_terminal_summary(terminalreporter):
    totals = defaultdict(lambda: [0, 0])  # module -> [passed, total]
    for status in ("passed", "failed", "skipped", "error"):
        for rep in terminalreporter.stats.get(status, []):
            if status != "error" and getattr(rep, "when", "call") != "call":
                continue
            module = rep.nodeid.split("::")[0].split("/")[-1].removeprefix("test_").removesuffix(".py")
            totals[module][1] += 1
            totals[module][0] += status == "passed"
    if not totals:
        return
    tr = terminalreporter
    tr.section("mlscratch progress")
    for module, (passed, total) in sorted(totals.items()):
        filled = round(20 * passed / total)
        mark = "  DONE" if passed == total else ""
        tr.write_line(f"  {module:<20} [{'#' * filled}{'.' * (20 - filled)}] {passed:>2}/{total}{mark}")
    done = sum(p for p, _ in totals.values())
    tr.write_line(f"  {'TOTAL':<20} {done}/{sum(t for _, t in totals.values())} tests passing")
