"""Symbolic verification of the identities behind the comparison and barrier proofs.

Usage: python -m exp.exp5_symbolic_identities
"""

from src import reporting, symbolic


def check_rows(results: list[symbolic.CheckResult]) -> list[dict]:
    """One table row per symbolic check."""
    return [result._asdict() for result in results]


def summary_metrics(results: list[symbolic.CheckResult]) -> dict:
    """Totals and pass counts by identity group."""
    groups: dict[str, dict[str, int]] = {}
    for result in results:
        group = groups.setdefault(result.group, {"checks": 0, "passed": 0})
        group["checks"] += 1
        group["passed"] += int(result.passed)
    return {
        "checks": len(results),
        "passed": sum(result.passed for result in results),
        "groups": groups,
    }


def run() -> list[symbolic.CheckResult]:
    """Run every identity check."""
    return symbolic.run_all_checks()


def main() -> None:
    """Run the checks, write them to results/ and fail if any identity fails."""
    results = run()
    reporting.save_table(check_rows(results), "exp5_symbolic_checks")
    metrics = summary_metrics(results)
    reporting.save_metrics(metrics, "exp5_metrics")
    reporting.print_table(
        [{"group": name, **counts} for name, counts in metrics["groups"].items()],
        "Symbolic identity checks",
    )
    failed = [result.name for result in results if not result.passed]
    if failed:
        raise SystemExit(f"Failed identity checks: {failed}")


if __name__ == "__main__":
    main()
