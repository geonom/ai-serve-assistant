"""CLI entry point for the live eval suite.

    python -m evals.run [--scenario NAME] [--repetitions N] [--timeout SECONDS]

Needs the real ai-serve gateway running (AI_SERVE_URL, default http://localhost:8030). Every repetition runs in a
fresh, isolated environment (its own SQLite database/storage under a temporary directory) -- runs don't influence
each other and never touch the real data (ASSISTANT_DATA).
"""
import argparse
import asyncio
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from evals import fixtures

RESULTS_DIR = Path(__file__).parent / "results"


async def _ensure_fixtures() -> None:
    from assistant.media_client import GatewayMediaClient

    missing = not (
        (fixtures.FIXTURES_DIR / "bericht_2020.pdf").exists()
        and (fixtures.FIXTURES_DIR / "perspektive_a.wav").exists()
        and (fixtures.FIXTURES_DIR / fixtures.CHOICE_IMAGE_GROUND_TRUTH_FILENAME).exists()
    )
    if missing:
        print("Some fixtures are missing -- creating them now (can take a few minutes) …")
        await fixtures.ensure_all_fixtures(GatewayMediaClient())


async def _run_scenario_repeatedly(scenario, repetitions: int, timeout_s: float, log_file: Path):
    from evals.runtime import run_scenario_once

    rows = []
    for i in range(repetitions):
        print(f"  [{scenario.name}] repetition {i + 1}/{repetitions} …", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"assistant-eval-{scenario.name}-") as tmp:
            run = await run_scenario_once(scenario, Path(tmp), timeout_s=timeout_s)

            # The checks MUST run inside the with block -- some read actual file content through run.storage (e.g.
            # report_contains_numbers), whose files lie below tmp/ and would be gone once the block is left (found
            # live: FileNotFoundError at the first verification while this block stood after the with).
            check_results = []
            if run.error:
                check_results = [
                    {"name": name, "passed": False, "detail": f"run aborted: {run.error}"}
                    for name, _ in scenario.checks
                ]
            else:
                for name, check in scenario.checks:
                    try:
                        passed, detail = check(run)
                    except Exception as exc:  # noqa: BLE001 -- a broken check must not abort the run
                        passed, detail = False, f"check itself failed: {type(exc).__name__}: {exc}"
                    check_results.append({"name": name, "passed": passed, "detail": detail})

        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "scenario": scenario.name,
            "repetition": i,
            "error": run.error,
            "timed_out": run.timed_out,
            "job_status_per_message": run.job_status_per_message,
            "steps": [
                {"ordinal": s.ordinal, "tool": s.tool, "status": s.status, "error": s.error}
                for s in run.steps
            ],
            "checks": check_results,
            # The texts behind the choice checks, so a failure can be read afterwards.
            "conversation_replies": {str(k): v[:2000] for k, v in run.conversation_replies.items()},
            "user_replies": {str(k): v[:2000] for k, v in run.user_replies.items()},
        }
        rows.append(row)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return rows


def _print_summary(all_rows: list[dict]) -> None:
    # Found live: during a full baseline run the gateway restarted mid-run -- several repetitions aborted with
    # "ConnectError: All connection attempts failed" BEFORE a single check had a fair chance. Without this split that
    # looked like a dramatic drop in reliability (e.g. "0/5") but was a pure infrastructure failure, saying nothing
    # about the model. Repetitions with an `error` (run aborted early, every check forced to passed=False) do NOT count
    # in the pass rate, but are reported loudly instead of silently skewing the rate.
    aborted = [r for r in all_rows if r["error"]]
    valid = [r for r in all_rows if not r["error"]]

    print("\n=== Summary ===")
    if aborted:
        print(
            f"\n⚠ {len(aborted)} of {len(all_rows)} repetitions aborted early "
            "(infrastructure/connection errors, NOT included in the pass rates below):"
        )
        for r in aborted:
            print(f"  {r['scenario']} repetition {r['repetition']}: {r['error']}")

    # Order/completeness over ALL scenarios (also fully aborted ones) -- otherwise a scenario whose repetitions all
    # aborted would silently be missing below.
    by_scenario: dict[str, dict[str, list[bool]]] = {r["scenario"]: {} for r in all_rows}
    for row in valid:
        checks_by_name = by_scenario[row["scenario"]]
        for c in row["checks"]:
            checks_by_name.setdefault(c["name"], []).append(c["passed"])

    for scenario_name, checks_by_name in by_scenario.items():
        print(f"\n{scenario_name}:")
        for check_name, results in checks_by_name.items():
            print(f"  {check_name}: {sum(results)}/{len(results)}")
        if not checks_by_name:
            print("  (no valid repetitions -- all aborted, see above)")


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live eval suite against the real ai-serve gateway")
    parser.add_argument("--scenario", help="Run only this scenario (name, see evals/scenarios.py)")
    parser.add_argument("--repetitions", type=int, default=5, help="Repetitions per scenario (default: 5)")
    parser.add_argument("--timeout", type=float, default=900.0, help="Timeout per job in seconds (default: 900)")
    return parser.parse_args(argv)


async def main(argv=None) -> None:
    args = _parse_args(argv)
    from evals.scenarios import ALL_SCENARIOS

    scenarios = ALL_SCENARIOS
    if args.scenario:
        scenarios = [s for s in ALL_SCENARIOS if s.name == args.scenario]
        if not scenarios:
            names = ", ".join(s.name for s in ALL_SCENARIOS)
            raise SystemExit(f"Unknown scenario {args.scenario!r}. Available: {names}")

    await _ensure_fixtures()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = RESULTS_DIR / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.jsonl"

    all_rows = []
    for scenario in scenarios:
        print(f"\n### {scenario.name}: {scenario.description}")
        all_rows.extend(await _run_scenario_repeatedly(scenario, args.repetitions, args.timeout, log_file))

    _print_summary(all_rows)
    print(f"\nResults written to: {log_file}")


if __name__ == "__main__":
    asyncio.run(main())
