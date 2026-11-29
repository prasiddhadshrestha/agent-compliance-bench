"""Command-line entrypoint for deterministic compliance verification and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent_compliance.benchmark import run_synthetic_benchmark
from agent_compliance.mcp_server import ComplianceMCPServer
from agent_compliance.schemas import EnforcementAction, EnforcementMode, TurnInput
from agent_compliance.verifier import ComplianceVerifier


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acb",
        description="Deterministic coding-agent compliance verifier and benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench_p = sub.add_parser("bench", help="Run the synthetic 16-case compliance benchmark.")
    bench_p.add_argument("--json", action="store_true", help="Emit raw JSON report.")
    bench_p.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="Timing repetitions across the 16-case suite (default: 50).",
    )

    verify_p = sub.add_parser("verify", help="Verify a single TurnInput JSON file.")
    verify_p.add_argument("--input", required=True, help="Path to JSON file matching TurnInput.")
    verify_p.add_argument(
        "--mode",
        choices=("strict", "passive"),
        default="strict",
        help="Enforcement mode (default: strict).",
    )
    verify_p.add_argument("--log", default=None, help="Optional JSONL audit log path.")

    mcp_p = sub.add_parser("mcp", help="Run the JSON-RPC 2.0 MCP stdio server.")
    mcp_p.add_argument(
        "--mode",
        choices=("strict", "passive"),
        default="strict",
        help="Default enforcement mode for verify_turn (default: strict).",
    )
    mcp_p.add_argument("--log", default=None, help="Optional JSONL audit log path.")
    return parser


def _format_bench_table(report_dict: dict[str, object]) -> str:
    lines = [
        "agent-compliance-bench // Synthetic Verification Benchmark",
        f"Cases: {report_dict['exact_matches']}/{report_dict['total_cases']} exact match | "
        f"Precision: {report_dict['precision']:.3f} | Recall: {report_dict['recall']:.3f} | "
        f"F1: {report_dict['f1']:.3f} | FPR: {report_dict['false_positive_rate']:.3f}",
        f"Latency: p50={report_dict['p50_ms']:.3f} ms/turn | "
        f"p95={report_dict['p95_ms']:.3f} ms/turn",
        "",
        "| Case | Match | Expected | Predicted |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for c in report_dict["cases"]:  # type: ignore[index]
        mark = "OK" if c["exact_match"] else "FAIL"
        exp = ", ".join(c["expected"]) if c["expected"] else "PASS"
        pred = ", ".join(c["predicted"]) if c["predicted"] else "PASS"
        lines.append(f"| {c['case_id']} | {mark} | {exp} | {pred} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 (pass/warn), 2 (strict block), or 1 (error)."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "bench":
        report = run_synthetic_benchmark(iterations=args.iterations)
        payload = report.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(_format_bench_table(payload))
        return 0 if report.f1 == 1.0 and report.false_positive_rate == 0.0 else 1

    if args.command == "verify":
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        turn = TurnInput.from_dict(raw)
        verifier = ComplianceVerifier(
            mode=EnforcementMode(args.mode),
            audit_log_path=args.log,
        )
        event = verifier.evaluate(turn)
        print(event.to_json(indent=2))
        if event.enforcement_action == EnforcementAction.BLOCK_AND_RETRY:
            return 2
        return 0

    if args.command == "mcp":
        server = ComplianceMCPServer(
            mode=EnforcementMode(args.mode),
            audit_log_path=args.log,
        )
        server.serve()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
