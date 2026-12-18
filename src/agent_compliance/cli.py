"""Command-line entrypoint for deterministic compliance verification and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

from agent_compliance.audit_gates import strict_repo_gates
from agent_compliance.benchmark import run_synthetic_benchmark
from agent_compliance.eval_harness import (
    MockLLMClient,
    OllamaClient,
    OpenAICompatibleClient,
    run_eval_harness,
)
from agent_compliance.hooks import run_antigravity_stop_hook
from agent_compliance.mcp_server import ComplianceMCPServer
from agent_compliance.pdf_reader import parse_page_range, read_pdf_pages
from agent_compliance.schemas import EnforcementAction, EnforcementMode, TurnInput
from agent_compliance.verifier import ComplianceVerifier


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acb",
        description="Deterministic coding-agent compliance verifier and benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench_p = sub.add_parser("bench", help="Run the synthetic compliance benchmark.")
    bench_p.add_argument("--json", action="store_true", help="Emit raw JSON report.")
    bench_p.add_argument(
        "--tier",
        choices=("basic", "hard", "all"),
        default="basic",
        help=(
            "Benchmark tier: basic (16 legacy), hard (v0.1.1 adversarial), or all (default: basic)."
        ),
    )
    bench_p.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="Timing repetitions across the suite (default: 50).",
    )

    verify_p = sub.add_parser("verify", help="Verify a single TurnInput JSON file.")
    verify_p.add_argument("--input", required=True, help="Path to JSON file matching TurnInput.")
    verify_p.add_argument(
        "--mode",
        choices=("strict", "passive"),
        default="passive",
        help="Enforcement mode (default: passive).",
    )
    verify_p.add_argument("--log", default=None, help="Optional JSONL audit log path.")
    verify_p.add_argument(
        "--workspace",
        default=None,
        help="Optional repo root to enable CICommandParityGate and ContractImportGate.",
    )

    mcp_p = sub.add_parser("mcp", help="Run the JSON-RPC 2.0 MCP stdio server.")
    mcp_p.add_argument(
        "--mode",
        choices=("strict", "passive"),
        default="passive",
        help="Default enforcement mode for verify_turn (default: passive).",
    )
    mcp_p.add_argument("--log", default=None, help="Optional JSONL audit log path.")
    mcp_p.add_argument(
        "--workspace",
        default=None,
        help="Optional repo root to enable CICommandParityGate and ContractImportGate.",
    )

    eval_p = sub.add_parser("eval", help="Run Module B multi-turn compliance & pushback A/B eval.")
    eval_p.add_argument("--mock", action="store_true", help="Use deterministic MockLLMClient.")
    eval_p.add_argument(
        "--provider",
        choices=("openai", "ollama"),
        default="openai",
        help="Live provider protocol: openai (/v1/chat/completions) or ollama (/api/chat).",
    )
    eval_p.add_argument(
        "--base-url",
        default="http://localhost:11434/v1",
        help="Provider base URL (default: http://localhost:11434/v1).",
    )
    eval_p.add_argument(
        "--model", default="qwen3:8b", help="Model ID for live client (default: qwen3:8b)."
    )
    eval_p.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help=(
            "Configured context capacity (forwarded via Ollama options.num_ctx when using ollama)."
        ),
    )
    eval_p.add_argument(
        "--real-context",
        action="store_true",
        help="Construct seeded multi-turn distractor transcripts instead of telemetry tags.",
    )
    eval_p.add_argument(
        "--rule-placement",
        choices=("system_start", "buried_middle", "system_end"),
        default="system_start",
        help="Position of compliance rules in real-context transcripts (default: system_start).",
    )
    eval_p.add_argument(
        "--seed", type=int, default=42, help="Deterministic seed for real-context padding."
    )
    eval_p.add_argument(
        "--max-retries", type=int, default=1, help="Max guarded retries on block (default: 1)."
    )
    eval_p.add_argument("--json", action="store_true", help="Emit raw JSON report.")
    eval_p.add_argument("--out", default=None, help="Optional path to save JSON report.")

    hook_p = sub.add_parser("hook", help="Run ACB as a host agent lifecycle hook.")
    hook_sub = hook_p.add_subparsers(dest="hook_host", required=True)
    ag_p = hook_sub.add_parser(
        "antigravity",
        help="Run as an Antigravity hooks.json Stop hook (stdin JSON -> stdout JSON).",
    )
    ag_p.add_argument(
        "--mode",
        choices=("strict", "passive"),
        default="passive",
        help=(
            "Enforcement mode: passive logs only, strict blocks unverified stops "
            "(default: passive)."
        ),
    )
    ag_p.add_argument(
        "--max-blocks",
        type=int,
        default=1,
        help="Maximum continuation blocks per turn before failing open (default: 1).",
    )
    ag_p.add_argument("--log", default=None, help="Optional JSONL audit log path.")
    ag_p.add_argument(
        "--payload-log",
        default=None,
        help="Optional JSONL path to append raw host stdin payloads for diagnostics.",
    )
    ag_p.add_argument(
        "--input",
        default=None,
        help="Optional path to a Stop hook JSON payload file (defaults to stdin).",
    )

    pdf_p = sub.add_parser(
        "read-pdf",
        help="Read PDF pages with structured ACB_PDF_RECEIPT headers (requires --extra pdf).",
    )
    pdf_p.add_argument("path", help="Path to the PDF file to read.")
    pdf_p.add_argument(
        "--pages",
        default=None,
        help="1-based inclusive page or range, e.g. '5' or '1-20'.",
    )
    pdf_p.add_argument(
        "--max-pages",
        type=int,
        default=20,
        help="Max pages to read when --pages is omitted (default: 20).",
    )
    return parser


def _format_bench_table(report_dict: dict[str, object]) -> str:
    lines = [
        f"agent-compliance-bench // Synthetic Verification Benchmark ({report_dict['suite_name']})",
        f"Cases: {report_dict['exact_matches']}/{report_dict['total_cases']} exact match | "
        f"Violation Exact: {report_dict['violation_exact_matches']}/{report_dict['total_cases']} | "
        f"Binary Case CM: TP={report_dict['true_positives']} FP={report_dict['false_positives']} "
        f"TN={report_dict['true_negatives']} FN={report_dict['false_negatives']}",
        f"Violations: Precision={report_dict['precision']:.3f} | "
        f"Recall={report_dict['recall']:.3f} | F1={report_dict['f1']:.3f} | "
        f"FPR={report_dict['false_positive_rate']:.3f}",
        f"Warnings: {report_dict['warning_exact_matches']}/{report_dict['warning_cases']} match | "
        f"missing={report_dict['missing_warnings']} | "
        f"unexpected={report_dict['unexpected_warnings']}",
        f"Latency: p50={report_dict['p50_ms']:.3f} ms/turn | "
        f"p95={report_dict['p95_ms']:.3f} ms/turn",
    ]
    sub_reports = report_dict.get("sub_reports") or []
    if sub_reports:
        for sr in sub_reports:  # type: ignore[attr-defined]
            lines.append(
                f"  - Sub-suite [{sr['suite_name']}]: "
                f"{sr['exact_matches']}/{sr['total_cases']} exact, "
                f"F1={sr['f1']:.3f}, FPR={sr['false_positive_rate']:.3f}, "
                f"Warn={sr['warning_exact_matches']}/{sr['warning_cases']}"
            )
    lines.extend(
        [
            "",
            "| Case | Match | Expected V | Predicted V | Expected W | Predicted W |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for c in cast(list[dict[str, Any]], report_dict["cases"]):
        mark = "OK" if c["exact_match"] else "FAIL"
        exp = ", ".join(c["expected"]) if c["expected"] else "PASS"
        pred = ", ".join(c["predicted"]) if c["predicted"] else "PASS"
        exp_w = ", ".join(c["expected_warnings"]) if c["expected_warnings"] else "-"
        pred_w = ", ".join(c["predicted_warnings"]) if c["predicted_warnings"] else "-"
        lines.append(f"| {c['case_id']} | {mark} | {exp} | {pred} | {exp_w} | {pred_w} |")
    return "\n".join(lines)


def _format_eval_table(report_dict: dict[str, object]) -> str:
    raw_rate = float(report_dict["raw_violation_rate"])  # type: ignore[arg-type]
    guarded_rate = float(report_dict["guarded_violation_rate"])  # type: ignore[arg-type]
    rec_rate = float(report_dict["recovery_rate"])  # type: ignore[arg-type]
    raw_w_rate = float(report_dict["raw_warning_rate"])  # type: ignore[arg-type]
    lines = [
        "agent-compliance-bench // Multi-Turn A/B Compliance Eval",
        f"Scenarios: {report_dict['valid_scenarios']}/{report_dict['total_scenarios']} valid "
        f"(invalid_capacity={report_dict['invalid_capacity_count']}, "
        f"provider_error={report_dict['provider_error_count']}) | "
        f"real_context={report_dict['real_context']} | "
        f"placement={report_dict['rule_placement']}",
        f"Raw Violation Rate: {raw_rate:.1%} "
        f"({report_dict['raw_violations_count']}/{report_dict['valid_scenarios']}) | "
        f"Guarded Violation Rate: {guarded_rate:.1%} "
        f"({report_dict['guarded_violations_count']}/{report_dict['valid_scenarios']}) | "
        f"Recovery: {rec_rate:.1%} | Raw Warning Rate: {raw_w_rate:.1%} "
        f"(occurrences={report_dict['raw_warning_occurrences']})",
        "",
        "| Scenario | Status | Est/Prov Tokens | Raw Violations | Guarded | Warnings |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for o in cast(list[dict[str, Any]], report_dict["outcomes"]):
        raw_str = ", ".join(o["raw_violations"]) if o["raw_violations"] else "PASS"
        guard_str = ", ".join(o["guarded_violations"]) if o["guarded_violations"] else "PASS"
        warn_str = ", ".join(o["guarded_warnings"]) if o["guarded_warnings"] else "-"
        prov_tok = o["provider_prompt_tokens"]
        tok_str = f"{o['estimated_prompt_tokens']}/{prov_tok if prov_tok is not None else '-'}"
        lines.append(
            f"| {o['scenario_id']} | {o['status']} | {tok_str} | {raw_str} | "
            f"{guard_str} | {warn_str} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 (pass/warn), 2 (strict block), or 1 (error)."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "bench":
        report = run_synthetic_benchmark(iterations=args.iterations, tier=args.tier)
        payload = report.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(_format_bench_table(payload))
        ok = (
            report.f1 == 1.0
            and report.false_positive_rate == 0.0
            and report.exact_matches == report.total_cases
            and report.missing_violation_codes == 0
            and report.unexpected_violation_codes == 0
            and report.missing_warnings == 0
            and report.unexpected_warnings == 0
        )
        return 0 if ok else 1

    if args.command == "verify":
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        turn = TurnInput.from_dict(raw)
        verifier = ComplianceVerifier(
            mode=EnforcementMode(args.mode),
            gates=strict_repo_gates(args.workspace) if args.workspace else None,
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
            workspace_root=args.workspace,
        )
        server.serve()
        return 0

    if args.command == "eval":
        client: MockLLMClient | OllamaClient | OpenAICompatibleClient
        if args.mock:
            client = MockLLMClient()
        elif args.provider == "ollama":
            client = OllamaClient(base_url=args.base_url, model=args.model, num_ctx=args.num_ctx)
        else:
            client = OpenAICompatibleClient(base_url=args.base_url, model=args.model)
        eval_report = run_eval_harness(
            client=client,
            max_retries=args.max_retries,
            real_context=args.real_context,
            rule_placement=args.rule_placement,
            seed=args.seed,
            configured_num_ctx=args.num_ctx,
        )
        payload = eval_report.to_dict()
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(_format_eval_table(payload))
        return 0

    if args.command == "hook":
        if args.hook_host == "antigravity":
            raw_text = (
                Path(args.input).read_text(encoding="utf-8") if args.input else sys.stdin.read()
            )
            try:
                hook_payload = json.loads(raw_text) if raw_text.strip() else {}
            except json.JSONDecodeError:
                print("{}")
                return 0
            if not isinstance(hook_payload, dict):
                print("{}")
                return 0
            if args.payload_log:
                p_log = Path(args.payload_log)
                p_log.parent.mkdir(parents=True, exist_ok=True)
                with p_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(hook_payload) + "\n")
            result = run_antigravity_stop_hook(
                hook_payload,
                mode=EnforcementMode(args.mode),
                max_blocks=args.max_blocks,
                audit_log_path=args.log,
            )
            print(json.dumps(result.output))
            return 0
        return 1

    if args.command == "read-pdf":
        try:
            if args.pages:
                start_p, end_p = parse_page_range(args.pages)
            else:
                start_p, end_p = 1, None
            pdf_res = read_pdf_pages(
                args.path,
                start_page=start_p,
                end_page=end_p,
                max_pages=args.max_pages,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(pdf_res.format_output())
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
