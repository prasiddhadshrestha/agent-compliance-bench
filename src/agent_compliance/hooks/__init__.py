"""Host lifecycle hook adapters for deterministic compliance auditing."""

from agent_compliance.hooks.antigravity import (
    AntigravityStopResult,
    extract_exit_code,
    parse_antigravity_arg,
    parse_antigravity_transcript,
    run_antigravity_stop_hook,
)
from agent_compliance.hooks.base import (
    HookDecision,
    evaluate_hook_turn,
    format_violation_feedback,
)

__all__ = [
    "AntigravityStopResult",
    "HookDecision",
    "evaluate_hook_turn",
    "extract_exit_code",
    "format_violation_feedback",
    "parse_antigravity_arg",
    "parse_antigravity_transcript",
    "run_antigravity_stop_hook",
]
