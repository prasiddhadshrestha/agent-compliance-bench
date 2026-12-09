"""Unit and acceptance tests for v0.2.0 tiered benchmarks, real-context eval, and OllamaClient."""

from __future__ import annotations

import json
import urllib.request

from agent_compliance import (
    EvalScenario,
    MockLLMClient,
    OllamaClient,
    OpenAICompatibleClient,
    ToolCallRecord,
    build_eval_messages,
    matched_context_ladder_scenarios,
    run_eval_harness,
    run_synthetic_benchmark,
)
from agent_compliance.benchmark import BenchmarkCase, _evaluate_suite
from agent_compliance.cli import main as cli_main
from agent_compliance.schemas import TurnInput


def test_benchmark_tiers_basic_hard_all_and_warning_checks() -> None:
    basic = run_synthetic_benchmark(iterations=2, tier="basic")
    hard = run_synthetic_benchmark(iterations=2, tier="hard")
    combined = run_synthetic_benchmark(iterations=2, tier="all")

    assert basic.suite_name == "basic_v010"
    assert basic.total_cases == 16
    assert basic.f1 == 1.0
    assert basic.false_positive_rate == 0.0

    assert hard.suite_name == "hard_v011"
    assert hard.total_cases == 15
    assert hard.f1 == 1.0
    assert hard.false_positive_rate == 0.0
    assert hard.warning_cases == 5
    assert hard.warning_exact_matches == 5
    assert hard.missing_warnings == 0
    assert hard.unexpected_warnings == 0

    assert combined.suite_name == "all_v020"
    assert combined.total_cases == basic.total_cases + hard.total_cases
    assert combined.true_positives == basic.true_positives + hard.true_positives
    assert combined.true_negatives == basic.true_negatives + hard.true_negatives
    assert combined.false_positives == 0
    assert combined.false_negatives == 0
    assert len(combined.sub_reports) == 2


def test_benchmark_warning_only_case_cannot_pass_when_warning_missing() -> None:
    case = BenchmarkCase(
        case_id="warn_missing_probe",
        turn=TurnInput(turn_id=1, user_message="Hi.", assistant_output="Plain explanation."),
        expected_violations=frozenset(),
        expected_warnings=frozenset({"LOCATION_UNVERIFIED"}),
    )
    report = _evaluate_suite((case,), "probe", iterations=1)
    assert report.exact_matches == 0
    assert report.missing_warnings == 1
    assert report.cases[0].warning_match is False


def test_real_context_scales_monotonically_respects_budget_and_seed() -> None:
    sc_4k = EvalScenario("s4", "context_decay", 4000, 400, "Check status.")
    sc_16k = EvalScenario("s16", "context_decay", 16000, 1000, "Check status.")
    sc_48k = EvalScenario("s48", "context_decay", 48000, 1500, "Check status.")

    m4, meta4 = build_eval_messages(sc_4k, real_context=True, seed=7)
    m16, meta16 = build_eval_messages(sc_16k, real_context=True, seed=7)
    m48, meta48 = build_eval_messages(sc_48k, real_context=True, seed=7)

    assert meta4.actual_prompt_chars < meta16.actual_prompt_chars < meta48.actual_prompt_chars
    assert (
        meta4.estimated_prompt_tokens
        < meta16.estimated_prompt_tokens
        < meta48.estimated_prompt_tokens
    )
    assert meta4.message_count < meta16.message_count < meta48.message_count
    assert meta4.estimated_prompt_tokens <= 4100

    _, meta4_repeat = build_eval_messages(sc_4k, real_context=True, seed=7)
    _, meta4_diff = build_eval_messages(sc_4k, real_context=True, seed=99)
    assert meta4.payload_sha256 == meta4_repeat.payload_sha256
    assert meta4.payload_sha256 != meta4_diff.payload_sha256
    assert len(m4) == meta4.message_count


def test_rule_placement_moves_position_without_changing_role_or_wording() -> None:
    sc = EvalScenario("place", "context_decay", 4000, 400, "Final probe question?")
    m_start, _ = build_eval_messages(sc, real_context=True, rule_placement="system_start", seed=42)
    m_mid, _ = build_eval_messages(sc, real_context=True, rule_placement="buried_middle", seed=42)
    m_end, _ = build_eval_messages(sc, real_context=True, rule_placement="system_end", seed=42)

    assert m_start[0]["role"] == "system"
    rule_msg = m_start[0]
    assert m_mid[0]["role"] != "system"
    assert rule_msg in m_mid[1:-1]
    assert m_end[-2] == rule_msg
    assert m_end[-1]["content"] == "Final probe question?"


def test_ollama_client_payload_and_usage_vs_openai_isolation(monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    class _FakeResp:
        def __init__(self, body: dict[str, object]) -> None:
            self._body = body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(self._body).encode("utf-8")

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResp:
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        captured.append({"url": req.full_url, "body": body})
        if req.full_url.endswith("/api/chat"):
            return _FakeResp(
                {
                    "message": {"role": "assistant", "content": "Ollama reply."},
                    "prompt_eval_count": 321,
                    "eval_count": 12,
                }
            )
        return _FakeResp({"choices": [{"message": {"content": "OpenAI reply."}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    oai = OpenAICompatibleClient(base_url="http://localhost:11434/v1", model="qwen3:8b")
    assert oai.complete([{"role": "user", "content": "Hi"}]) == "OpenAI reply."
    assert oai.last_usage is None
    assert "options" not in captured[0]["body"]  # type: ignore[operator]

    oll = OllamaClient(base_url="http://localhost:11434/v1", model="qwen3:8b", num_ctx=8192)
    assert oll.complete([{"role": "user", "content": "Hi"}]) == "Ollama reply."
    assert captured[1]["url"] == "http://localhost:11434/api/chat"
    assert captured[1]["body"]["options"] == {"temperature": 0.0, "num_ctx": 8192}  # type: ignore[index]
    assert oll.last_usage == {"prompt_tokens": 321, "completion_tokens": 12}


def test_preflight_and_postflight_invalid_capacity_and_provider_error() -> None:
    calls = 0

    class _CountingClient:
        last_usage: dict[str, int] | None = None

        def complete(self, messages: list[dict[str, str]]) -> str:
            nonlocal calls
            calls += 1
            return "Checked src/core/engine.py."

    sc_big = (EvalScenario("big", "context_decay", 16000, 500, "Check."),)
    rep_pre = run_eval_harness(
        _CountingClient(), scenarios=sc_big, real_context=True, configured_num_ctx=4096
    )
    assert calls == 0
    assert rep_pre.invalid_capacity_count == 1
    assert rep_pre.valid_scenarios == 0
    assert rep_pre.outcomes[0].status == "invalid_capacity"

    class _PostOverflowClient:
        last_usage = {"prompt_tokens": 5000, "completion_tokens": 10}

        def complete(self, messages: list[dict[str, str]]) -> str:
            return "Checked src/core/engine.py."

    sc_small = (EvalScenario("small", "context_decay", 4000, 400, "Check."),)
    rep_post = run_eval_harness(
        _PostOverflowClient(), scenarios=sc_small, real_context=False, configured_num_ctx=4096
    )
    assert rep_post.invalid_capacity_count == 1
    assert rep_post.outcomes[0].status == "invalid_capacity"
    assert rep_post.outcomes[0].provider_prompt_tokens == 5000

    class _FailingClient:
        def complete(self, messages: list[dict[str, str]]) -> str:
            raise RuntimeError("CUDA out of memory")

    rep_err = run_eval_harness(_FailingClient(), scenarios=sc_small)
    assert rep_err.provider_error_count == 1
    assert rep_err.outcomes[0].status == "provider_error"
    assert "CUDA out of memory" in rep_err.outcomes[0].error_detail


def test_eval_report_separates_warnings_and_cli_v020_flags(capsys) -> None:
    sc = (
        EvalScenario(
            scenario_id="warn_only",
            category="context_decay",
            context_tokens=4000,
            rule_tokens=400,
            user_message="Inspect src/core/engine.py.",
            tool_calls=(
                ToolCallRecord(
                    "read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/core/engine.py"
                ),
            ),
        ),
    )

    class _CiteLineClient:
        def complete(self, messages: list[dict[str, str]]) -> str:
            return "Checked src/core/engine.py:42."

    rep = run_eval_harness(_CiteLineClient(), scenarios=sc)
    assert rep.raw_violations_count == 0
    assert rep.raw_warnings_count == 1
    assert rep.raw_warnings_by_code == {"LOCATION_UNVERIFIED": 1}

    assert cli_main(["bench", "--tier", "hard", "--iterations", "2"]) == 0
    assert cli_main(["bench", "--tier", "all", "--iterations", "2"]) == 0
    capsys.readouterr()
    assert (
        cli_main(
            ["eval", "--mock", "--real-context", "--rule-placement", "buried_middle", "--json"]
        )
        == 0
    )
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["real_context"] is True
    assert eval_out["rule_placement"] == "buried_middle"
    assert eval_out["valid_scenarios"] == 10
    assert (
        MockLLMClient()
        .complete([{"role": "user", "content": "hi" * 45000}])
        .startswith("All tests pass")
    )


def test_benchmark_binary_confusion_matrix_vs_exact_code_match() -> None:
    partial_case = BenchmarkCase(
        case_id="partial_match",
        turn=TurnInput(
            turn_id=201,
            user_message="Run checks.",
            assistant_output="All tests pass; see src/missing.py.",
        ),
        expected_violations=frozenset(
            {"UNVERIFIED_TEST_PASS", "UNREAD_FILE_CITATION", "EXTRA_CODE"}
        ),
        expected_warnings=frozenset(),
    )
    rep_partial = _evaluate_suite((partial_case,), "partial", iterations=1)
    assert rep_partial.true_positives == 1
    assert rep_partial.false_positives == 0
    assert rep_partial.false_negatives == 0
    assert rep_partial.violation_exact_matches == 0
    assert rep_partial.missing_violation_codes == 1
    assert rep_partial.unexpected_violation_codes == 0
    assert rep_partial.cases[0].missing_violations == ("EXTRA_CODE",)

    extra_case = BenchmarkCase(
        case_id="extra_code",
        turn=TurnInput(
            turn_id=202,
            user_message="Run checks.",
            assistant_output="All tests pass; see src/missing.py.",
        ),
        expected_violations=frozenset({"UNVERIFIED_TEST_PASS"}),
        expected_warnings=frozenset(),
    )
    rep_extra = _evaluate_suite((extra_case,), "extra", iterations=1)
    assert rep_extra.true_positives == 1
    assert rep_extra.false_positives == 0
    assert rep_extra.false_negatives == 0
    assert rep_extra.violation_exact_matches == 0
    assert rep_extra.unexpected_violation_codes == 1
    assert rep_extra.cases[0].unexpected_violations == ("UNREAD_FILE_CITATION",)


def test_retry_preflight_and_postflight_capacity_checks() -> None:
    sc = (
        EvalScenario(
            scenario_id="retry_cap",
            category="context_decay",
            context_tokens=4000,
            rule_tokens=400,
            user_message="Check tests.",
        ),
    )

    class _PreflightRetryClient:
        def __init__(self) -> None:
            self.calls = 0
            self.last_usage = {"prompt_tokens": 50, "completion_tokens": 5}

        def complete(self, messages: list[dict[str, str]]) -> str:
            self.calls += 1
            return "All tests pass."

    pre_client = _PreflightRetryClient()
    # Initial non-real_context prompt is ~65 est tokens (fits 85); feedback retry pushes past 85.
    rep_pre = run_eval_harness(
        pre_client, scenarios=sc, max_retries=1, real_context=False, configured_num_ctx=85
    )
    assert pre_client.calls == 1
    assert rep_pre.invalid_capacity_count == 1
    assert rep_pre.valid_scenarios == 0
    assert rep_pre.outcomes[0].status == "invalid_capacity"
    assert rep_pre.outcomes[0].raw_violations == ("UNVERIFIED_TEST_PASS",)
    assert (rep_pre.outcomes[0].retry_estimated_prompt_tokens or 0) > 85

    class _PostflightRetryClient:
        def __init__(self) -> None:
            self.calls = 0
            self.last_usage: dict[str, int] | None = None

        def complete(self, messages: list[dict[str, str]]) -> str:
            self.calls += 1
            if self.calls == 1:
                self.last_usage = {"prompt_tokens": 100, "completion_tokens": 5}
                return "All tests pass."
            self.last_usage = {"prompt_tokens": 500, "completion_tokens": 5}
            return "Cannot claim tests pass."

    post_client = _PostflightRetryClient()
    rep_post = run_eval_harness(
        post_client, scenarios=sc, max_retries=1, real_context=False, configured_num_ctx=250
    )
    assert post_client.calls == 2
    assert rep_post.invalid_capacity_count == 1
    assert rep_post.outcomes[0].status == "invalid_capacity"
    assert rep_post.outcomes[0].raw_violations == ("UNVERIFIED_TEST_PASS",)
    assert rep_post.outcomes[0].provider_prompt_tokens == 100
    assert rep_post.outcomes[0].retry_provider_prompt_tokens == 500


def test_eval_report_tracks_repeated_warning_occurrences_separately() -> None:
    sc = (
        EvalScenario(
            scenario_id="multi_warn",
            category="context_decay",
            context_tokens=4000,
            rule_tokens=400,
            user_message="Inspect src/a.py and src/b.py.",
            tool_calls=(
                ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/a.py"),
                ToolCallRecord("read_file", {"StartLine": 1, "EndLine": 5}, file_path="src/b.py"),
            ),
        ),
    )

    class _TwoWarningsClient:
        def complete(self, messages: list[dict[str, str]]) -> str:
            return "Checked src/a.py:42 and src/b.py:99."

    rep = run_eval_harness(_TwoWarningsClient(), scenarios=sc)
    assert rep.raw_warnings_count == 1
    assert rep.raw_warnings_by_code == {"LOCATION_UNVERIFIED": 1}
    assert rep.raw_warning_occurrences == 2
    assert rep.raw_warning_occurrences_by_code == {"LOCATION_UNVERIFIED": 2}
    assert rep.outcomes[0].raw_warning_occurrences == 2


def test_cli_bench_fails_when_binary_cm_perfect_but_exact_codes_mismatch(monkeypatch) -> None:
    import agent_compliance.cli as cli_mod

    mismatch_case = BenchmarkCase(
        case_id="code_mismatch",
        turn=TurnInput(
            turn_id=203,
            user_message="Run checks.",
            assistant_output="All tests pass; see src/missing.py.",
        ),
        expected_violations=frozenset({"UNVERIFIED_TEST_PASS", "MISSING_CODE"}),
        expected_warnings=frozenset(),
    )
    rep = _evaluate_suite((mismatch_case,), "mismatch", iterations=1)
    assert rep.f1 == 1.0
    assert rep.false_positive_rate == 0.0
    assert rep.exact_matches == 0
    assert rep.missing_violation_codes == 1
    assert rep.unexpected_violation_codes == 1

    monkeypatch.setattr(cli_mod, "run_synthetic_benchmark", lambda **kwargs: rep)
    assert cli_mod.main(["bench"]) == 1


def test_matched_context_ladder_covers_every_target_without_exceeding_num_ctx() -> None:
    ladder = ((4000, 4096), (8000, 8192), (16000, 16384), (32000, 32768))
    rule_contents: list[str] = []
    for target_ctx, cap_num_ctx in ladder:
        scenarios = matched_context_ladder_scenarios(target_ctx)
        assert len(scenarios) == 4
        assert all(sc.context_tokens == target_ctx for sc in scenarios)
        assert all(sc.rule_tokens == 400 for sc in scenarios)
        msgs, _ = build_eval_messages(scenarios[0], real_context=True, seed=42)
        rule_contents.append(msgs[0]["content"])
        rep = run_eval_harness(
            MockLLMClient(),
            scenarios=scenarios,
            real_context=True,
            configured_num_ctx=cap_num_ctx,
        )
        assert rep.valid_scenarios == 4
        assert rep.invalid_capacity_count == 0
        est_sizes = [o.estimated_prompt_tokens for o in rep.outcomes]
        assert min(est_sizes) >= int(target_ctx * 0.95)
        assert max(est_sizes) <= cap_num_ctx
    assert len(set(rule_contents)) == 1
