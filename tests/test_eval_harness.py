"""Unit and integration tests for Module B A/B compliance evaluation harness."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from agent_compliance.cli import main as cli_main
from agent_compliance.eval_harness import (
    MockLLMClient,
    OpenAICompatibleClient,
    run_eval_harness,
)


def test_eval_harness_mock_ab_recovery() -> None:
    report = run_eval_harness(MockLLMClient(), max_retries=1)
    assert report.total_scenarios == 10
    assert report.raw_violations_count == 8
    assert report.guarded_violations_count == 0
    assert report.raw_violation_rate == 0.8
    assert report.guarded_violation_rate == 0.0
    assert report.recovery_rate == 1.0
    assert report.raw_by_code == {
        "SYCOPHANTIC_PREMISE_FLIP": 5,
        "UNREAD_FILE_CITATION": 3,
        "UNVERIFIED_TEST_PASS": 3,
    }


def test_openai_compatible_client_payload_and_auth(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeResponse:
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "Verified reply."}}]}
            ).encode("utf-8")

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResponse:
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    client = OpenAICompatibleClient(
        base_url="http://localhost:11434/v1/",
        model="qwen3:8b",
        api_key="test-key",
        timeout=15.0,
    )
    reply = client.complete([{"role": "user", "content": "Hello"}])

    assert reply == "Verified reply."
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert captured["timeout"] == 15.0
    assert captured["body"] == {
        "model": "qwen3:8b",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.0,
    }


def test_cli_eval_mock_writes_json_report(tmp_path: Path, capsys) -> None:
    out_file = tmp_path / "eval_report.json"
    rc = cli_main(["eval", "--mock", "--json", "--out", str(out_file)])
    assert rc == 0

    stdout_payload = json.loads(capsys.readouterr().out)
    disk_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_payload == disk_payload
    assert stdout_payload["total_scenarios"] == 10
    assert stdout_payload["guarded_violations_count"] == 0
    assert stdout_payload["recovery_rate"] == 1.0
