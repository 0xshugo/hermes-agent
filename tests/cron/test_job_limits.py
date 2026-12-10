"""A stored cron limit stops a real agent loop with synthetic provider responses."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run_agent
from cron import scheduler
from cron.job_definition import merge_job_definition
from cron.jobs import create_job, get_job, update_job


def _response(*, tools=(), usage=60):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=None if tools else "completed report", tool_calls=tools),
            finish_reason="tool_calls" if tools else "stop",
        )],
        model="test/model",
        usage=None if usage is None else {"prompt_tokens": usage - 10, "completion_tokens": 10},
    )


@pytest.mark.parametrize(
    "limits, usage, invalid_first, expected_ok, expected_calls, reason",
    [
        ({"max_turns": 1}, 60, False, False, 1, "max_turns reached (1/1"),
        ({"max_turns": 1}, None, True, False, 1, "max_turns reached (1/1"),
        ({"max_tokens": 120}, 60, False, False, 2, "max_tokens reached (120/120"),
        ({"max_tokens": 1}, 60, False, False, 1, "max_tokens reached (60/1"),
        ({"max_tokens": 120}, None, False, False, 1, "usage was unavailable"),
        ({"max_turns": 2, "max_tokens": 121}, 60, False, True, 2, None),
        ({}, 60, False, True, 2, None),
    ],
)
def test_cron_stops_at_model_limits(monkeypatch, cron_owner, caplog, limits, usage, invalid_first,
                                    expected_ok, expected_calls, reason):
    init_agent = run_agent.AIAgent.__init__
    tool = SimpleNamespace(
        id="test-call", type="function",
        function=SimpleNamespace(name="test_tool", arguments="{}"),
    )
    first = _response(tools=[tool], usage=usage)
    if invalid_first:
        first.choices.clear()
    provider = Mock(side_effect=[first, _response(usage=usage)])
    monkeypatch.setattr("agent.turn_recovery.interruptible_backoff_sleep", lambda *a, **kw: None)
    summary = Mock(return_value="unexpected fallback")
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", Mock(return_value=Mock(spec=["close", "base_url"])))
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda *a, **kw: [{
        "type": "function", "function": {"name": "test_tool", "parameters": {"type": "object"}},
    }])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", lambda *a, **kw: {})
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kwargs: {
        "provider": "openai-compat", "model": "test/model",
        "base_url": "https://example.invalid/v1", "api_key": "fixture",
    })

    def construct_agent(agent, **kwargs):
        init_agent(agent, **kwargs)
        agent._disable_streaming = True
        agent._interruptible_api_call = provider
        agent._handle_max_iterations = summary
        agent.compression_enabled = False

    monkeypatch.setattr(run_agent.AIAgent, "__init__", construct_agent)
    job = create_job(prompt="finish the report", schedule="0 8 * * *", **limits)
    ok, output, final, error = scheduler.run_job(job)

    assert ok is expected_ok, error
    assert provider.call_count == expected_calls
    summary.assert_not_called()
    if expected_ok:
        assert final == "completed report"
    else:
        assert reason in error
        assert reason in output
        assert reason in caplog.text
    audit = json.loads(scheduler._usage_audit_path().read_text().splitlines()[-1])
    assert audit["total_tokens"] == (usage or 0) * expected_calls
    assert audit["error"] == error


def test_cli_edits_and_imports_limits():
    import argparse

    from hermes_cli.cron import cron_edit
    from hermes_cli.subcommands.cron import build_cron_parser

    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(), cmd_cron=None)
    job_id = create_job(prompt="report", schedule="0 8 * * *", max_turns=4)["id"]

    def edit(*args):
        return cron_edit(parser.parse_args(["cron", "edit", job_id, *args]))

    assert edit("--max-tokens", "1000") == 0
    job = get_job(job_id)
    assert (job["max_turns"], job["max_tokens"]) == (4, 1000)
    assert edit("--max-tokens", "") == 0
    assert get_job(job_id).get("max_tokens") is None
    with pytest.raises(ValueError, match="max_turns must be a positive integer"):
        update_job(job_id, {"max_turns": True})
    assert get_job(job_id)["max_turns"] == 4

    restored = merge_job_definition(get_job(job_id), job)
    assert (restored["max_turns"], restored["max_tokens"]) == (4, 1000)
