from __future__ import annotations

from pathlib import Path

from gbt_skill.replay_runner import ReplayRunner, _heuristic_verification, _resolve_analysis_model, build_initial_replay_prompt


def make_request(tmp_path: Path) -> dict:
    return {
        "job_id": "job-replay-1",
        "task": "Fix the failing repo test by editing the correct source file and rerunning verification.",
        "failure_reason": "patched the wrong file",
        "failure_index": 1,
        "diagnosis": "The previous run edited src/wrong.py instead of the file referenced by the traceback.",
        "repaired_macro": {
            "title": "Patch the real target file",
            "detail": "Open the file from the traceback, apply the minimal change, and rerun pytest.",
            "next_actions": ["read the referenced file", "edit the minimal lines", "rerun pytest"],
            "tool_hints": ["bash", "read", "edit"],
        },
        "original_events": [
            {"tool_name": "bash", "args": {"command": "pytest tests/test_repo.py -q"}, "result": "src/repo.py failed"},
            {"tool_name": "read", "args": {"file_path": "src/wrong.py"}, "result": "opened wrong file"},
        ],
        "original_metadata": {
            "session_key": "agent:main:main",
            "workspace_dir": str(tmp_path),
        },
        "state_dir": str(tmp_path / "state"),
        "request_path": str(tmp_path / "request.json"),
        "analysis_model": "gpt-5.4-mini",
    }


def test_build_initial_replay_prompt_includes_failure_context(tmp_path: Path) -> None:
    prompt = build_initial_replay_prompt(make_request(tmp_path))
    assert "patched the wrong file" in prompt
    assert "Patch the real target file" in prompt
    assert "Original failed trajectory summary" in prompt
    assert "tool=bash" in prompt


def test_resolve_analysis_model_inherits_openai_runtime_model() -> None:
    assert _resolve_analysis_model("openai/gpt-5.4") == "gpt-5.4"
    assert _resolve_analysis_model("gpt-5.4") == "gpt-5.4"
    assert _resolve_analysis_model("anthropic/claude-sonnet-4") == ""


def test_replay_runner_retries_until_verified_success(monkeypatch, tmp_path: Path) -> None:
    runner = ReplayRunner(make_request(tmp_path))
    prompts: list[str] = []
    attempts = [
        {
            "attempt_index": 1,
            "completed_run": True,
            "runtime_model": "openai/gpt-5.4",
            "events": [
                {"tool_name": "read", "args": {"file_path": "src/wrong.py"}, "result": "", "error": "wrong file"},
            ],
            "transcript_messages": [{"role": "assistant", "text": "I think I fixed it."}],
            "final_text": "I think I fixed it.",
            "session_id": "sess-1",
            "session_key": "agent:main:gbt-replay:1",
            "stop_reason": "stop",
            "transcript_path": str(tmp_path / "attempt-1.jsonl"),
        },
        {
            "attempt_index": 2,
            "completed_run": True,
            "runtime_model": "openai/gpt-5.4",
            "events": [
                {"tool_name": "read", "args": {"file_path": "src/repo.py"}, "result": "opened real target", "error": ""},
                {"tool_name": "bash", "args": {"command": "pytest tests/test_repo.py -q"}, "result": "1 passed", "error": ""},
            ],
            "transcript_messages": [{"role": "assistant", "text": "The test now passes."}],
            "final_text": "The test now passes.",
            "session_id": "sess-2",
            "session_key": "agent:main:gbt-replay:2",
            "stop_reason": "stop",
            "transcript_path": str(tmp_path / "attempt-2.jsonl"),
        },
    ]
    verifications = [
        {
            "success": False,
            "failure_reason": "The attempt still edited the wrong file.",
            "blocking_step_index": 0,
            "blocking_tool_name": "read",
            "evidence": ["read src/wrong.py"],
            "repair_prompt_addendum": "Read the traceback-targeted file before editing anything.",
        },
        {
            "success": True,
            "failure_reason": "",
            "blocking_step_index": 1,
            "blocking_tool_name": "",
            "evidence": ["pytest returned 1 passed"],
            "repair_prompt_addendum": "",
        },
    ]

    def fake_run(prompt: str, attempt_index: int) -> dict:
        prompts.append(prompt)
        return attempts[attempt_index - 1]

    def fake_verify(attempt: dict, _model: str) -> dict:
        return verifications[attempt["attempt_index"] - 1]

    monkeypatch.setattr(runner, "_run_openclaw_attempt", fake_run)
    monkeypatch.setattr(runner, "_verify_attempt", fake_verify)

    result = runner.run()
    assert result["success"] is True
    assert len(result["attempts"]) == 2
    assert result["runtime_model"] == "openai/gpt-5.4"
    assert "Previous replay attempt failed." in prompts[1]
    assert "Read the traceback-targeted file before editing anything." in prompts[1]


def test_heuristic_verification_rejects_tool_errors(tmp_path: Path) -> None:
    request = make_request(tmp_path)
    failed = _heuristic_verification(
        request,
        {
            "completed_run": True,
            "stop_reason": "stop",
            "events": [{"tool_name": "edit", "error": "permission denied"}],
            "final_text": "Done.",
        },
    )
    succeeded = _heuristic_verification(
        request,
        {
            "completed_run": True,
            "stop_reason": "stop",
            "events": [{"tool_name": "bash", "error": "", "result": "1 passed"}],
            "final_text": "The task is complete.",
        },
    )
    assert failed["success"] is False
    assert succeeded["success"] is True
