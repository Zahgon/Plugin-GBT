from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .llm import ModelClient, resolve_analysis_model_name


DEFAULT_MAX_ATTEMPTS = 3


def _safe_string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _truncate(text: str, limit: int = 1200) -> str:
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return stripped[: limit - 3].rstrip() + "..."


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_observation(event: dict[str, Any]) -> str:
    return _safe_string(event.get("result") or event.get("observation") or event.get("output") or event.get("error"))


def _resolve_analysis_model(raw: Any) -> str:
    return resolve_analysis_model_name(_safe_string(raw))


def _summarize_original_events(events: list[dict[str, Any]], limit: int = 8) -> list[str]:
    lines: list[str] = []
    for index, event in enumerate(events[:limit], start=1):
        tool_name = _safe_string(event.get("tool_name") or event.get("name") or event.get("tool") or "unknown")
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        resource = ""
        for key in ("path", "file_path", "url", "command", "cwd"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                resource = value.strip()
                break
        observation = _truncate(_flatten_observation(event), 180)
        error = _safe_string(event.get("error"))
        line = f"{index}. tool={tool_name}"
        if resource:
            line += f" resource={resource}"
        if observation:
            line += f" observation={observation}"
        if error:
            line += f" error={_truncate(error, 160)}"
        lines.append(line)
    return lines


def _render_attempt_events(events: list[dict[str, Any]], limit: int = 12) -> list[str]:
    lines: list[str] = []
    for index, event in enumerate(events[:limit], start=1):
        tool_name = _safe_string(event.get("tool_name") or "unknown")
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        resource = ""
        for key in ("path", "file_path", "url", "command", "cwd"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                resource = value.strip()
                break
        observation = _truncate(_flatten_observation(event), 180)
        error = _safe_string(event.get("error"))
        status = "error" if error else "ok"
        line = f"{index}. tool={tool_name} status={status}"
        if resource:
            line += f" resource={resource}"
        if observation:
            line += f" observation={observation}"
        if error:
            line += f" error={_truncate(error, 160)}"
        lines.append(line)
    return lines


def build_initial_replay_prompt(request: dict[str, Any]) -> str:
    repaired_macro = request.get("repaired_macro") if isinstance(request.get("repaired_macro"), dict) else {}
    original_events = request.get("original_events") if isinstance(request.get("original_events"), list) else []
    original_lines = _summarize_original_events(
        [item for item in original_events if isinstance(item, dict)],
        limit=8,
    )
    repaired_title = _safe_string(repaired_macro.get("title") or "Repair the blocked macro and complete the task.")
    repaired_detail = _safe_string(repaired_macro.get("detail") or repaired_macro.get("description"))
    repaired_actions = repaired_macro.get("next_actions") if isinstance(repaired_macro.get("next_actions"), list) else []
    repaired_hints = repaired_macro.get("tool_hints") if isinstance(repaired_macro.get("tool_hints"), list) else []

    sections = [
        "You are running a silent OpenClaw self-evolve replay.",
        "Your job is to reproduce the prior blocker, localize the exact failing step, repair it in the real workspace, and finish the task successfully.",
        "Do not stop at diagnosis. Make the minimal concrete fix, verify the outcome with tools, and only then finish.",
        "",
        f"Task: {_safe_string(request.get('task'))}",
        f"Original failure reason: {_safe_string(request.get('failure_reason') or 'unknown')}",
        f"Failure macro index: {int(request.get('failure_index') or 0)}",
        f"GBT diagnosis hint: {_safe_string(request.get('diagnosis') or 'none')}",
        f"Repaired macro intent: {repaired_title}",
    ]
    if repaired_detail:
        sections.append(f"Repaired macro detail: {repaired_detail}")
    if repaired_hints:
        sections.append("Suggested tool hints: " + ", ".join(str(item) for item in repaired_hints[:6]))
    if repaired_actions:
        sections.append("Suggested next actions: " + "; ".join(str(item) for item in repaired_actions[:6]))
    if original_lines:
        sections.append("")
        sections.append("Original failed trajectory summary:")
        sections.extend(original_lines)
    sections.extend(
        [
            "",
            "Execution requirements:",
            "- Re-check assumptions against the current environment before editing.",
            "- When a tool result disproves the diagnosis hint, adapt using the new evidence instead of repeating the same mistake.",
            "- Before you finish, run the shortest concrete verification available for this task.",
            "- Keep the final answer concise and factual.",
        ]
    )
    return "\n".join(sections).strip()


def _verification_messages(
    request: dict[str, Any],
    attempt: dict[str, Any],
) -> list[dict[str, str]]:
    event_lines = _render_attempt_events(
        [item for item in attempt.get("events", []) if isinstance(item, dict)],
        limit=14,
    )
    transcript_messages = attempt.get("transcript_messages") if isinstance(attempt.get("transcript_messages"), list) else []
    transcript_lines: list[str] = []
    for item in transcript_messages[:16]:
        if not isinstance(item, dict):
            continue
        role = _safe_string(item.get("role") or "unknown")
        prefix = role
        if role == "toolResult":
            tool_name = _safe_string(item.get("tool_name") or "unknown")
            prefix = f"toolResult:{tool_name}"
        text = _truncate(_safe_string(item.get("text")), 220)
        if text:
            transcript_lines.append(f"{prefix}: {text}")

    user_message = "\n".join(
        [
            f"Task: {_safe_string(request.get('task'))}",
            f"Original failure reason: {_safe_string(request.get('failure_reason') or 'unknown')}",
            f"GBT diagnosis: {_safe_string(request.get('diagnosis') or 'none')}",
            f"Attempt stop reason: {_safe_string(attempt.get('stop_reason') or 'unknown')}",
            f"Attempt runtime model: {_safe_string(attempt.get('runtime_model') or 'unknown')}",
            f"Attempt final text: {_safe_string(attempt.get('final_text') or '')}",
            "",
            "Tool evidence:",
            *event_lines,
            "",
            "Transcript excerpts:",
            *transcript_lines,
            "",
            "Return strict JSON with keys:",
            '{"success": bool, "failure_reason": str, "blocking_step_index": int, "blocking_tool_name": str, "evidence": [str], "repair_prompt_addendum": str}',
            "Mark success true only if the transcript shows the task was actually completed in the real environment, not merely claimed.",
        ]
    ).strip()
    return [
        {
            "role": "system",
            "content": "You verify silent OpenClaw replay attempts. Be strict and evidence-based. Return JSON only.",
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]


def _heuristic_verification(request: dict[str, Any], attempt: dict[str, Any]) -> dict[str, Any]:
    error_text = _safe_string(attempt.get("error") or attempt.get("failure_reason"))
    final_text = _safe_string(attempt.get("final_text"))
    events = [item for item in attempt.get("events", []) if isinstance(item, dict)]
    failed_event = next((event for event in events if _safe_string(event.get("error"))), None)
    success = bool(
        attempt.get("completed_run")
        and _safe_string(attempt.get("stop_reason")) == "stop"
        and not error_text
        and failed_event is None
        and final_text
    )
    return {
        "success": success,
        "failure_reason": error_text
        or (_safe_string(failed_event.get("error")) if failed_event else "")
        or _safe_string(request.get("failure_reason"))
        or "replay attempt did not show a concrete successful completion",
        "blocking_step_index": max(0, len(events) - 1),
        "blocking_tool_name": _safe_string(failed_event.get("tool_name")) if failed_event else "",
        "evidence": [_truncate(final_text, 180)] if final_text else [],
        "repair_prompt_addendum": "Reproduce the blocker with tools, inspect the concrete failing resource, apply the minimal correction, and verify the task outcome before answering.",
    }


class ReplayRunner:
    def __init__(self, request: dict[str, Any], *, client: ModelClient | None = None) -> None:
        self.request = request
        self.client = client or ModelClient()
        self.state_dir = Path(_safe_string(request.get("state_dir")) or ".").resolve()
        self.request_path = Path(_safe_string(request.get("request_path")) or "")
        self.job_id = _safe_string(request.get("job_id") or "gbt-replay")

    def run(self) -> dict[str, Any]:
        max_attempts = max(1, int(self.request.get("max_attempts") or DEFAULT_MAX_ATTEMPTS))
        analysis_model = _resolve_analysis_model(self.request.get("analysis_model") or self.request.get("model"))
        prompt = build_initial_replay_prompt(self.request)
        attempts: list[dict[str, Any]] = []

        for attempt_index in range(1, max_attempts + 1):
            attempt = self._run_openclaw_attempt(prompt, attempt_index)
            verification = self._verify_attempt(attempt, analysis_model)
            attempt["verification"] = verification
            attempts.append(attempt)
            if verification.get("success") is True:
                return {
                    "success": True,
                    "task": _safe_string(self.request.get("task")),
                    "runtime_model": _safe_string(attempt.get("runtime_model")),
                    "events": attempt.get("events", []),
                    "attempts": attempts,
                    "session_id": _safe_string(attempt.get("session_id")),
                    "session_key": _safe_string(attempt.get("session_key")),
                    "transcript_path": _safe_string(attempt.get("transcript_path")),
                    "final_text": _safe_string(attempt.get("final_text")),
                }
            if attempt_index >= max_attempts:
                break
            prompt = self._build_retry_prompt(prompt, attempt, verification)

        last_attempt = attempts[-1] if attempts else {}
        last_verification = last_attempt.get("verification") if isinstance(last_attempt.get("verification"), dict) else {}
        return {
            "success": False,
            "task": _safe_string(self.request.get("task")),
            "runtime_model": _safe_string(last_attempt.get("runtime_model")),
            "events": last_attempt.get("events", []),
            "attempts": attempts,
            "session_id": _safe_string(last_attempt.get("session_id")),
            "session_key": _safe_string(last_attempt.get("session_key")),
            "transcript_path": _safe_string(last_attempt.get("transcript_path")),
            "final_text": _safe_string(last_attempt.get("final_text")),
            "failure_reason": _safe_string(last_verification.get("failure_reason"))
            or _safe_string(last_attempt.get("failure_reason"))
            or _safe_string(last_attempt.get("error"))
            or "replay did not produce a verified repair",
        }

    def _run_openclaw_attempt(self, prompt: str, attempt_index: int) -> dict[str, Any]:
        prompt_path = self._write_attempt_prompt(prompt, attempt_index)
        script_path = Path(__file__).with_name("openclaw_replay_runner.mjs")
        env = os.environ.copy()
        if not env.get("OPENAI_API_KEY"):
            env_key = self.client.api_key.strip()
            if env_key:
                env["OPENAI_API_KEY"] = env_key
        proc = subprocess.run(
            ["node", str(script_path), "--request", str(self.request_path), "--attempt", str(attempt_index), "--prompt-file", str(prompt_path)],
            cwd=_safe_string(self.request.get("replay_workspace_dir") or self.request.get("replay_cwd")) or None,
            capture_output=True,
            text=True,
            timeout=max(30, int(self.request.get("timeout_sec") or self.request.get("replay_timeout_sec") or 300)),
            env=env,
        )
        if proc.returncode != 0:
            message = proc.stderr.strip() or proc.stdout.strip() or "openclaw replay attempt failed"
            return {
                "attempt_index": attempt_index,
                "completed_run": False,
                "events": [],
                "transcript_messages": [],
                "error": message,
                "failure_reason": message,
                "final_text": "",
                "runtime_model": "",
                "session_id": "",
                "session_key": "",
                "stop_reason": "",
                "transcript_path": "",
            }
        raw = json.loads(proc.stdout.strip() or "{}")
        raw["attempt_index"] = attempt_index
        return raw

    def _verify_attempt(self, attempt: dict[str, Any], model: str) -> dict[str, Any]:
        if not self.client.available or not model:
            return _heuristic_verification(self.request, attempt)
        try:
            result = self.client.complete_json(
                model=model,
                messages=_verification_messages(self.request, attempt),
            )
        except Exception:
            return _heuristic_verification(self.request, attempt)
        verification = {
            "success": bool(result.get("success")),
            "failure_reason": _safe_string(result.get("failure_reason")),
            "blocking_step_index": int(result.get("blocking_step_index") or 0),
            "blocking_tool_name": _safe_string(result.get("blocking_tool_name")),
            "evidence": [str(item) for item in result.get("evidence", [])[:6]] if isinstance(result.get("evidence"), list) else [],
            "repair_prompt_addendum": _safe_string(result.get("repair_prompt_addendum")),
        }
        if verification["success"] is False and not verification["failure_reason"]:
            heuristic = _heuristic_verification(self.request, attempt)
            verification["failure_reason"] = heuristic["failure_reason"]
            if not verification["repair_prompt_addendum"]:
                verification["repair_prompt_addendum"] = heuristic["repair_prompt_addendum"]
        return verification

    def _build_retry_prompt(
        self,
        current_prompt: str,
        attempt: dict[str, Any],
        verification: dict[str, Any],
    ) -> str:
        failure_reason = _safe_string(verification.get("failure_reason") or attempt.get("failure_reason") or attempt.get("error"))
        blocking_tool = _safe_string(verification.get("blocking_tool_name"))
        addendum = _safe_string(verification.get("repair_prompt_addendum"))
        final_text = _safe_string(attempt.get("final_text"))
        lines = [
            current_prompt,
            "",
            "Previous replay attempt failed.",
            f"Failure reason: {failure_reason or 'unknown'}",
        ]
        if blocking_tool:
            lines.append(f"Likely blocking tool: {blocking_tool}")
        if final_text:
            lines.append(f"Previous final answer: {final_text}")
        if addendum:
            lines.append(f"Next debug focus: {addendum}")
        lines.extend(
            [
                "This time, explicitly verify the previously blocked step before finishing.",
                "If the earlier hypothesis was wrong, pivot based on the real tool evidence instead of repeating it.",
            ]
        )
        return "\n".join(lines).strip()

    def _write_attempt_prompt(self, prompt: str, attempt_index: int) -> Path:
        directory = self.state_dir / "self_evolve" / "requests"
        directory.mkdir(parents=True, exist_ok=True)
        prompt_path = directory / f"{self.job_id}-attempt-{attempt_index}.prompt.txt"
        prompt_path.write_text(prompt + "\n", encoding="utf-8")
        return prompt_path


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        raise SystemExit("usage: python -m gbt_skill.replay_runner <request-path>")
    request_path = Path(argv[0]).resolve()
    request = _read_json(request_path)
    request["request_path"] = str(request_path)
    result = ReplayRunner(request).run()
    sys.stdout.write(json.dumps(result, ensure_ascii=True))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
