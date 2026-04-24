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
    pass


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
    pass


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
    pass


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
        pass

    def _run_openclaw_attempt(self, prompt: str, attempt_index: int) -> dict[str, Any]:
        pass

    def _verify_attempt(self, attempt: dict[str, Any], model: str) -> dict[str, Any]:
        pass

    def _build_retry_prompt(
        self,
        current_prompt: str,
        attempt: dict[str, Any],
        verification: dict[str, Any],
    ) -> str:
        pass

    def _write_attempt_prompt(self, prompt: str, attempt_index: int) -> Path:
        pass


def main(argv: list[str] | None = None) -> int:
    pass


if __name__ == "__main__":
    raise SystemExit(main())
