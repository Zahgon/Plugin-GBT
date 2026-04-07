from __future__ import annotations

import json
from typing import Any


def build_macro_distill_messages(task: str, primitive_window: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You distill agent execution logs into reusable, non-task-specific GBT macro nodes. "
                "Return strict JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Summarize the following primitive tool-call window into one reusable macro.\n"
                "Requirements:\n"
                "1. The macro must be non-task-specific and reusable.\n"
                "2. Preserve concrete execution anchors: tools, resources, environment cues, and completion checks.\n"
                "3. Extract only local actionable context. No long-horizon planning.\n"
                "4. Keep wording short, operational, and directly executable by a cheaper single-step model.\n"
                "Return JSON with fields: title, description, detail, tool_hints, env_signals, "
                "completion_signals, resources, next_actions, context_summary, tags, reusable, hard_touch.\n\n"
                f"Task:\n{task}\n\nPrimitive window:\n{json.dumps(primitive_window, ensure_ascii=True, indent=2)}"
            ),
        },
    ]


def build_failure_diagnosis_messages(
    task: str,
    path_summaries: list[dict[str, Any]],
    failure_reason: str,
    candidate_successes: list[dict[str, Any]],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You diagnose failed covered GBT trajectories and prepare a locally repairable replacement macro. "
                "Return strict JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Given a failed covered trajectory, locate the earliest macro whose successor choice should change. "
                "Then propose a reusable repaired macro, preferably adapted from the analogical success paths.\n"
                "Return JSON with fields: failure_index, diagnosis, repaired_macro.\n"
                "repaired_macro must contain title, description, detail, tool_hints, env_signals, "
                "completion_signals, resources, next_actions, context_summary, tags, hard_touch.\n\n"
                f"Task:\n{task}\n\nFailed path:\n{json.dumps(path_summaries, ensure_ascii=True, indent=2)}\n\n"
                f"Failure reason:\n{failure_reason}\n\n"
                f"Candidate successes:\n{json.dumps(candidate_successes, ensure_ascii=True, indent=2)}"
            ),
        },
    ]


def build_node_context_messages(
    task: str,
    macro_title: str,
    macro_description: str,
    local_events: list[dict[str, Any]],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Summarize tool outputs into actionable local context. Return strict JSON only.",
        },
        {
            "role": "user",
            "content": (
                "Given the task, the current macro, and recent local tool events, extract only the minimal "
                "information needed to realize the macro.\n"
                "Return JSON with fields: exact_targets, constraints, next_steps, concise_context.\n\n"
                f"Task:\n{task}\n\nMacro:\n{macro_title}\n{macro_description}\n\n"
                f"Recent local events:\n{json.dumps(local_events, ensure_ascii=True, indent=2)}"
            ),
        },
    ]
