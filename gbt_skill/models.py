from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def dataclass_to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, list):
        return [dataclass_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: dataclass_to_dict(item) for key, item in value.items()}
    return value


@dataclass
class PrimitiveEvent:
    index: int
    kind: str
    tool_name: str
    tool_family: str
    action: str
    resource: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    delta_hints: list[str] = field(default_factory=list)
    error: str = ""
    timestamp_ms: int | None = None
    blocked: bool = False
    phase: str = ""
    duration_ms: int | None = None


@dataclass
class MacroSummary:
    title: str
    description: str
    detail: str
    tool_hints: list[str]
    env_signals: list[str]
    completion_signals: list[str]
    tags: list[str]
    reusable: bool = True
    resources: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    context_summary: str = ""
    hard_touch: bool = False


@dataclass
class MacroNode:
    id: str
    family: str
    parent_id: str | None
    signature: dict[str, Any]
    summary: MacroSummary
    node_type: str = "macro"
    success_count: int = 0
    failure_count: int = 0
    source_episode_ids: list[str] = field(default_factory=list)
    child_ids: list[str] = field(default_factory=list)
    pending_repair_count: int = 0
    last_error: str = ""
    risk_level: int = 0
    hard_touch: bool = False
    resource_types: list[str] = field(default_factory=list)
    env_signature: dict[str, Any] = field(default_factory=dict)
    preconditions: list[dict[str, Any]] = field(default_factory=list)
    env_context_summary: str = ""
    selection_stats: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class ExperienceTree:
    version: int = 2
    roots_by_family: dict[str, str] = field(default_factory=dict)
    nodes: dict[str, MacroNode] = field(default_factory=dict)
    family_prototypes: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class EpisodeRecord:
    episode_id: str
    task: str
    family: str
    task_fingerprint: str
    success: bool
    primitives: list[PrimitiveEvent]
    macro_path_ids: list[str]
    runtime_model: str = ""
    executor_model: str = ""
    failure_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    macro_contexts: list[dict[str, Any]] = field(default_factory=list)
    covered: bool = False
    verification: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeGuidance:
    session_key: str
    task: str
    covered: bool
    family: str
    confidence: float
    matched_path_ids: list[str]
    current_node_id: str | None
    cheaper_model: str = ""
    provider_override: str | None = None
    executor_prompt: str = ""
    last_tool_events: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    spine_ids: list[str] = field(default_factory=list)
    recovery_path_ids: list[str] = field(default_factory=list)
    blocked_count: int = 0
    safe_exploration_used: bool = False


@dataclass
class SelfEvolveJob:
    job_id: str
    episode_id: str
    status: str
    attempt_count: int = 0
    failure_node_id: str | None = None
    diagnosis: str = ""
    proposed_macro: dict[str, Any] | None = None
    resume_from: dict[str, Any] = field(default_factory=dict)
    phase: str = "pending"
    last_error: str = ""
    verification: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelfEvolveState:
    enabled: bool = True
    approved: bool = False
    approval_pending: bool = False
    active_job_id: str | None = None
    interrupted: bool = False
    last_task_at_ms: int = 0
    last_prompted_at_ms: int = 0
    jobs: list[SelfEvolveJob] = field(default_factory=list)
