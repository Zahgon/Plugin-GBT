from __future__ import annotations

import json
import math
import shlex
import subprocess
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .llm import ModelClient, resolve_analysis_model_name
from .models import EpisodeRecord, ExperienceTree, MacroNode, MacroSummary, PrimitiveEvent, RuntimeGuidance, SelfEvolveJob
from .prompts import build_failure_diagnosis_messages, build_macro_distill_messages, build_node_context_messages
from .store import GBTStore
from .text import cosine_similarity, fingerprint, jaccard_similarity, tokenize


TOOL_FAMILY_MAP = {
    "bash": "shell",
    "terminal": "shell",
    "python": "python",
    "edit": "filesystem",
    "write_file": "filesystem",
    "read_file": "filesystem",
    "browser": "web",
    "navigate": "web",
    "click": "web",
    "type": "web",
    "fetch": "network",
}

HARD_TOUCH_FAMILIES = {"filesystem", "network", "shell", "python"}
FAMILY_BOOTSTRAP_PROTOTYPES = {
    "code": [
        "fix failing test by editing code and rerunning checks",
        "patch repository bug using shell and file edits",
    ],
    "web": [
        "browse website, click page elements, and submit forms",
        "navigate a web page and fill remaining fields",
    ],
    "general": [
        "analyze task, inspect local context, and complete the requested step",
    ],
}


def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        item = value.strip()
        if not item or item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def _family_from_text(task: str) -> str:
    lowered = task.lower()
    if any(token in lowered for token in ["browser", "website", "form", "page", "web", "navigate", "click"]):
        return "web"
    if any(token in lowered for token in ["bug", "repo", "test", "patch", "file", "code", "traceback", "pytest"]):
        return "code"
    return "general"


def _tool_family(tool_name: str) -> str:
    lowered = tool_name.lower().strip()
    return TOOL_FAMILY_MAP.get(lowered, lowered.split(".", 1)[0] or "generic")


def _resource_from_args(args: dict[str, Any]) -> str:
    for key in ("path", "file", "url", "selector", "command", "cwd"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _extract_domain(resource: str) -> str:
    lowered = resource.strip().lower()
    if "://" not in lowered:
        return ""
    host = lowered.split("://", 1)[1].split("/", 1)[0]
    return host.split("@")[-1]


def _resource_kind(resource: str) -> str:
    if not resource:
        return "unknown"
    if "://" in resource:
        return "url"
    if resource.startswith("#") or resource.startswith(".") or "xpath=" in resource.lower():
        return "selector"
    if "/" in resource or "." in resource:
        return "path"
    return "command"


def _path_roots(resource: str) -> list[str]:
    if not resource or "://" in resource:
        return []
    cleaned = resource.strip().lstrip("./")
    if not cleaned:
        return []
    parts = [part for part in cleaned.split("/") if part]
    if not parts:
        return []
    roots = [parts[0]]
    if len(parts) >= 2:
        roots.append("/".join(parts[:2]))
    return roots


def _command_tokens(resource: str) -> list[str]:
    lowered = resource.strip().lower()
    if not lowered or "://" in lowered:
        return []
    return [token for token in tokenize(lowered) if token not in {"./", "/", "-", "--"}][:8]


def _hard_touch(tool_family: str, resource: str, action: str) -> bool:
    lowered_action = action.lower()
    if tool_family in {"network", "python"}:
        return True
    if tool_family == "shell":
        return any(token in resource.lower() for token in ["pytest", "npm", "pip", "python", "bash", "sh", "make"])
    if tool_family == "filesystem":
        return any(token in lowered_action for token in ["write", "edit", "delete", "patch"])
    return False


def _softmax(scores: dict[str, float], temperature: float = 0.05) -> dict[str, float]:
    if not scores:
        return {}
    if temperature <= 0:
        best_key = max(scores, key=scores.get)
        return {key: 1.0 if key == best_key else 0.0 for key in scores}
    scaled = {key: math.exp(value / temperature) for key, value in scores.items()}
    total = sum(scaled.values())
    if total <= 0:
        return {key: 0.0 for key in scores}
    return {key: value / total for key, value in scaled.items()}


class GBTEngine:
    def __init__(self, state_dir: str | Path) -> None:
        self.store = GBTStore(state_dir)
        self.store.ensure()
        self.client = ModelClient()

    def normalize_events(self, payload: dict[str, Any]) -> list[PrimitiveEvent]:
        raw_events = payload.get("events") or payload.get("tool_events") or []
        normalized: list[PrimitiveEvent] = []
        for index, raw in enumerate(raw_events):
            if not isinstance(raw, dict):
                continue
            args = {}
            if isinstance(raw.get("args"), dict):
                args = raw["args"]
            elif isinstance(raw.get("params"), dict):
                args = raw["params"]
            tool_name = str(raw.get("tool_name") or raw.get("name") or raw.get("tool") or "unknown")
            observation = str(raw.get("observation") or raw.get("result") or raw.get("output") or "")
            action = str(raw.get("action") or raw.get("type") or raw.get("phase") or "call")
            error = str(raw.get("error") or raw.get("stderr") or "")
            delta_hints = raw.get("delta_hints") if isinstance(raw.get("delta_hints"), list) else []
            resource = _resource_from_args(args)
            tool_family = _tool_family(tool_name)
            normalized.append(
                PrimitiveEvent(
                    index=index,
                    kind="tool",
                    tool_name=tool_name,
                    tool_family=tool_family,
                    action=action,
                    resource=resource,
                    args=args,
                    observation=observation[:2000],
                    delta_hints=[str(item) for item in delta_hints[:10]],
                    error=error[:800],
                    timestamp_ms=raw.get("timestamp_ms") if isinstance(raw.get("timestamp_ms"), int) else None,
                    blocked=bool(raw.get("blocked", False)),
                    phase=str(raw.get("phase") or ""),
                    duration_ms=raw.get("duration_ms") if isinstance(raw.get("duration_ms"), int) else None,
                )
            )
        return normalized

    def segment_macros(self, events: list[PrimitiveEvent]) -> list[list[PrimitiveEvent]]:
        if not events:
            return []
        segments: list[list[PrimitiveEvent]] = []
        current: list[PrimitiveEvent] = [events[0]]
        for event in events[1:]:
            prev = current[-1]
            family_changed = event.tool_family != prev.tool_family
            resource_shift = bool(event.resource and prev.resource and event.resource != prev.resource)
            domain_shift = bool(_extract_domain(event.resource) and _extract_domain(event.resource) != _extract_domain(prev.resource))
            execution_boundary = (
                prev.tool_family in {"shell", "python"} and event.tool_family in {"filesystem", "web"}
            ) or (prev.tool_family == "web" and event.tool_family != "web")
            hard_stop = bool(prev.error or event.error or prev.blocked or event.blocked)
            segment_full = len(current) >= 6
            if family_changed or resource_shift or domain_shift or execution_boundary or hard_stop or segment_full:
                segments.append(current)
                current = [event]
            else:
                current.append(event)
        if current:
            segments.append(current)
        return segments

    def _compute_env_signature(self, events: list[PrimitiveEvent], task: str = "") -> dict[str, Any]:
        tool_families = _unique_keep_order([event.tool_family for event in events])
        resources = _unique_keep_order([event.resource for event in events if event.resource])
        resource_kinds = _unique_keep_order([_resource_kind(resource) for resource in resources])
        domains = _unique_keep_order([_extract_domain(resource) for resource in resources if _extract_domain(resource)])
        path_hints = _unique_keep_order([root for resource in resources for root in _path_roots(resource)])
        command_tokens = _unique_keep_order([token for resource in resources for token in _command_tokens(resource)])
        delta_hints = _unique_keep_order([hint for event in events for hint in event.delta_hints])
        task_tokens = tokenize(task)[:12]
        return {
            "tool_families": tool_families,
            "resource_kinds": resource_kinds,
            "domains": domains,
            "path_hints": path_hints[:8],
            "command_tokens": command_tokens[:8],
            "delta_hints": delta_hints[:8],
            "task_tokens": task_tokens,
            "event_count": len(events),
        }

    def _compute_risk_level(self, events: list[PrimitiveEvent]) -> tuple[int, bool]:
        hard_touch = any(_hard_touch(event.tool_family, event.resource, event.action) for event in events)
        if hard_touch:
            return 2, True
        if any(event.tool_family in HARD_TOUCH_FAMILIES for event in events):
            return 1, False
        return 0, False

    def _build_preconditions(
        self,
        events: list[PrimitiveEvent],
        env_signature: dict[str, Any],
        summary: MacroSummary,
    ) -> list[dict[str, Any]]:
        conditions: list[dict[str, Any]] = []
        for tool_family in env_signature.get("tool_families", [])[:2]:
            conditions.append(
                {
                    "kind": "tool_family",
                    "value": tool_family,
                    "message": f"Requires access to {tool_family} tools",
                }
            )
        for domain in env_signature.get("domains", [])[:1]:
            conditions.append(
                {
                    "kind": "domain",
                    "value": domain,
                    "message": f"Expected domain {domain}",
                }
            )
        for path_hint in env_signature.get("path_hints", [])[:2]:
            conditions.append(
                {
                    "kind": "path_hint",
                    "value": path_hint,
                    "message": f"Expected local context around {path_hint}",
                }
            )
        for token in env_signature.get("command_tokens", [])[:2]:
            if token in {"pytest", "npm", "pip", "python", "make"}:
                conditions.append(
                    {
                        "kind": "command_token",
                        "value": token,
                        "message": f"Expected command family token {token}",
                    }
                )
        if summary.hard_touch:
            conditions.append(
                {
                    "kind": "hard_touch_allowed",
                    "value": "true",
                    "message": "Macro performs a high-risk local action and needs verified local context",
                }
            )
        return conditions[:6]

    def _check_preconditions(self, node: MacroNode, env_summary: dict[str, Any]) -> tuple[bool, list[str]]:
        failures: list[str] = []
        tool_families = set(env_summary.get("tool_families", []))
        domains = set(env_summary.get("domains", []))
        path_hints = set(env_summary.get("path_hints", []))
        command_tokens = set(env_summary.get("command_tokens", []))
        hard_touch_ready = bool(tool_families or path_hints)
        for condition in node.preconditions:
            kind = str(condition.get("kind") or "")
            value = str(condition.get("value") or "")
            message = str(condition.get("message") or f"Missing {kind}:{value}")
            if kind == "tool_family":
                continue
            elif kind == "domain" and value not in domains:
                failures.append(message)
            elif kind == "path_hint" and not any(item.startswith(value) or value.startswith(item) for item in path_hints):
                failures.append(message)
            elif kind == "command_token" and value not in command_tokens:
                failures.append(message)
            elif kind == "hard_touch_allowed" and not hard_touch_ready:
                failures.append(message)
        return not failures, failures

    def _cluster_key(self, signature: dict[str, Any], risk_level: int, env_summary: dict[str, Any]) -> str:
        families = ",".join(signature.get("tool_families", [])[:2] or env_summary.get("tool_families", [])[:2])
        resources = ",".join(signature.get("resource_kinds", [])[:2] or env_summary.get("resource_kinds", [])[:2])
        return f"risk={risk_level}|tools={families}|resources={resources}"

    def _selection_success_rate(self, node: MacroNode, cluster_key: str) -> float:
        cluster = node.selection_stats.get(cluster_key, {})
        success = int(cluster.get("success", 0))
        failure = int(cluster.get("failure", 0))
        total = success + failure
        if total <= 0:
            return 0.5 if node.success_count > 0 else 0.0
        return success / total

    def _record_selection_outcome(self, node: MacroNode, cluster_key: str, success: bool) -> None:
        cluster = node.selection_stats.setdefault(cluster_key, {"success": 0, "failure": 0})
        if success:
            cluster["success"] = int(cluster.get("success", 0)) + 1
        else:
            cluster["failure"] = int(cluster.get("failure", 0)) + 1

    def _fallback_macro_summary(self, task: str, events: list[PrimitiveEvent]) -> MacroSummary:
        tool_families = [event.tool_family for event in events]
        resources = [event.resource for event in events if event.resource]
        deltas = [hint for event in events for hint in event.delta_hints]
        primary_family = max(set(tool_families), key=tool_families.count)
        primary_resource = resources[0] if resources else primary_family
        risk_level, hard_touch = self._compute_risk_level(events)
        return MacroSummary(
            title=f"{primary_family.title()} step around {primary_resource[:40]}",
            description=f"Use {primary_family} tools to make local progress around {primary_resource[:80]}",
            detail="Replay the same local operation pattern that previously moved the task forward.",
            tool_hints=_unique_keep_order(tool_families),
            env_signals=_unique_keep_order(deltas or resources[:3]),
            completion_signals=["Local blocker cleared", "No unresolved tool error remains"],
            tags=_unique_keep_order(tool_families + deltas[:2]),
            reusable=True,
            resources=resources[:4],
            next_actions=["Execute only the local step", "Validate the nearby state before moving on"],
            context_summary=f"Task family {risk_level} local context around {primary_resource[:80]}",
            hard_touch=hard_touch,
        )

    def summarize_macro(self, task: str, events: list[PrimitiveEvent], model: str = "") -> MacroSummary:
        primitive_window = [
            {
                "tool_name": event.tool_name,
                "tool_family": event.tool_family,
                "action": event.action,
                "resource": event.resource,
                "delta_hints": event.delta_hints,
                "error": event.error,
                "blocked": event.blocked,
                "observation": event.observation[:400],
            }
            for event in events
        ]
        fallback = self._fallback_macro_summary(task, events)
        preferred_model = resolve_analysis_model_name(model)
        if self.client.available and preferred_model:
            try:
                parsed = self.client.complete_json(
                    model=preferred_model,
                    messages=build_macro_distill_messages(task, primitive_window),
                )
                return MacroSummary(
                    title=str(parsed.get("title") or fallback.title).strip(),
                    description=str(parsed.get("description") or fallback.description).strip(),
                    detail=str(parsed.get("detail") or fallback.detail).strip(),
                    tool_hints=_unique_keep_order(
                        [str(item).strip() for item in parsed.get("tool_hints", []) if str(item).strip()] or fallback.tool_hints
                    ),
                    env_signals=_unique_keep_order(
                        [str(item).strip() for item in parsed.get("env_signals", []) if str(item).strip()] or fallback.env_signals
                    ),
                    completion_signals=_unique_keep_order(
                        [
                            str(item).strip()
                            for item in parsed.get("completion_signals", [])
                            if str(item).strip()
                        ]
                        or fallback.completion_signals
                    ),
                    tags=_unique_keep_order(
                        [str(item).strip() for item in parsed.get("tags", []) if str(item).strip()] or fallback.tags
                    ),
                    reusable=bool(parsed.get("reusable", True)),
                    resources=_unique_keep_order(
                        [str(item).strip() for item in parsed.get("resources", []) if str(item).strip()] or fallback.resources
                    ),
                    next_actions=_unique_keep_order(
                        [str(item).strip() for item in parsed.get("next_actions", []) if str(item).strip()]
                        or fallback.next_actions
                    ),
                    context_summary=str(parsed.get("context_summary") or fallback.context_summary).strip(),
                    hard_touch=bool(parsed.get("hard_touch", fallback.hard_touch)),
                )
            except Exception:
                pass
        return fallback

    def _summarize_local_context(
        self,
        task: str,
        summary: MacroSummary,
        events: list[PrimitiveEvent],
        model: str = "",
    ) -> str:
        local_events = [
            {
                "tool_name": event.tool_name,
                "resource": event.resource,
                "delta_hints": event.delta_hints,
                "observation": event.observation[:300],
                "error": event.error,
            }
            for event in events[-4:]
        ]
        resolved_model = resolve_analysis_model_name(model)
        if self.client.available and resolved_model:
            try:
                parsed = self.client.complete_json(
                    model=resolved_model,
                    messages=build_node_context_messages(task, summary.title, summary.description, local_events),
                )
                bullets = []
                for key in ("exact_targets", "constraints", "next_steps"):
                    value = parsed.get(key)
                    if isinstance(value, list):
                        bullets.extend([str(item).strip() for item in value if str(item).strip()])
                concise = str(parsed.get("concise_context") or "").strip()
                combined = _unique_keep_order((bullets[:6] + [concise]) if concise else bullets[:6])
                if combined:
                    return "; ".join(combined[:6])
            except Exception:
                pass
        bits = summary.resources[:2] + summary.env_signals[:2] + summary.next_actions[:2]
        if not bits:
            bits = [summary.description]
        return "; ".join(_unique_keep_order(bits)[:6])

    def _ensure_family_root(self, tree: ExperienceTree, family: str) -> str:
        root_id = tree.roots_by_family.get(family)
        if root_id and root_id in tree.nodes:
            return root_id
        root_id = f"root:{family}"
        tree.roots_by_family[family] = root_id
        prototypes = tree.family_prototypes.setdefault(family, [])
        for prototype in FAMILY_BOOTSTRAP_PROTOTYPES.get(family, [family]):
            if prototype not in prototypes:
                prototypes.append(prototype)
        tree.nodes[root_id] = MacroNode(
            id=root_id,
            family=family,
            parent_id=None,
            signature={"family": family, "root": True},
            summary=MacroSummary(
                title=f"{family.title()} root",
                description=f"Entry point for reusable {family} task macros",
                detail="Family root",
                tool_hints=[],
                env_signals=[],
                completion_signals=[],
                tags=[family],
            ),
            node_type="root",
        )
        return root_id

    def _build_signature(self, events: list[PrimitiveEvent], summary: MacroSummary) -> dict[str, Any]:
        env_signature = self._compute_env_signature(events)
        risk_level, hard_touch = self._compute_risk_level(events)
        return {
            "tool_families": env_signature.get("tool_families", []),
            "resource_kinds": env_signature.get("resource_kinds", []),
            "touch_count": len(events),
            "tags": sorted(set(summary.tags)),
            "hard_touch": hard_touch or summary.hard_touch,
            "delta_hints": env_signature.get("delta_hints", []),
            "risk_level": risk_level,
        }

    def _find_merge_candidate(
        self,
        tree: ExperienceTree,
        parent_id: str,
        signature: dict[str, Any],
        summary: MacroSummary,
    ) -> str | None:
        parent = tree.nodes[parent_id]
        for child_id in parent.child_ids:
            child = tree.nodes[child_id]
            discrete_match = (
                child.signature.get("tool_families") == signature.get("tool_families")
                and child.signature.get("resource_kinds") == signature.get("resource_kinds")
                and child.signature.get("hard_touch") == signature.get("hard_touch")
            )
            if not discrete_match:
                continue
            signature_overlap = jaccard_similarity(child.signature.get("tags", []), signature.get("tags", []))
            description_similarity = cosine_similarity(child.summary.description, summary.description)
            if signature_overlap >= 0.6 and description_similarity >= 0.78:
                return child_id
        return None

    def ingest_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        tree = self.store.load_tree()
        session_key = str(payload.get("session_key") or "")
        runtime_guidance = self.store.load_runtime_guidance(session_key) if session_key else None
        task = str(payload.get("task") or payload.get("prompt") or "").strip()
        family = str(payload.get("family") or (runtime_guidance.family if runtime_guidance else "") or _family_from_text(task))
        success = bool(payload.get("success"))
        runtime_model = str(payload.get("runtime_model") or payload.get("model") or "")
        executor_model = str(payload.get("executor_model") or "")
        failure_reason = str(payload.get("failure_reason") or payload.get("error") or "")
        events = self.normalize_events(payload)
        segments = self.segment_macros(events)
        root_id = self._ensure_family_root(tree, family)
        parent_id = root_id
        path_ids: list[str] = []
        macro_contexts: list[dict[str, Any]] = []

        for segment in segments:
            summary = self.summarize_macro(task, segment, model=runtime_model)
            signature = self._build_signature(segment, summary)
            env_signature = self._compute_env_signature(segment, task)
            risk_level, hard_touch = self._compute_risk_level(segment)
            preconditions = self._build_preconditions(segment, env_signature, summary)
            env_context_summary = self._summarize_local_context(task, summary, segment, model=runtime_model)
            merge_id = self._find_merge_candidate(tree, parent_id, signature, summary)
            if merge_id:
                node = tree.nodes[merge_id]
            else:
                node_id = f"node:{uuid.uuid4().hex[:12]}"
                node = MacroNode(
                    id=node_id,
                    family=family,
                    parent_id=parent_id,
                    signature=signature,
                    summary=summary,
                    risk_level=risk_level,
                    hard_touch=hard_touch or summary.hard_touch,
                    resource_types=env_signature.get("resource_kinds", []),
                    env_signature=env_signature,
                    preconditions=preconditions,
                    env_context_summary=env_context_summary,
                )
                tree.nodes[node_id] = node
                tree.nodes[parent_id].child_ids.append(node_id)
            node.risk_level = max(node.risk_level, risk_level)
            node.hard_touch = node.hard_touch or hard_touch or summary.hard_touch
            node.resource_types = _unique_keep_order(node.resource_types + env_signature.get("resource_kinds", []))
            if not node.env_signature:
                node.env_signature = env_signature
            if not node.preconditions:
                node.preconditions = preconditions
            if not node.env_context_summary:
                node.env_context_summary = env_context_summary
            if success:
                node.success_count += 1
            else:
                node.failure_count += 1
                node.pending_repair_count += 1
                node.last_error = failure_reason
            episode_id = str(payload.get("episode_id") or f"ep-{uuid.uuid4().hex[:12]}")
            if episode_id not in node.source_episode_ids:
                node.source_episode_ids.append(episode_id)
            cluster_key = self._cluster_key(signature, node.risk_level, env_signature)
            self._record_selection_outcome(node, cluster_key, success)
            path_ids.append(node.id)
            macro_contexts.append(
                {
                    "node_id": node.id,
                    "risk_level": node.risk_level,
                    "env_signature": env_signature,
                    "preconditions": preconditions,
                    "env_context_summary": env_context_summary,
                }
            )
            parent_id = node.id

        tree.family_prototypes.setdefault(family, [])
        if task:
            tree.family_prototypes[family].append(task)
            tree.family_prototypes[family] = tree.family_prototypes[family][-30:]

        episode_id = str(payload.get("episode_id") or f"ep-{uuid.uuid4().hex[:12]}")
        episode = EpisodeRecord(
            episode_id=episode_id,
            task=task,
            family=family,
            task_fingerprint=fingerprint(task),
            success=success,
            primitives=events,
            macro_path_ids=path_ids,
            runtime_model=runtime_model,
            executor_model=executor_model,
            failure_reason=failure_reason,
            metadata=payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {},
            macro_contexts=macro_contexts,
            covered=bool(runtime_guidance.covered) if runtime_guidance else bool(payload.get("covered", False)),
            verification=payload.get("verification", {}) if isinstance(payload.get("verification"), dict) else {},
        )
        self.store.save_tree(tree)
        self.store.save_episode(episode)

        if not success and path_ids:
            state = self.store.load_self_evolve_state()
            state.jobs.append(
                SelfEvolveJob(
                    job_id=f"job-{uuid.uuid4().hex[:12]}",
                    episode_id=episode_id,
                    status="pending",
                    failure_node_id=path_ids[-1],
                    diagnosis=failure_reason,
                )
            )
            state.last_task_at_ms = _now_ms()
            self.store.save_self_evolve_state(state)

        return {
            "episode_id": episode_id,
            "family": family,
            "path_ids": path_ids,
            "segments": len(segments),
            "success": success,
            "covered": episode.covered,
        }

    def _route_families(self, task: str, tree: ExperienceTree) -> tuple[str, dict[str, float]]:
        scores: dict[str, float] = {}
        for family, prototypes in tree.family_prototypes.items():
            prototype_bank = prototypes or FAMILY_BOOTSTRAP_PROTOTYPES.get(family, [family])
            scores[family] = max(cosine_similarity(task, proto) for proto in prototype_bank)
        if not scores:
            family = _family_from_text(task)
            return family, {family: 1.0}
        distribution = _softmax(scores)
        best_family = max(distribution, key=distribution.get)
        return best_family, distribution

    def _env_summary_for_runtime(self, task: str, last_tool_events: list[dict[str, Any]]) -> dict[str, Any]:
        events = self.normalize_events({"events": last_tool_events})
        env_summary = self._compute_env_signature(events, task)
        if not env_summary.get("task_tokens"):
            env_summary["task_tokens"] = tokenize(task)[:12]
        return env_summary

    def _score_child(self, task: str, child: MacroNode, env_summary: dict[str, Any]) -> float:
        candidate_text = " ".join(
            [
                child.summary.description,
                child.summary.detail,
                child.summary.context_summary,
                " ".join(child.summary.resources[:4]),
                " ".join(child.summary.env_signals[:4]),
                " ".join(child.env_signature.get("command_tokens", [])[:4]),
                " ".join(child.env_signature.get("path_hints", [])[:4]),
            ]
        )
        text_score = max(
            cosine_similarity(task, child.summary.description),
            cosine_similarity(task, child.summary.detail),
            cosine_similarity(task, candidate_text),
        )
        tag_score = jaccard_similarity(
            tokenize(task),
            _unique_keep_order(child.summary.tags + child.summary.tool_hints + child.resource_types),
        )
        cluster_key = self._cluster_key(child.signature, child.risk_level, env_summary)
        success_score = self._selection_success_rate(child, cluster_key)
        return 0.65 * text_score + 0.20 * tag_score + 0.15 * success_score

    def match_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        task = str(payload.get("task") or payload.get("prompt") or "").strip()
        session_key = str(payload.get("session_key") or "default")
        cheaper_model = str(payload.get("cheaper_model") or "")
        cheaper_provider = payload.get("cheaper_provider")
        tree = self.store.load_tree()
        if not task or not tree.nodes:
            guidance = RuntimeGuidance(
                session_key=session_key,
                task=task,
                covered=False,
                family="",
                confidence=0.0,
                matched_path_ids=[],
                current_node_id=None,
                metadata={"route_distribution": {}, "matched_scores": []},
            )
            self.store.save_runtime_guidance(guidance)
            return asdict(guidance)

        best_family, route_distribution = self._route_families(task, tree)
        env_summary = self._env_summary_for_runtime(task, [])
        route_confidence = float(route_distribution.get(best_family, 0.0))
        root_id = tree.roots_by_family.get(best_family)

        matched_path_ids: list[str] = []
        matched_scores: list[float] = []
        current_id = root_id
        while current_id and current_id in tree.nodes:
            node = tree.nodes[current_id]
            children = [tree.nodes[child_id] for child_id in node.child_ids if child_id in tree.nodes]
            if not children:
                break
            scored = sorted(
                ((self._score_child(task, child, env_summary), child) for child in children),
                key=lambda item: item[0],
                reverse=True,
            )
            top_score, top_child = scored[0]
            if top_score < 0.30:
                break
            matched_path_ids.append(top_child.id)
            matched_scores.append(round(top_score, 4))
            current_id = top_child.id
            if len(matched_path_ids) >= 6:
                break

        coverage_threshold = float(payload.get("coverage_threshold") or 0.60)
        family_threshold = float(payload.get("family_threshold") or 0.55)
        path_confidence = min(matched_scores) if matched_scores else 0.0
        confidence = min(route_confidence, path_confidence) if matched_scores else route_confidence
        covered = bool(matched_path_ids) and route_confidence >= family_threshold and confidence >= coverage_threshold
        guidance = RuntimeGuidance(
            session_key=session_key,
            task=task,
            covered=covered,
            family=best_family,
            confidence=confidence,
            matched_path_ids=matched_path_ids,
            current_node_id=matched_path_ids[0] if matched_path_ids else None,
            cheaper_model=cheaper_model if covered else "",
            provider_override=str(cheaper_provider) if cheaper_provider else None,
            metadata={
                "route_distribution": route_distribution,
                "matched_scores": matched_scores,
                "progress": {"current_index": 0, "events_in_current": 0},
                "env_summary": env_summary,
            },
        )
        guidance.executor_prompt = self._build_executor_prompt(tree, guidance)
        self.store.save_runtime_guidance(guidance)
        return asdict(guidance)

    def _current_node(self, tree: ExperienceTree, guidance: RuntimeGuidance) -> MacroNode | None:
        if not guidance.current_node_id:
            return None
        return tree.nodes.get(guidance.current_node_id)

    def _candidate_success_leaves(self, tree: ExperienceTree, family: str) -> list[MacroNode]:
        leaves = [
            node
            for node in tree.nodes.values()
            if node.family == family and node.node_type == "macro" and not node.child_ids and node.success_count > 0
        ]
        return sorted(leaves, key=lambda node: (node.success_count, -node.risk_level), reverse=True)

    def _env_similarity(self, left: dict[str, Any], right: dict[str, Any]) -> float:
        left_tokens = _unique_keep_order(
            list(left.get("tool_families", []))
            + list(left.get("resource_kinds", []))
            + list(left.get("domains", []))
            + list(left.get("path_hints", []))
        )
        right_tokens = _unique_keep_order(
            list(right.get("tool_families", []))
            + list(right.get("resource_kinds", []))
            + list(right.get("domains", []))
            + list(right.get("path_hints", []))
        )
        return jaccard_similarity(left_tokens, right_tokens)

    def _path_to_root(self, tree: ExperienceTree, node_id: str) -> list[str]:
        path: list[str] = []
        current = tree.nodes.get(node_id)
        while current:
            path.append(current.id)
            if not current.parent_id or current.parent_id not in tree.nodes:
                break
            current = tree.nodes[current.parent_id]
        return list(reversed(path))

    def _recovery_suffix_from_ancestor(self, tree: ExperienceTree, ancestor_id: str, leaf_id: str) -> list[str]:
        path = self._path_to_root(tree, leaf_id)
        if ancestor_id not in path:
            return []
        index = path.index(ancestor_id)
        return path[index + 1 :]

    def _recovery_path_cost(self, tree: ExperienceTree, path_ids: list[str], lam: float = 0.5) -> float:
        return sum(1.0 + lam * float(tree.nodes[node_id].risk_level) for node_id in path_ids if node_id in tree.nodes)

    def _plan_recovery(self, tree: ExperienceTree, guidance: RuntimeGuidance) -> list[str]:
        if not guidance.family or not guidance.current_node_id:
            return []
        env_summary = self._env_summary_for_runtime(guidance.task, guidance.last_tool_events)
        current_path = self._path_to_root(tree, guidance.current_node_id)
        ancestor_ids = list(reversed(current_path))
        candidates: list[tuple[float, list[str]]] = []
        for leaf in self._candidate_success_leaves(tree, guidance.family):
            env_similarity = self._env_similarity(env_summary, leaf.env_signature or {})
            if env_similarity < 0.2:
                continue
            for ancestor_id in ancestor_ids:
                suffix = self._recovery_suffix_from_ancestor(tree, ancestor_id, leaf.id)
                if not suffix:
                    continue
                feasible = True
                for node_id in suffix:
                    node = tree.nodes[node_id]
                    ok, _ = self._check_preconditions(node, env_summary)
                    if not ok:
                        feasible = False
                        break
                if not feasible:
                    continue
                score = self._recovery_path_cost(tree, suffix) - 0.5 * env_similarity - 0.2 * leaf.success_count
                candidates.append((score, suffix))
                break
        if not candidates:
            return []
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1][:8]

    def _build_executor_prompt(self, tree: ExperienceTree, guidance: RuntimeGuidance) -> str:
        if not guidance.covered or not guidance.matched_path_ids:
            return ""
        current_index = int(guidance.metadata.get("progress", {}).get("current_index", 0))
        lines = [
            "GBT executor mode is active.",
            "Follow the distilled macro path instead of doing fresh long-horizon planning.",
            f"Family: {guidance.family}",
            f"Coverage confidence: {guidance.confidence:.2f}",
        ]
        if guidance.spine_ids:
            lines.append(f"Visited spine: {' -> '.join(guidance.spine_ids)}")
        if guidance.current_node_id and guidance.current_node_id in tree.nodes:
            node = tree.nodes[guidance.current_node_id]
            lines.extend(
                [
                    "",
                    "Current macro:",
                    f"- {node.summary.title}: {node.summary.description}",
                    f"- Local context: {node.env_context_summary or node.summary.context_summary or node.summary.detail}",
                ]
            )
            if node.preconditions:
                lines.append("- Preconditions:")
                for condition in node.preconditions[:4]:
                    lines.append(f"  * {condition.get('message')}")
            if node.summary.next_actions:
                lines.append(f"- Next concrete steps: {', '.join(node.summary.next_actions[:3])}")
        lines.extend(["", "Macro path ahead:"])
        for index, node_id in enumerate(guidance.matched_path_ids[current_index:], start=current_index + 1):
            node = tree.nodes[node_id]
            lines.append(f"{index}. {node.summary.title}: {node.summary.description}")
            if node.summary.tool_hints:
                lines.append(f"   Tools: {', '.join(node.summary.tool_hints[:4])}")
            if node.summary.resources:
                lines.append(f"   Resources: {', '.join(node.summary.resources[:3])}")
            if node.summary.completion_signals:
                lines.append(f"   Done when: {', '.join(node.summary.completion_signals[:3])}")
        if guidance.recovery_path_ids:
            lines.extend(["", "Recovery path if the current macro is blocked:"])
            for node_id in guidance.recovery_path_ids:
                node = tree.nodes[node_id]
                lines.append(f"- {node.summary.title}: {node.summary.description}")
        lines.extend(
            [
                "",
                "Execution rules:",
                "- Execute one local macro at a time.",
                "- Preserve the existing spine unless the current macro is genuinely blocked.",
                "- Prefer the listed tools, resources, and completion checks before improvising.",
                "- If blocked, report the blocker crisply with concrete environment details.",
            ]
        )
        return "\n".join(lines)

    def build_runtime_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_key = str(payload.get("session_key") or "default")
        guidance = self.store.load_runtime_guidance(session_key)
        if not guidance:
            return {"covered": False, "prependSystemContext": "", "task": "", "last_tool_events": []}
        tree = self.store.load_tree()
        current_node = self._current_node(tree, guidance)
        if guidance.covered:
            env_summary = self._env_summary_for_runtime(guidance.task, guidance.last_tool_events)
            guidance.metadata["env_summary"] = env_summary
            if current_node and (guidance.last_tool_events or guidance.blocked_count >= 2):
                ok, failures = self._check_preconditions(current_node, env_summary)
                if (not ok or guidance.blocked_count >= 2) and not guidance.recovery_path_ids:
                    guidance.recovery_path_ids = self._plan_recovery(tree, guidance)
                    guidance.metadata["precondition_failures"] = failures
            guidance.executor_prompt = self._build_executor_prompt(tree, guidance)
            self.store.save_runtime_guidance(guidance)
        return {
            "covered": guidance.covered,
            "prependSystemContext": guidance.executor_prompt,
            "model_override": guidance.cheaper_model if guidance.covered else "",
            "provider_override": guidance.provider_override or "",
            "current_node_id": guidance.current_node_id,
            "task": guidance.task,
            "last_tool_events": guidance.last_tool_events,
            "spine_ids": guidance.spine_ids,
            "recovery_path_ids": guidance.recovery_path_ids,
            "blocked_count": guidance.blocked_count,
        }

    def _advance_runtime_guidance(
        self,
        tree: ExperienceTree,
        guidance: RuntimeGuidance,
        event: PrimitiveEvent,
    ) -> None:
        if not guidance.current_node_id or guidance.current_node_id not in tree.nodes:
            return
        progress = guidance.metadata.setdefault("progress", {"current_index": 0, "events_in_current": 0})
        current_index = int(progress.get("current_index", 0))
        if current_index >= len(guidance.matched_path_ids):
            guidance.current_node_id = None
            return
        current_node = tree.nodes[guidance.current_node_id]
        if event.phase == "after":
            progress["events_in_current"] = int(progress.get("events_in_current", 0)) + 1
        if event.blocked or event.error:
            guidance.blocked_count += 1
            if guidance.blocked_count >= 2:
                guidance.recovery_path_ids = self._plan_recovery(tree, guidance)
            return
        guidance.blocked_count = max(0, guidance.blocked_count - 1)
        if event.phase != "after":
            return
        expected_events = max(1, int(current_node.signature.get("touch_count", 1)))
        should_advance = int(progress.get("events_in_current", 0)) >= expected_events
        if current_index + 1 < len(guidance.matched_path_ids):
            next_node = tree.nodes[guidance.matched_path_ids[current_index + 1]]
            if event.tool_family in set(next_node.summary.tool_hints) and int(progress.get("events_in_current", 0)) >= max(
                1, expected_events - 1
            ):
                should_advance = True
        if should_advance:
            if current_node.id not in guidance.spine_ids:
                guidance.spine_ids.append(current_node.id)
            current_index += 1
            progress["current_index"] = current_index
            progress["events_in_current"] = 0
            guidance.current_node_id = (
                guidance.matched_path_ids[current_index] if current_index < len(guidance.matched_path_ids) else None
            )
            guidance.recovery_path_ids = []

    def record_tool_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_key = str(payload.get("session_key") or "default")
        guidance = self.store.load_runtime_guidance(session_key)
        if not guidance:
            return {"recorded": False}
        event = {
            "phase": str(payload.get("phase") or "before"),
            "tool_name": str(payload.get("tool_name") or payload.get("name") or ""),
            "params": payload.get("params", {}),
            "blocked": bool(payload.get("blocked", False)),
            "timestamp_ms": payload.get("timestamp_ms") or _now_ms(),
            "result": payload.get("result"),
            "error": payload.get("error"),
            "duration_ms": payload.get("duration_ms"),
        }
        guidance.last_tool_events = (guidance.last_tool_events + [event])[-30:]
        normalized = self.normalize_events({"events": [event]})
        if guidance.covered and normalized:
            tree = self.store.load_tree()
            self._advance_runtime_guidance(tree, guidance, normalized[0])
            guidance.executor_prompt = self._build_executor_prompt(tree, guidance)
        self.store.save_runtime_guidance(guidance)
        return {"recorded": True, "count": len(guidance.last_tool_events)}

    def status(self) -> dict[str, Any]:
        tree = self.store.load_tree()
        state = self.store.load_self_evolve_state()
        return {
            "families": sorted(tree.roots_by_family.keys()),
            "node_count": len(tree.nodes),
            "episode_count": len(self.store.list_episode_ids()),
            "self_evolve": {
                "approved": state.approved,
                "approval_pending": state.approval_pending,
                "active_job_id": state.active_job_id,
                "job_count": len(state.jobs),
                "pending_jobs": len([job for job in state.jobs if job.status in {"pending", "paused", "running"}]),
                "interrupted": state.interrupted,
                "jobs": [
                    {
                        "job_id": job.job_id,
                        "status": job.status,
                        "phase": job.phase,
                        "episode_id": job.episode_id,
                        "attempt_count": job.attempt_count,
                        "last_error": job.last_error,
                    }
                    for job in state.jobs[-5:]
                ],
            },
        }

    def approve_self_evolve(self, approved: bool) -> dict[str, Any]:
        state = self.store.load_self_evolve_state()
        state.approved = approved
        state.approval_pending = False
        state.interrupted = False if approved else state.interrupted
        if not approved:
            state.active_job_id = None
        self.store.save_self_evolve_state(state)
        return {"approved": state.approved}

    def interrupt_self_evolve(self) -> dict[str, Any]:
        state = self.store.load_self_evolve_state()
        state.interrupted = True
        state.approved = False
        if state.active_job_id:
            for job in state.jobs:
                if job.job_id == state.active_job_id:
                    job.status = "paused"
                    if job.phase == "running":
                        job.phase = "paused"
        self.store.save_self_evolve_state(state)
        return {"interrupted": True}

    def touch_task(self) -> dict[str, Any]:
        state = self.store.load_self_evolve_state()
        state.last_task_at_ms = _now_ms()
        state.approved = False
        state.interrupted = False
        self.store.save_self_evolve_state(state)
        return {"ok": True, "last_task_at_ms": state.last_task_at_ms}

    def maybe_request_self_evolve(self, idle_minutes: int = 10) -> dict[str, Any]:
        state = self.store.load_self_evolve_state()
        idle_ms = idle_minutes * 60_000
        now = _now_ms()
        has_pending = any(job.status in {"pending", "paused"} for job in state.jobs)
        should_prompt = (
            has_pending
            and not state.approved
            and not state.approval_pending
            and state.last_task_at_ms > 0
            and now - state.last_task_at_ms >= idle_ms
        )
        if should_prompt:
            state.approval_pending = True
            state.last_prompted_at_ms = now
            self.store.save_self_evolve_state(state)
        return {
            "should_prompt": should_prompt,
            "approval_pending": state.approval_pending,
            "pending_jobs": len([job for job in state.jobs if job.status in {"pending", "paused"}]),
        }

    def _path_summaries(self, tree: ExperienceTree, episode: EpisodeRecord) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for index, node_id in enumerate(episode.macro_path_ids):
            node = tree.nodes.get(node_id)
            if not node:
                continue
            macro_context = episode.macro_contexts[index] if index < len(episode.macro_contexts) else {}
            summaries.append(
                {
                    "node_id": node_id,
                    "title": node.summary.title,
                    "description": node.summary.description,
                    "detail": node.summary.detail,
                    "risk_level": node.risk_level,
                    "env_context_summary": macro_context.get("env_context_summary") or node.env_context_summary,
                }
            )
        return summaries

    def _candidate_successes(self, tree: ExperienceTree, episode: EpisodeRecord) -> list[dict[str, Any]]:
        candidates: list[tuple[float, dict[str, Any]]] = []
        for episode_id in self.store.list_episode_ids():
            if episode_id == episode.episode_id:
                continue
            candidate = self.store.load_episode(episode_id)
            if not candidate or not candidate.success or candidate.family != episode.family:
                continue
            payload = {
                "task": candidate.task,
                "path": [
                    tree.nodes[node_id].summary.description
                    for node_id in candidate.macro_path_ids
                    if node_id in tree.nodes
                ],
            }
            candidates.append((cosine_similarity(episode.task, candidate.task), payload))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [payload for _, payload in candidates[:12]]

    def _fallback_repaired_summary(self, episode: EpisodeRecord) -> MacroSummary:
        return MacroSummary(
            title="Retry with focused verification",
            description="Re-check the failing local state, validate assumptions, and apply the minimal corrective action",
            detail="Use the same local tools as the failing node, but insert an explicit validation step before mutating state.",
            tool_hints=["shell", "filesystem"],
            env_signals=["failing artifact", "validation target"],
            completion_signals=["validation passes", "local blocker cleared"],
            tags=["repair", "validation"],
            resources=[],
            next_actions=["Reproduce the blocker", "Verify the exact target before editing", "Apply the minimal fix"],
            context_summary="Self-evolve repair macro synthesized from the failing covered path",
            hard_touch=True,
        )

    def _diagnose_failure(
        self,
        tree: ExperienceTree,
        episode: EpisodeRecord,
        model: str,
    ) -> tuple[int, str, MacroSummary]:
        path_summaries = self._path_summaries(tree, episode)
        candidate_successes = self._candidate_successes(tree, episode)
        diagnosis = None
        resolved_model = resolve_analysis_model_name(model)
        if self.client.available and resolved_model:
            try:
                diagnosis = self.client.complete_json(
                    model=resolved_model,
                    messages=build_failure_diagnosis_messages(
                        task=episode.task,
                        path_summaries=path_summaries,
                        failure_reason=episode.failure_reason,
                        candidate_successes=candidate_successes,
                    ),
                )
            except Exception:
                diagnosis = None

        failure_index = max(0, len(episode.macro_path_ids) - 1)
        diagnosis_text = episode.failure_reason or "covered path failed without a clear root cause"
        repaired_summary = self._fallback_repaired_summary(episode)
        if isinstance(diagnosis, dict):
            try:
                failure_index = int(diagnosis.get("failure_index") or failure_index)
            except Exception:
                failure_index = failure_index
            diagnosis_text = str(diagnosis.get("diagnosis") or diagnosis_text)
            repaired_macro = diagnosis.get("repaired_macro") if isinstance(diagnosis.get("repaired_macro"), dict) else {}
            repaired_summary = MacroSummary(
                title=str(repaired_macro.get("title") or repaired_summary.title),
                description=str(repaired_macro.get("description") or repaired_summary.description),
                detail=str(repaired_macro.get("detail") or repaired_summary.detail),
                tool_hints=_unique_keep_order(
                    [str(item) for item in repaired_macro.get("tool_hints", repaired_summary.tool_hints)]
                ),
                env_signals=_unique_keep_order(
                    [str(item) for item in repaired_macro.get("env_signals", repaired_summary.env_signals)]
                ),
                completion_signals=_unique_keep_order(
                    [str(item) for item in repaired_macro.get("completion_signals", repaired_summary.completion_signals)]
                ),
                tags=_unique_keep_order([str(item) for item in repaired_macro.get("tags", repaired_summary.tags)]),
                resources=_unique_keep_order([str(item) for item in repaired_macro.get("resources", repaired_summary.resources)]),
                next_actions=_unique_keep_order(
                    [str(item) for item in repaired_macro.get("next_actions", repaired_summary.next_actions)]
                ),
                context_summary=str(repaired_macro.get("context_summary") or repaired_summary.context_summary),
                hard_touch=bool(repaired_macro.get("hard_touch", repaired_summary.hard_touch)),
            )
        failure_index = max(0, min(failure_index, max(0, len(episode.macro_path_ids) - 1)))
        return failure_index, diagnosis_text, repaired_summary

    def _write_replay_request(self, job: SelfEvolveJob, payload: dict[str, Any]) -> Path:
        request_path = self.store.replay_requests_dir / f"{job.job_id}.json"
        request_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        return request_path

    def _run_replay_command(
        self,
        command_template: str,
        request_path: Path,
        state_dir: Path,
        replay_cwd: str,
        timeout_sec: int,
    ) -> dict[str, Any]:
        formatted = command_template.format(request_path=str(request_path), state_dir=str(state_dir))
        proc = subprocess.run(
            shlex.split(formatted),
            cwd=replay_cwd or None,
            capture_output=True,
            text=True,
            timeout=max(10, timeout_sec),
        )
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or proc.stdout.strip() or "replay command failed"
            raise RuntimeError(stderr)
        text = proc.stdout.strip()
        return json.loads(text or "{}")

    def run_self_evolve_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        tree = self.store.load_tree()
        state = self.store.load_self_evolve_state()
        if state.interrupted:
            return {"ran": False, "reason": "interrupted"}
        if not state.approved:
            return {"ran": False, "reason": "not-approved"}
        job = next((entry for entry in state.jobs if entry.status in {"pending", "paused"}), None)
        if not job:
            return {"ran": False, "reason": "no-pending-job"}
        episode = self.store.load_episode(job.episode_id)
        if not episode:
            job.status = "failed"
            job.last_error = "missing episode"
            self.store.save_self_evolve_state(state)
            return {"ran": False, "reason": "missing-episode"}

        state.active_job_id = job.job_id
        job.status = "running"
        if job.phase == "pending":
            job.phase = "diagnosing"
        self.store.save_self_evolve_state(state)

        model = str(payload.get("model") or episode.runtime_model or "")
        if not job.resume_from:
            failure_index, diagnosis_text, repaired_summary = self._diagnose_failure(tree, episode, model)
            parent_id = (
                tree.nodes[episode.macro_path_ids[failure_index]].parent_id
                if episode.macro_path_ids and episode.macro_path_ids[failure_index] in tree.nodes
                else self._ensure_family_root(tree, episode.family)
            ) or self._ensure_family_root(tree, episode.family)
            job.diagnosis = diagnosis_text
            job.proposed_macro = asdict(repaired_summary)
            job.resume_from = {
                "failure_index": failure_index,
                "parent_id": parent_id,
                "repaired_summary": asdict(repaired_summary),
                "model": model,
            }
            job.phase = "diagnosed"
            self.store.save_self_evolve_state(state)

        if state.interrupted:
            job.status = "paused"
            job.phase = "paused"
            state.active_job_id = None
            self.store.save_self_evolve_state(state)
            return {"ran": False, "reason": "interrupted"}

        replay_command = str(payload.get("replay_command") or "").strip()
        replay_cwd = str(payload.get("replay_cwd") or "").strip()
        replay_timeout_sec = int(payload.get("replay_timeout_sec") or 300)
        if not replay_command:
            job.status = "paused"
            job.phase = "awaiting_replay"
            job.last_error = "self-evolve replay command is not configured"
            state.active_job_id = None
            state.approved = False
            self.store.save_self_evolve_state(state)
            return {"ran": False, "reason": "missing-replay-command", "job_id": job.job_id}

        repaired_summary = MacroSummary(**job.resume_from["repaired_summary"])
        request_payload = {
            "job_id": job.job_id,
            "task": episode.task,
            "family": episode.family,
            "failure_reason": episode.failure_reason,
            "failure_index": job.resume_from["failure_index"],
            "original_episode_id": episode.episode_id,
            "original_macro_path_ids": episode.macro_path_ids,
            "original_events": [asdict(event) for event in episode.primitives],
            "original_metadata": episode.metadata,
            "original_runtime_model": episode.runtime_model,
            "original_executor_model": episode.executor_model,
            "original_session_key": str(episode.metadata.get("session_key") or ""),
            "diagnosis": job.diagnosis,
            "repaired_macro": asdict(repaired_summary),
            "state_dir": str(self.store.root),
            "analysis_model": model,
            "timeout_sec": replay_timeout_sec,
            "replay_workspace_dir": str(episode.metadata.get("workspace_dir") or episode.metadata.get("cwd") or ""),
        }
        request_path = self._write_replay_request(job, request_payload)
        job.resume_from["request_path"] = str(request_path)
        job.phase = "replay-running"
        self.store.save_self_evolve_state(state)

        try:
            replay_result = self._run_replay_command(
                replay_command,
                request_path,
                self.store.root,
                replay_cwd,
                replay_timeout_sec,
            )
        except Exception as error:
            job.status = "paused"
            job.phase = "awaiting_replay"
            job.last_error = str(error)
            state.active_job_id = None
            state.approved = False
            self.store.save_self_evolve_state(state)
            return {"ran": False, "reason": "replay-failed", "job_id": job.job_id, "error": str(error)}

        result_path = self.store.replay_results_dir / f"{job.job_id}.json"
        result_path.write_text(json.dumps(replay_result, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        job.resume_from["result_path"] = str(result_path)
        job.attempt_count += 1

        if replay_result.get("success") is True and isinstance(replay_result.get("events"), list):
            repaired_episode_id = f"{episode.episode_id}-repair-{job.attempt_count}"
            verification = {
                "verified_by_replay": True,
                "job_id": job.job_id,
                "request_path": str(request_path),
                "result_path": str(result_path),
            }
            self.ingest_run(
                {
                    "episode_id": repaired_episode_id,
                    "task": str(replay_result.get("task") or episode.task),
                    "family": episode.family,
                    "success": True,
                    "runtime_model": str(replay_result.get("runtime_model") or job.resume_from.get("model") or model),
                    "executor_model": episode.executor_model,
                    "events": replay_result.get("events"),
                    "metadata": {
                        **episode.metadata,
                        "repaired_from_episode_id": episode.episode_id,
                        "self_evolve_job_id": job.job_id,
                    },
                    "verification": verification,
                    "covered": True,
                }
            )
            tree = self.store.load_tree()
            for node_id in episode.macro_path_ids:
                node = tree.nodes.get(node_id)
                if node and node.pending_repair_count > 0:
                    node.pending_repair_count -= 1
            self.store.save_tree(tree)
            job.status = "completed"
            job.phase = "completed"
            job.last_error = ""
            job.verification = verification
            state.active_job_id = None
            state.approved = False
            self.store.save_self_evolve_state(state)
            return {
                "ran": True,
                "job_id": job.job_id,
                "episode_id": repaired_episode_id,
                "diagnosis": job.diagnosis,
                "verified": True,
            }

        job.status = "paused"
        job.phase = "awaiting_replay"
        job.last_error = str(replay_result.get("failure_reason") or "replay did not produce a successful verified trajectory")
        job.verification = {
            "verified_by_replay": False,
            "request_path": str(request_path),
            "result_path": str(result_path),
        }
        state.active_job_id = None
        state.approved = False
        self.store.save_self_evolve_state(state)
        return {
            "ran": False,
            "reason": "replay-unsuccessful",
            "job_id": job.job_id,
            "error": job.last_error,
        }

    def llm_smoke(self, model: str) -> dict[str, Any]:
        if not self.client.available:
            return {"ok": False, "reason": "client-unavailable"}
        summary = self.client.complete_json(
            model=model,
            messages=build_macro_distill_messages(
                "Patch a failing unit test by inspecting the traceback, opening the referenced file, and editing only the minimal lines.",
                [
                    {
                        "tool_name": "bash",
                        "tool_family": "shell",
                        "action": "run",
                        "resource": "pytest tests/unit/test_math.py -q",
                        "delta_hints": ["test failure surfaced"],
                        "error": "",
                    },
                    {
                        "tool_name": "read_file",
                        "tool_family": "filesystem",
                        "action": "open",
                        "resource": "src/math_utils.py",
                        "delta_hints": ["target file identified"],
                        "error": "",
                    },
                ],
            ),
        )
        required = {
            "title",
            "description",
            "detail",
            "tool_hints",
            "env_signals",
            "completion_signals",
            "resources",
            "next_actions",
            "context_summary",
            "tags",
        }
        return {
            "ok": required.issubset(summary.keys()),
            "keys": sorted(summary.keys()),
        }
