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
    pass


def _safe_str(value: Any) -> str:
    pass


def _unique_keep_order(values: list[str]) -> list[str]:
    pass


def _family_from_text(task: str) -> str:
    pass


def _tool_family(tool_name: str) -> str:
    pass


def _resource_from_args(args: dict[str, Any]) -> str:
    pass


def _extract_domain(resource: str) -> str:
    pass


def _resource_kind(resource: str) -> str:
    pass


def _path_roots(resource: str) -> list[str]:
    pass


def _command_tokens(resource: str) -> list[str]:
    pass


def _hard_touch(tool_family: str, resource: str, action: str) -> bool:
    pass


def _softmax(scores: dict[str, float], temperature: float = 0.05) -> dict[str, float]:
    pass


class GBTEngine:
    def __init__(self, state_dir: str | Path) -> None:
        self.store = GBTStore(state_dir)
        self.store.ensure()
        self.client = ModelClient()

    def normalize_events(self, payload: dict[str, Any]) -> list[PrimitiveEvent]:
        pass

    def segment_macros(self, events: list[PrimitiveEvent]) -> list[list[PrimitiveEvent]]:
        pass

    def _compute_env_signature(self, events: list[PrimitiveEvent], task: str = "") -> dict[str, Any]:
        pass

    def _compute_risk_level(self, events: list[PrimitiveEvent]) -> tuple[int, bool]:
        pass

    def _build_preconditions(
        self,
        events: list[PrimitiveEvent],
        env_signature: dict[str, Any],
        summary: MacroSummary,
    ) -> list[dict[str, Any]]:
        pass

    def _check_preconditions(self, node: MacroNode, env_summary: dict[str, Any]) -> tuple[bool, list[str]]:
        pass

    def _cluster_key(self, signature: dict[str, Any], risk_level: int, env_summary: dict[str, Any]) -> str:
        pass

    def _selection_success_rate(self, node: MacroNode, cluster_key: str) -> float:
        pass

    def _record_selection_outcome(self, node: MacroNode, cluster_key: str, success: bool) -> None:
        pass

    def _fallback_macro_summary(self, task: str, events: list[PrimitiveEvent]) -> MacroSummary:
        pass

    def summarize_macro(self, task: str, events: list[PrimitiveEvent], model: str = "") -> MacroSummary:
        pass

    def _summarize_local_context(
        self,
        task: str,
        summary: MacroSummary,
        events: list[PrimitiveEvent],
        model: str = "",
    ) -> str:
        pass

    def _ensure_family_root(self, tree: ExperienceTree, family: str) -> str:
        pass

    def _build_signature(self, events: list[PrimitiveEvent], summary: MacroSummary) -> dict[str, Any]:
        pass

    def _find_merge_candidate(
        self,
        tree: ExperienceTree,
        parent_id: str,
        signature: dict[str, Any],
        summary: MacroSummary,
    ) -> str | None:
        pass

    def ingest_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        pass

    def _route_families(self, task: str, tree: ExperienceTree) -> tuple[str, dict[str, float]]:
        pass

    def _env_summary_for_runtime(self, task: str, last_tool_events: list[dict[str, Any]]) -> dict[str, Any]:
        pass

    def _score_child(self, task: str, child: MacroNode, env_summary: dict[str, Any]) -> float:
        pass

    def match_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        pass

    def _current_node(self, tree: ExperienceTree, guidance: RuntimeGuidance) -> MacroNode | None:
        pass

    def _candidate_success_leaves(self, tree: ExperienceTree, family: str) -> list[MacroNode]:
        pass

    def _env_similarity(self, left: dict[str, Any], right: dict[str, Any]) -> float:
        pass

    def _path_to_root(self, tree: ExperienceTree, node_id: str) -> list[str]:
        pass

    def _recovery_suffix_from_ancestor(self, tree: ExperienceTree, ancestor_id: str, leaf_id: str) -> list[str]:
        pass

    def _recovery_path_cost(self, tree: ExperienceTree, path_ids: list[str], lam: float = 0.5) -> float:
        pass

    def _plan_recovery(self, tree: ExperienceTree, guidance: RuntimeGuidance) -> list[str]:
        pass

    def _build_executor_prompt(self, tree: ExperienceTree, guidance: RuntimeGuidance) -> str:
        pass

    def build_runtime_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        pass

    def _advance_runtime_guidance(
        self,
        tree: ExperienceTree,
        guidance: RuntimeGuidance,
        event: PrimitiveEvent,
    ) -> None:
        pass

    def record_tool_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        pass

    def status(self) -> dict[str, Any]:
        pass

    def approve_self_evolve(self, approved: bool) -> dict[str, Any]:
        pass

    def interrupt_self_evolve(self) -> dict[str, Any]:
        pass

    def touch_task(self) -> dict[str, Any]:
        pass

    def maybe_request_self_evolve(self, idle_minutes: int = 10) -> dict[str, Any]:
        pass

    def _path_summaries(self, tree: ExperienceTree, episode: EpisodeRecord) -> list[dict[str, Any]]:
        pass

    def _candidate_successes(self, tree: ExperienceTree, episode: EpisodeRecord) -> list[dict[str, Any]]:
        pass

    def _fallback_repaired_summary(self, episode: EpisodeRecord) -> MacroSummary:
        pass

    def _diagnose_failure(
        self,
        tree: ExperienceTree,
        episode: EpisodeRecord,
        model: str,
    ) -> tuple[int, str, MacroSummary]:
        pass

    def _write_replay_request(self, job: SelfEvolveJob, payload: dict[str, Any]) -> Path:
        pass

    def _run_replay_command(
        self,
        command_template: str,
        request_path: Path,
        state_dir: Path,
        replay_cwd: str,
        timeout_sec: int,
    ) -> dict[str, Any]:
        pass

    def run_self_evolve_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        pass

    def llm_smoke(self, model: str) -> dict[str, Any]:
        pass
