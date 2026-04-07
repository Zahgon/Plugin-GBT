from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import EpisodeRecord, ExperienceTree, MacroNode, RuntimeGuidance, SelfEvolveJob, SelfEvolveState


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


class GBTStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.tree_path = self.root / "tree.json"
        self.episodes_dir = self.root / "episodes"
        self.runtime_dir = self.root / "runtime"
        self.self_evolve_path = self.root / "self_evolve.json"
        self.self_evolve_dir = self.root / "self_evolve"
        self.replay_requests_dir = self.self_evolve_dir / "requests"
        self.replay_results_dir = self.self_evolve_dir / "results"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.replay_requests_dir.mkdir(parents=True, exist_ok=True)
        self.replay_results_dir.mkdir(parents=True, exist_ok=True)

    def load_tree(self) -> ExperienceTree:
        raw = _read_json(self.tree_path, None)
        if raw is None:
            return ExperienceTree()
        from .models import MacroSummary

        nodes = {
            node_id: MacroNode(
                id=node_raw["id"],
                family=node_raw["family"],
                parent_id=node_raw.get("parent_id"),
                signature=node_raw.get("signature", {}),
                summary=MacroSummary(**node_raw["summary"]),
                node_type=node_raw.get("node_type", "macro"),
                success_count=node_raw.get("success_count", 0),
                failure_count=node_raw.get("failure_count", 0),
                source_episode_ids=node_raw.get("source_episode_ids", []),
                child_ids=node_raw.get("child_ids", []),
                pending_repair_count=node_raw.get("pending_repair_count", 0),
                last_error=node_raw.get("last_error", ""),
                risk_level=node_raw.get("risk_level", 0),
                hard_touch=node_raw.get("hard_touch", False),
                resource_types=node_raw.get("resource_types", []),
                env_signature=node_raw.get("env_signature", {}),
                preconditions=node_raw.get("preconditions", []),
                env_context_summary=node_raw.get("env_context_summary", ""),
                selection_stats=node_raw.get("selection_stats", {}),
            )
            for node_id, node_raw in raw.get("nodes", {}).items()
        }
        return ExperienceTree(
            version=raw.get("version", 2),
            roots_by_family=raw.get("roots_by_family", {}),
            nodes=nodes,
            family_prototypes=raw.get("family_prototypes", {}),
        )

    def save_tree(self, tree: ExperienceTree) -> None:
        payload = {
            "version": tree.version,
            "roots_by_family": tree.roots_by_family,
            "nodes": {node_id: asdict(node) for node_id, node in tree.nodes.items()},
            "family_prototypes": tree.family_prototypes,
        }
        _atomic_write_json(self.tree_path, payload)

    def save_episode(self, episode: EpisodeRecord) -> None:
        _atomic_write_json(self.episodes_dir / f"{episode.episode_id}.json", asdict(episode))

    def load_episode(self, episode_id: str) -> EpisodeRecord | None:
        raw = _read_json(self.episodes_dir / f"{episode_id}.json", None)
        if raw is None:
            return None
        from .models import PrimitiveEvent

        primitives = [PrimitiveEvent(**entry) for entry in raw.get("primitives", [])]
        return EpisodeRecord(
            episode_id=raw["episode_id"],
            task=raw["task"],
            family=raw["family"],
            task_fingerprint=raw["task_fingerprint"],
            success=raw["success"],
            primitives=primitives,
            macro_path_ids=raw.get("macro_path_ids", []),
            runtime_model=raw.get("runtime_model", ""),
            executor_model=raw.get("executor_model", ""),
            failure_reason=raw.get("failure_reason", ""),
            metadata=raw.get("metadata", {}),
            macro_contexts=raw.get("macro_contexts", []),
            covered=raw.get("covered", False),
            verification=raw.get("verification", {}),
        )

    def list_episode_ids(self) -> list[str]:
        if not self.episodes_dir.exists():
            return []
        return sorted(path.stem for path in self.episodes_dir.glob("*.json"))

    def save_runtime_guidance(self, guidance: RuntimeGuidance) -> None:
        _atomic_write_json(self.runtime_dir / f"{guidance.session_key}.json", asdict(guidance))

    def load_runtime_guidance(self, session_key: str) -> RuntimeGuidance | None:
        raw = _read_json(self.runtime_dir / f"{session_key}.json", None)
        if raw is None:
            return None
        return RuntimeGuidance(**raw)

    def load_self_evolve_state(self) -> SelfEvolveState:
        raw = _read_json(self.self_evolve_path, None)
        if raw is None:
            return SelfEvolveState()
        jobs = [SelfEvolveJob(**entry) for entry in raw.get("jobs", [])]
        return SelfEvolveState(
            enabled=raw.get("enabled", True),
            approved=raw.get("approved", False),
            approval_pending=raw.get("approval_pending", False),
            active_job_id=raw.get("active_job_id"),
            interrupted=raw.get("interrupted", False),
            last_task_at_ms=raw.get("last_task_at_ms", 0),
            last_prompted_at_ms=raw.get("last_prompted_at_ms", 0),
            jobs=jobs,
        )

    def save_self_evolve_state(self, state: SelfEvolveState) -> None:
        _atomic_write_json(self.self_evolve_path, asdict(state))
