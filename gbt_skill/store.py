from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import EpisodeRecord, ExperienceTree, MacroNode, RuntimeGuidance, SelfEvolveJob, SelfEvolveState


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    pass


def _read_json(path: Path, default: Any) -> Any:
    pass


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
        pass

    def load_tree(self) -> ExperienceTree:
        pass

    def save_tree(self, tree: ExperienceTree) -> None:
        pass

    def save_episode(self, episode: EpisodeRecord) -> None:
        pass

    def load_episode(self, episode_id: str) -> EpisodeRecord | None:
        pass

    def list_episode_ids(self) -> list[str]:
        pass

    def save_runtime_guidance(self, guidance: RuntimeGuidance) -> None:
        pass

    def load_runtime_guidance(self, session_key: str) -> RuntimeGuidance | None:
        pass

    def load_self_evolve_state(self) -> SelfEvolveState:
        pass

    def save_self_evolve_state(self, state: SelfEvolveState) -> None:
        pass
