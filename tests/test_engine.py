from __future__ import annotations

import json
from pathlib import Path

from gbt_skill.engine import GBTEngine


def make_engine(tmp_path: Path) -> GBTEngine:
    engine = GBTEngine(tmp_path / "state")
    engine.client._client = None
    return engine


def write_replay_script(tmp_path: Path) -> Path:
    script = tmp_path / "mock_replay.py"
    script.write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "import json",
                "import sys",
                "",
                "request = json.loads(open(sys.argv[1], 'r', encoding='utf-8').read())",
                "payload = {",
                "    'success': True,",
                "    'task': request['task'],",
                "    'runtime_model': 'gpt-5.4-mini',",
                "    'events': [",
                "        {",
                "            'tool_name': 'bash',",
                "            'args': {'command': 'pytest tests/test_repo.py -q'},",
                "            'delta_hints': ['failure reproduced']",
                "        },",
                "        {",
                "            'tool_name': 'read_file',",
                "            'args': {'path': 'src/repo.py'},",
                "            'delta_hints': ['target file identified']",
                "        },",
                "        {",
                "            'tool_name': 'write_file',",
                "            'args': {'path': 'src/repo.py'},",
                "            'delta_hints': ['minimal fix applied']",
                "        },",
                "    ],",
                "}",
                "print(json.dumps(payload))",
            ]
        ),
        encoding="utf-8",
    )
    return script


def test_ingest_run_builds_richer_tree_metadata(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    result = engine.ingest_run(
        {
            "episode_id": "ep-success-1",
            "task": "Fix the failing parser test by editing the parser file and rerunning pytest.",
            "success": True,
            "events": [
                {
                    "tool_name": "bash",
                    "args": {"command": "pytest tests/test_parser.py -q"},
                    "delta_hints": ["test failure surfaced"],
                },
                {
                    "tool_name": "read_file",
                    "args": {"path": "src/parser.py"},
                    "delta_hints": ["target file identified"],
                },
                {
                    "tool_name": "write_file",
                    "args": {"path": "src/parser.py"},
                    "delta_hints": ["file updated"],
                },
            ],
        }
    )
    status = engine.status()
    tree = engine.store.load_tree()
    assert result["success"] is True
    assert status["node_count"] >= 2
    assert status["episode_count"] == 1

    macro_node = tree.nodes[result["path_ids"][0]]
    assert macro_node.risk_level >= 1
    assert macro_node.env_signature["tool_families"]
    assert macro_node.preconditions
    assert macro_node.env_context_summary


def test_ingest_run_normalizes_openai_runtime_model_for_analysis(tmp_path: Path, monkeypatch) -> None:
    engine = GBTEngine(tmp_path / "state")
    engine.client._client = object()
    used_models: list[str] = []

    def fake_complete_json(*, model: str, messages: list[dict[str, str]], temperature: float = 0.0) -> dict:
        used_models.append(model)
        return {
            "title": "Patch the target file",
            "description": "Apply the minimal code change.",
            "detail": "Read the traceback-targeted file, patch it, and rerun the test.",
            "tool_hints": ["bash", "read_file", "write_file"],
            "env_signals": ["traceback", "source file"],
            "completion_signals": ["test passes"],
            "tags": ["code", "repair"],
            "reusable": True,
            "resources": ["src/parser.py"],
            "next_actions": ["read the file", "edit the file", "rerun pytest"],
            "context_summary": "Patch the traceback-targeted parser file and verify with pytest.",
            "hard_touch": True,
            "exact_targets": ["src/parser.py"],
            "constraints": ["only change the minimal lines"],
            "next_steps": ["rerun pytest tests/test_parser.py -q"],
            "concise_context": "Operate on src/parser.py and verify with pytest.",
        }

    monkeypatch.setattr(engine.client, "complete_json", fake_complete_json)

    engine.ingest_run(
        {
            "episode_id": "ep-openai-runtime-model",
            "task": "Fix the failing parser test by editing the parser file and rerunning pytest.",
            "success": True,
            "runtime_model": "openai/gpt-5.4",
            "events": [
                {"tool_name": "bash", "args": {"command": "pytest tests/test_parser.py -q"}},
                {"tool_name": "read_file", "args": {"path": "src/parser.py"}},
                {"tool_name": "write_file", "args": {"path": "src/parser.py"}},
            ],
        }
    )

    assert used_models
    assert set(used_models) == {"gpt-5.4"}


def test_runtime_guidance_tracks_spine_and_recovery(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    engine.ingest_run(
        {
            "episode_id": "ep-success-a",
            "task": "Fix the failing repo test by inspecting the traceback and editing the referenced source file.",
            "success": True,
            "events": [
                {"tool_name": "bash", "args": {"command": "pytest tests/test_repo.py -q"}},
                {"tool_name": "read_file", "args": {"path": "src/repo.py"}},
            ],
        }
    )
    engine.ingest_run(
        {
            "episode_id": "ep-success-b",
            "task": "Fix the failing repo test by checking the source file and then patching the implementation.",
            "success": True,
            "events": [
                {"tool_name": "bash", "args": {"command": "pytest tests/test_repo.py -q"}},
                {"tool_name": "python", "args": {"path": "src/repo.py", "command": "python tools/repair.py"}},
            ],
        }
    )

    match = engine.match_task(
        {
            "session_key": "sess-1",
            "task": "Fix the failing repo test by editing the referenced source file.",
            "cheaper_model": "gpt-4.1-mini",
            "coverage_threshold": 0.2,
        }
    )
    assert match["covered"] is True
    assert match["current_node_id"]

    engine.record_tool_event(
        {
            "session_key": "sess-1",
            "phase": "after",
            "tool_name": "bash",
            "params": {"command": "pytest tests/test_repo.py -q", "path": "src/repo.py"},
            "result": "failing line located",
        }
    )
    runtime = engine.build_runtime_context({"session_key": "sess-1"})
    assert runtime["spine_ids"]

    engine.record_tool_event(
        {
            "session_key": "sess-1",
            "phase": "after",
            "tool_name": "bash",
            "params": {"command": "pytest tests/test_repo.py -q", "path": "src/repo.py"},
            "error": "still blocked",
        }
    )
    engine.record_tool_event(
        {
            "session_key": "sess-1",
            "phase": "after",
            "tool_name": "bash",
            "params": {"command": "pytest tests/test_repo.py -q", "path": "src/repo.py"},
            "error": "still blocked",
        }
    )
    runtime = engine.build_runtime_context({"session_key": "sess-1"})
    assert runtime["blocked_count"] >= 2
    assert runtime["recovery_path_ids"]


def test_failure_run_pauses_without_replay_command(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    engine.ingest_run(
        {
            "episode_id": "ep-fail-1",
            "task": "Repair the migration script after the failing deploy step.",
            "success": False,
            "failure_reason": "The fix edited the wrong migration file.",
            "events": [
                {"tool_name": "bash", "args": {"command": "deploy --dry-run"}},
                {"tool_name": "read_file", "args": {"path": "migrations/001.sql"}},
                {"tool_name": "write_file", "args": {"path": "migrations/001.sql"}, "error": "wrong file"},
            ],
        }
    )
    engine.touch_task()
    prompt = engine.maybe_request_self_evolve(idle_minutes=0)
    assert prompt["should_prompt"] is True

    engine.approve_self_evolve(True)
    evolve = engine.run_self_evolve_once({})
    state = engine.store.load_self_evolve_state()
    assert evolve["ran"] is False
    assert evolve["reason"] == "missing-replay-command"
    assert state.jobs[0].status == "paused"
    assert state.jobs[0].phase == "awaiting_replay"


def test_verified_self_evolve_replay_ingests_successful_repair(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    engine.ingest_run(
        {
            "episode_id": "ep-success-seed",
            "task": "Fix the failing repo test by reading the source file and applying the minimal patch.",
            "success": True,
            "events": [
                {"tool_name": "bash", "args": {"command": "pytest tests/test_repo.py -q"}},
                {"tool_name": "read_file", "args": {"path": "src/repo.py"}},
                {"tool_name": "write_file", "args": {"path": "src/repo.py"}},
            ],
        }
    )
    failed = engine.ingest_run(
        {
            "episode_id": "ep-fail-seed",
            "task": "Fix the failing repo test by patching the referenced file.",
            "success": False,
            "failure_reason": "patched the wrong file",
            "events": [
                {"tool_name": "bash", "args": {"command": "pytest tests/test_repo.py -q"}},
                {"tool_name": "read_file", "args": {"path": "src/wrong.py"}},
                {"tool_name": "write_file", "args": {"path": "src/wrong.py"}, "error": "wrong target"},
            ],
        }
    )

    replay_script = write_replay_script(tmp_path)
    engine.touch_task()
    engine.maybe_request_self_evolve(idle_minutes=0)
    engine.approve_self_evolve(True)
    result = engine.run_self_evolve_once(
        {
            "replay_command": f"python3 {replay_script} {{request_path}}",
            "replay_timeout_sec": 60,
        }
    )

    tree = engine.store.load_tree()
    state = engine.store.load_self_evolve_state()
    repaired_episode = engine.store.load_episode(result["episode_id"])
    failed_tail = tree.nodes[failed["path_ids"][-1]]

    assert result["ran"] is True
    assert result["verified"] is True
    assert repaired_episode is not None
    assert repaired_episode.verification["verified_by_replay"] is True
    assert state.jobs[-1].status == "completed"
    assert failed_tail.pending_repair_count == 0
