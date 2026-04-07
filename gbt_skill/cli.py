from __future__ import annotations

import argparse
import json
import sys

from .engine import GBTEngine


def _read_payload() -> dict:
    if sys.stdin.isatty():
        return {}
    raw = sys.stdin.read().strip()
    return json.loads(raw) if raw else {}


def main() -> int:
    parser = argparse.ArgumentParser(description="GBT skill engine CLI")
    parser.add_argument("command")
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    engine = GBTEngine(args.state_dir)
    payload = _read_payload()

    if args.command == "ingest-run":
        result = engine.ingest_run(payload)
    elif args.command == "match-task":
        result = engine.match_task(payload)
    elif args.command == "build-runtime-context":
        result = engine.build_runtime_context(payload)
    elif args.command == "record-tool-event":
        result = engine.record_tool_event(payload)
    elif args.command == "status":
        result = engine.status()
    elif args.command == "approve-evolve":
        approved = bool(payload.get("approved"))
        result = engine.approve_self_evolve(approved)
    elif args.command == "interrupt-evolve":
        result = engine.interrupt_self_evolve()
    elif args.command == "touch-task":
        result = engine.touch_task()
    elif args.command == "maybe-request-evolve":
        result = engine.maybe_request_self_evolve(int(payload.get("idle_minutes") or 10))
    elif args.command == "run-evolve-once":
        if args.model and "model" not in payload:
            payload["model"] = args.model
        result = engine.run_self_evolve_once(payload)
    elif args.command == "test-llm":
        model = args.model or payload.get("model") or "gpt-5.4-mini"
        result = engine.llm_smoke(model)
    else:
        raise SystemExit(f"unknown command: {args.command}")

    sys.stdout.write(json.dumps(result, ensure_ascii=True))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
