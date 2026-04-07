# GBT Skill Progress

Date: Apr 7 2026

## Scope of this record

This document records what the current GBT implementation has already achieved, which requirements from `AGENTS.md` are already satisfied, and what still remains before this can honestly be called the final, fully realized version of GBT.

## What is implemented now

### 1. OpenClaw plugin form factor

- The project is now implemented as a real OpenClaw plugin package rather than only a prompt skill.
- `openclaw.plugin.json` exists and defines plugin metadata, config schema, and bundled skills.
- `package.json` declares `openclaw.extensions = ["./dist/index.js"]`, so the package has the correct OpenClaw extension entrypoint shape.
- The plugin builds successfully with TypeScript.

### 2. Bundled GBT skill

- A bundled `skills/gbt/SKILL.md` exists.
- The skill explains the operational model of GBT in this version.
- The skill exposes the user-facing commands:
  - `/gbt status`
  - `/gbt match <task>`
  - `/gbt evolve approve`
  - `/gbt evolve reject`

### 3. Python GBT engine

- A Python engine exists under `gbt_skill/`.
- It provides a CLI entrypoint so the OpenClaw plugin can call it directly.
- The engine currently supports:
  - ingesting a completed run
  - normalizing tool events
  - deterministic macro segmentation
  - macro summarization / distillation
  - experience tree construction
  - path matching for new tasks
  - executor prompt generation for covered tasks
  - self-evolve queue management
  - idle approval state
  - one-step self-evolve repair synthesis

### 4. Log distillation into reusable experience

- Finished task logs are distilled into reusable macro nodes.
- Both successful and failed runs are stored as experience input.
- Failed runs are not discarded; they enter the self-evolve queue.
- Tree nodes store reusable summaries, signatures, tags, counts, and source episode links.

### 5. Covered-task cheaper executor switching

- When a task matches existing experience with enough confidence, the plugin can switch to a cheaper executor model.
- The plugin uses `before_model_resolve` to override the model for covered tasks.
- The plugin uses `before_prompt_build` to inject macro-guided execution context for covered tasks.

### 6. Idle-time self-evolve flow

- Failed covered trajectories are queued after run completion.
- The plugin tracks recent task activity.
- If OpenClaw remains idle for the configured period, the plugin can prompt for self-evolve approval.
- Self-evolve only starts after explicit approval.
- New task activity interrupts self-evolve.

### 7. Basic installability and verification

- TypeScript build passes.
- Python tests pass.
- Vitest passes.
- The `gpt-skill` conda environment was created and validated.
- A live `gpt-5.4-mini` smoke test for structured JSON distillation passes.

## Which project goals are already achieved

### Goal: make GBT a real OpenClaw-compatible plugin

Status: largely achieved

- The implementation is no longer just a conceptual prototype.
- It is packaged as a plugin with a manifest, config schema, bundled skill, and compiled entrypoint.
- The plugin shape is consistent with OpenClaw's discovery / install expectations.

### Goal: distill user task logs into reusable experience

Status: achieved at core level

- Logs are converted into macro-level reusable nodes.
- Experience is stored in a persistent tree-like structure.
- Success and failure are both preserved as reusable operational memory inputs.

### Goal: support cheaper single-step executor on covered tasks

Status: achieved at first working version

- Covered tasks can trigger model override to a cheaper executor.
- The executor receives macro-by-macro guidance from the tree instead of fully free long-horizon planning.

### Goal: use stronger model capacity for self-evolve instead of every run

Status: partially achieved

- Failed covered runs are isolated into a self-evolve queue.
- Self-evolve uses diagnosis / repair synthesis separately from normal execution.
- This already reflects the intended decoupling between online execution and offline repair.

### Goal: idle-triggered, user-approved self-evolve

Status: achieved at workflow level

- Idle detection exists.
- Explicit user approval exists.
- New incoming work interrupts self-evolve.

## What is still not fully landed

### 1. Verified OpenClaw replay-and-repair is now landed at a working level

What exists now:

- built-in replay runner automatically available even when the plugin config leaves `selfEvolveReplayCommand` empty
- silent OpenClaw re-execution in a fresh replay session
- real transcript capture from the replayed OpenClaw session
- tool-level event extraction from transcript into GBT-ingestable events
- replay verification before repaired trajectories are written back into the tree
- iterative retry loop that can strengthen the repair prompt after a failed replay attempt

What still remains to strengthen later:

- richer attempt checkpointing inside a multi-attempt replay session
- more calibrated success verification for hard long-horizon tasks
- stronger environment-specific repair plans for very complex failures

### 2. Resume-from-interruption for self-evolve is still shallow

What exists now:

- interruption state
- paused job status

What is still missing:

- checkpointing the internal repair attempt state
- resuming from a precise intermediate repair point
- continuing a partially completed repair run instead of redoing the whole repair attempt

### 3. Node metadata is not yet rich enough for the final target quality bar

Current nodes store:

- reusable summary
- coarse signatures
- tags
- counts
- source episode links

Still needed for the strongest version:

- richer environment metadata
- more explicit tool invocation templates
- stronger preconditions / completion contracts
- better local execution constraints
- more detailed reusable executor guidance derived from logs

### 4. Coverage / routing / matching is still heuristic

Current implementation uses lightweight similarity heuristics.

That is acceptable for the current working version, but still below the final target standard because:

- routing is not yet robust enough for difficult task-family boundaries
- coverage is not yet calibrated enough for hard production decisions
- path matching is not yet strong enough for maximal executor reliability

### 5. Recovery is not implemented at the paper-level depth

The current system can guide covered execution, but it does not yet implement the full stronger recovery behavior described in the paper-style target:

- explicit feasibility preconditions
- risk-aware shortest-path recovery
- real recovery path execution over the tree

### 6. Safety gate system is intentionally not implemented in this version

This is expected and aligned with `AGENTS.md`.

Not implemented on purpose:

- agent safety gate library
- unsafe-window gate synthesis
- monotone safety gate updates

This omission is not a bug for this version. It is an explicit scope decision.

## Current quality assessment

### Is the current version usable?

Yes, as a first real pluginized GBT core.

It is already useful for:

- turning OpenClaw logs into persistent reusable experience
- reducing repeated long-horizon planning on covered tasks
- queueing failed covered runs for later repair
- running a user-approved idle self-evolve workflow

### Is the current version easy to use?

Moderately yes, but not yet at the final polished standard.

Why it is already reasonably usable:

- plugin packaging exists
- bundled skill exists
- commands exist
- core flow is automated

Why it is not yet at the final bar:

- tree guidance still needs richer metadata
- coverage decisions still need stronger reliability
- self-evolve now has true replay-backed verified repair completion, but the hardest long-horizon cases still need stronger retry policy and checkpoint depth

### Is this already the final perfect GBT?

No.

It is better described as:

- a real working first pluginized implementation of GBT core
- with actual OpenClaw integration
- with actual log distillation
- with actual tree-guided cheaper execution
- with actual idle approval and self-evolve queueing

But it is not yet the fully completed final GBT-SE system.

## What remains before the final version

Priority 1:

- Strengthen tree node metadata so each node carries enough operational detail to robustly drive a cheaper single-step executor.

Priority 2:

- Improve routing, coverage, and path matching so cheaper-model switching is more reliable and coverage decisions are more trustworthy.

Priority 3:

- Add stronger recovery behavior instead of only direct matched-path execution.

Priority 4:

- Add deeper interruption checkpoints for self-evolve so repair work resumes from internal progress rather than only from job-level pause state.

## Bottom line

As of Apr 7 2026, GBT is no longer just an idea or a paper-aligned sketch.
It is now a real OpenClaw pluginized implementation with a working core loop.

However, the current version should still be treated as:

- a strong first usable version
- not yet the final fully realized version
- not yet the maximum-quality GBT-SE system requested in the long-term target

The main remaining gap is verified self-evolve replay-and-repair in the real OpenClaw execution loop.
