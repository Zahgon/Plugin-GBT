import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { OpenClawPluginApi, OpenClawPluginService } from "openclaw/plugin-sdk/core";

type PluginConfig = {
  pythonExecutable?: string;
  stateSubdir?: string;
  cheaperModel?: string;
  cheaperProvider?: string;
  coverageThreshold?: number;
  idleMinutes?: number;
  distillModel?: string;
  enforceToolAllowlist?: boolean;
  selfEvolveReplayCommand?: string;
  selfEvolveReplayCwd?: string;
  selfEvolveReplayTimeoutSec?: number;
};

type JsonRecord = Record<string, unknown>;
const pluginRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function buildPythonEnv(): NodeJS.ProcessEnv {
  const env = { ...process.env };
  const current = env.PYTHONPATH?.trim();
  env.PYTHONPATH = current ? `${pluginRoot}${path.delimiter}${current}` : pluginRoot;
  return env;
}

function safeString(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function safeSessionKey(ctx: Record<string, unknown>): string {
  return safeString(ctx.sessionKey) || safeString(ctx.conversationId) || "default";
}

function joinModelRef(provider: unknown, model: unknown): string {
  const providerText = safeString(provider).trim();
  const modelText = safeString(model).trim();
  if (providerText && modelText) {
    return `${providerText}/${modelText}`;
  }
  return modelText || providerText;
}

function resolveBuiltInReplayCommand(cfg: PluginConfig): string {
  const configured = cfg.selfEvolveReplayCommand?.trim();
  if (configured) {
    return configured;
  }
  const pythonExecutable = cfg.pythonExecutable?.trim() || "python3";
  return `${pythonExecutable} -m gbt_skill.replay_runner {request_path}`;
}

function resolveStateDir(api: OpenClawPluginApi, cfg: PluginConfig): string {
  const root = api.runtime.state.resolveStateDir();
  return path.join(root, cfg.stateSubdir?.trim() || "gbt-skill");
}

function runEngine(api: OpenClawPluginApi, cfg: PluginConfig, command: string, payload: JsonRecord = {}) {
  const pythonExecutable = cfg.pythonExecutable?.trim() || "python3";
  const stateDir = resolveStateDir(api, cfg);
  const proc = spawnSync(
    pythonExecutable,
    ["-m", "gbt_skill.cli", command, "--state-dir", stateDir, ...(cfg.distillModel ? ["--model", cfg.distillModel] : [])],
    {
      input: JSON.stringify(payload),
      cwd: pluginRoot,
      encoding: "utf-8",
      env: buildPythonEnv(),
    },
  );
  if (proc.status !== 0) {
    throw new Error(proc.stderr?.trim() || proc.stdout?.trim() || `GBT engine failed for ${command}`);
  }
  const text = proc.stdout?.trim() || "{}";
  return JSON.parse(text) as JsonRecord;
}

function spawnEvolve(api: OpenClawPluginApi, cfg: PluginConfig) {
  const pythonExecutable = cfg.pythonExecutable?.trim() || "python3";
  const stateDir = resolveStateDir(api, cfg);
  const child = spawn(
    pythonExecutable,
    ["-m", "gbt_skill.cli", "run-evolve-once", "--state-dir", stateDir, ...(cfg.distillModel ? ["--model", cfg.distillModel] : [])],
    {
      cwd: pluginRoot,
      stdio: ["pipe", "pipe", "pipe"],
      env: buildPythonEnv(),
    },
  );
  child.stdin.write(
    JSON.stringify({
      replay_command: resolveBuiltInReplayCommand(cfg),
      replay_cwd: cfg.selfEvolveReplayCwd ?? "",
      replay_timeout_sec: cfg.selfEvolveReplayTimeoutSec ?? 300,
    }),
  );
  child.stdin.end();
  return child;
}

function extractPrompt(event: JsonRecord): string {
  return safeString(event.prompt) || safeString(event.content) || safeString(event.userText);
}

function buildTaskMessage(commandLabel: string) {
  return [
    "OpenClaw GBT has pending failed trajectories to self-evolve.",
    `Run ${commandLabel} approve to let GBT start the idle repair loop.`,
    `Run ${commandLabel} reject to keep the queue paused.`,
  ].join("\n");
}

const plugin = {
  id: "gbt-skill",
  name: "GBT Plugin",
  description: "Log-distilled reusable experience trees with idle self-evolution for OpenClaw agents.",
  configSchema: {
    type: "object",
    additionalProperties: false,
    properties: {
      pythonExecutable: { type: "string", default: "python3" },
      stateSubdir: { type: "string", default: "gbt-skill" },
      cheaperModel: { type: "string", default: "" },
      cheaperProvider: { type: "string" },
      coverageThreshold: { type: "number", minimum: 0.3, maximum: 0.95, default: 0.6 },
      idleMinutes: { type: "integer", minimum: 1, maximum: 120, default: 10 },
      distillModel: { type: "string", default: "" },
      enforceToolAllowlist: { type: "boolean", default: false },
      selfEvolveReplayCommand: { type: "string", default: "" },
      selfEvolveReplayCwd: { type: "string", default: "" },
      selfEvolveReplayTimeoutSec: { type: "integer", minimum: 30, maximum: 3600, default: 300 },
    },
  },
  register(api: OpenClawPluginApi) {
    const cfg = (api.pluginConfig ?? {}) as PluginConfig;
    let evolveChild: ReturnType<typeof spawnEvolve> | null = null;
    let tickHandle: ReturnType<typeof setInterval> | null = null;
    let lastActiveSessionKey = "default";

    const queueApprovalPrompt = () => {
      try {
        api.runtime.system.enqueueSystemEvent(buildTaskMessage("/gbt evolve"), {
          sessionKey: lastActiveSessionKey,
          contextKey: `gbt:self-evolve:${Date.now()}`,
        });
      } catch (error) {
        api.logger.warn?.(`gbt-skill: failed to enqueue idle approval prompt: ${String(error)}`);
      }
    };

    const ensureEvolveStopped = () => {
      if (evolveChild) {
        evolveChild.kill("SIGTERM");
        evolveChild = null;
      }
      try {
        runEngine(api, cfg, "interrupt-evolve", {});
      } catch (error) {
        api.logger.warn?.(`gbt-skill: failed to interrupt self-evolve: ${String(error)}`);
      }
    };

    const idleService: OpenClawPluginService = {
      id: "gbt-idle-evolve",
      start: async () => {
        const tick = async () => {
          const maybe = runEngine(api, cfg, "maybe-request-evolve", {
            idle_minutes: cfg.idleMinutes ?? 10,
          });
          if (maybe.should_prompt === true) {
            queueApprovalPrompt();
            return;
          }
          const status = runEngine(api, cfg, "status", {});
          const selfEvolve = (status.self_evolve ?? {}) as JsonRecord;
          const approved = selfEvolve.approved === true;
          const activeJobId = safeString(selfEvolve.active_job_id);
          if (approved && !activeJobId && !evolveChild) {
            evolveChild = spawnEvolve(api, cfg);
            evolveChild.on("exit", () => {
              evolveChild = null;
            });
          }
        };

        await tick().catch((error) => {
          api.logger.warn?.(`gbt-skill: idle tick failed: ${String(error)}`);
        });
        tickHandle = setInterval(() => {
          tick().catch((error) => {
            api.logger.warn?.(`gbt-skill: idle tick failed: ${String(error)}`);
          });
        }, 30_000);
        tickHandle.unref?.();
      },
      stop: async () => {
        if (tickHandle) {
          clearInterval(tickHandle);
          tickHandle = null;
        }
        ensureEvolveStopped();
      },
    };

    api.registerService(idleService);

    api.registerCommand({
      name: "gbt",
      description: "Inspect the GBT tree, approve idle self-evolve, or view routing status.",
      acceptsArgs: true,
      handler: async (ctx) => {
        const args = (ctx.args ?? "").trim();
        const [head, ...rest] = args.split(/\s+/).filter(Boolean);
        if (!head || head === "status") {
          const status = runEngine(api, cfg, "status", {});
          return { text: JSON.stringify(status, null, 2) };
        }
        if (head === "match") {
          const task = rest.join(" ").trim();
          const result = runEngine(api, cfg, "match-task", {
            session_key: "manual",
            task,
            cheaper_model: cfg.cheaperModel ?? "",
            cheaper_provider: cfg.cheaperProvider ?? "",
            coverage_threshold: cfg.coverageThreshold ?? 0.6,
          });
          return { text: JSON.stringify(result, null, 2) };
        }
        if (head === "evolve") {
          const action = (rest[0] ?? "").toLowerCase();
          if (action === "approve") {
            const result = runEngine(api, cfg, "approve-evolve", { approved: true });
            api.runtime.system.requestHeartbeatNow();
            return { text: `GBT self-evolve approved: ${JSON.stringify(result)}` };
          }
          if (action === "reject") {
            ensureEvolveStopped();
            const result = runEngine(api, cfg, "approve-evolve", { approved: false });
            return { text: `GBT self-evolve rejected: ${JSON.stringify(result)}` };
          }
          return { text: "Usage:\n/gbt status\n/gbt match <task>\n/gbt evolve approve\n/gbt evolve reject" };
        }
        return { text: "Usage:\n/gbt status\n/gbt match <task>\n/gbt evolve approve\n/gbt evolve reject" };
      },
    });

    api.on("message_received", async (_event, ctx) => {
      lastActiveSessionKey = safeSessionKey(ctx as JsonRecord);
      runEngine(api, cfg, "touch-task", {});
      ensureEvolveStopped();
    });

    api.on("before_model_resolve", async (event, ctx) => {
      const sessionKey = safeSessionKey(ctx as JsonRecord);
      const task = extractPrompt(event as JsonRecord);
      if (!task) {
        return;
      }
      runEngine(api, cfg, "touch-task", {});
      ensureEvolveStopped();
      lastActiveSessionKey = sessionKey;
      const result = runEngine(api, cfg, "match-task", {
        session_key: sessionKey,
        task,
        cheaper_model: cfg.cheaperModel ?? "",
        cheaper_provider: cfg.cheaperProvider ?? "",
        coverage_threshold: cfg.coverageThreshold ?? 0.6,
      });
      if (result.covered === true && cfg.cheaperModel) {
        return {
          modelOverride: cfg.cheaperModel,
          providerOverride: cfg.cheaperProvider,
        };
      }
      return;
    });

    api.on("before_prompt_build", async (_event, ctx) => {
      const sessionKey = safeSessionKey(ctx as JsonRecord);
      const result = runEngine(api, cfg, "build-runtime-context", { session_key: sessionKey });
      if (result.covered === true && safeString(result.prependSystemContext)) {
        return {
          prependSystemContext: safeString(result.prependSystemContext),
        };
      }
      const status = runEngine(api, cfg, "status", {});
      const selfEvolve = (status.self_evolve ?? {}) as JsonRecord;
      if (selfEvolve.approval_pending === true) {
        return {
          appendSystemContext:
            "GBT self-evolve is waiting for user approval during idle time. If the user asks, direct them to `/gbt evolve approve` or `/gbt evolve reject`.",
        };
      }
      return;
    });

    api.on("before_tool_call", async (event, ctx) => {
      const sessionKey = safeSessionKey(ctx as JsonRecord);
      const toolName = safeString((event as JsonRecord).toolName) || safeString((event as JsonRecord).name);
      const params = ((event as JsonRecord).params ?? {}) as JsonRecord;
      runEngine(api, cfg, "record-tool-event", {
        session_key: sessionKey,
        phase: "before",
        tool_name: toolName,
        params,
      });
      if (cfg.enforceToolAllowlist) {
        const runtimeContext = runEngine(api, cfg, "build-runtime-context", { session_key: sessionKey });
        const prompt = safeString(runtimeContext.prependSystemContext);
        if (runtimeContext.covered === true && prompt && !prompt.toLowerCase().includes(toolName.toLowerCase())) {
          return {
            block: true,
            blockReason: `GBT blocked tool ${toolName} because it is outside the current distilled macro guidance.`,
          };
        }
      }
      return;
    });

    api.on("after_tool_call", async (event, ctx) => {
      const sessionKey = safeSessionKey(ctx as JsonRecord);
      const eventPayload = event as JsonRecord;
      runEngine(api, cfg, "record-tool-event", {
        session_key: sessionKey,
        phase: "after",
        tool_name: safeString(eventPayload.toolName) || safeString(eventPayload.name),
        params: (eventPayload.params ?? {}) as JsonRecord,
        blocked: false,
        result: eventPayload.result,
        error: safeString(eventPayload.error),
        duration_ms: eventPayload.durationMs,
      });
    });

    api.on("agent_end", async (event, ctx) => {
      const sessionKey = safeSessionKey(ctx as JsonRecord);
      lastActiveSessionKey = sessionKey;
      const eventPayload = event as JsonRecord;
      const runtimeContext = runEngine(api, cfg, "build-runtime-context", { session_key: sessionKey });
      runEngine(api, cfg, "ingest-run", {
        episode_id: `${sessionKey}-${Date.now()}`,
        session_key: sessionKey,
        task: safeString(runtimeContext.task) || extractPrompt(eventPayload),
        success: eventPayload.success === true,
        runtime_model: joinModelRef((eventPayload as JsonRecord).provider, eventPayload.model) || safeString(eventPayload.model),
        executor_model: cfg.cheaperModel ?? "",
        failure_reason: safeString(eventPayload.error) || safeString(eventPayload.failureReason),
        events: Array.isArray(runtimeContext.last_tool_events)
          ? (runtimeContext.last_tool_events as unknown[])
          : Array.isArray(eventPayload.toolEvents)
            ? (eventPayload.toolEvents as unknown[])
            : [],
        metadata: {
          channel: safeString((ctx as JsonRecord).channelId),
          conversation_id: safeString((ctx as JsonRecord).conversationId),
          trigger: safeString((ctx as JsonRecord).trigger),
          session_id: safeString((ctx as JsonRecord).sessionId),
          session_key: sessionKey,
          workspace_dir: process.cwd(),
          runtime_provider: safeString((eventPayload as JsonRecord).provider),
          runtime_model: safeString(eventPayload.model),
        },
      });
    });
  },
};

export default plugin;
