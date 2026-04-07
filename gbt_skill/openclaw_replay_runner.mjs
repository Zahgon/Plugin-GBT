import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { C as agentCommand, k as createDefaultDeps } from "../node_modules/openclaw/dist/compact-1mmJ_KWL.js";
import { Dc as upsertAuthProfile } from "../node_modules/openclaw/dist/auth-profiles-MKCH-k1W.js";

function parseArgs(argv) {
  const args = { requestPath: "", promptFile: "", attempt: 1 };
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    if (token === "--request") args.requestPath = argv[i + 1] ?? "";
    if (token === "--prompt-file") args.promptFile = argv[i + 1] ?? "";
    if (token === "--attempt") args.attempt = Number.parseInt(argv[i + 1] ?? "1", 10) || 1;
  }
  if (!args.requestPath) throw new Error("missing --request");
  if (!args.promptFile) throw new Error("missing --prompt-file");
  return args;
}

function safeString(value) {
  return typeof value === "string" ? value : "";
}

function ensureDir(filePath) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
}

function loadJson(filePath, fallback = {}) {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    return fallback;
  }
}

function parseModelRef(modelRef) {
  const raw = safeString(modelRef).trim();
  if (!raw) return null;
  const slash = raw.indexOf("/");
  if (slash <= 0 || slash >= raw.length - 1) return null;
  return {
    provider: raw.slice(0, slash).trim(),
    model: raw.slice(slash + 1).trim(),
  };
}

function resolveDesiredModelRef(request) {
  const explicit = parseModelRef(request.replay_model_ref);
  if (explicit) return explicit;
  const original = parseModelRef(request.original_runtime_model);
  if (original) return original;
  if (process.env.OPENAI_API_KEY) {
    return { provider: "openai", model: "gpt-5.4" };
  }
  return null;
}

function parseAgentId(sessionKey) {
  const match = /^agent:([^:]+):/.exec(safeString(sessionKey));
  return match?.[1] || "main";
}

function resolveWorkspaceDir(request) {
  const metadata = request.original_metadata && typeof request.original_metadata === "object" ? request.original_metadata : {};
  return (
    safeString(request.replay_workspace_dir) ||
    safeString(metadata.workspace_dir) ||
    safeString(metadata.cwd) ||
    process.cwd()
  );
}

function ensureOpenAiAuth(agentDir) {
  const apiKey = safeString(process.env.OPENAI_API_KEY).trim();
  if (!apiKey) return;
  upsertAuthProfile({
    profileId: "openai:default",
    credential: {
      type: "api_key",
      provider: "openai",
      key: apiKey,
    },
    agentDir,
  });
}

function ensureSessionOverride(sessionKey, sessionId, provider, model, agentId) {
  const sessionsPath = path.join(os.homedir(), ".openclaw", "agents", agentId, "sessions", "sessions.json");
  ensureDir(sessionsPath);
  const store = loadJson(sessionsPath, {});
  store[sessionKey] = {
    ...(store[sessionKey] ?? {}),
    sessionId,
    updatedAt: Date.now(),
    providerOverride: provider,
    modelOverride: model,
  };
  fs.writeFileSync(sessionsPath, `${JSON.stringify(store, null, 2)}\n`, "utf8");
  return sessionsPath;
}

function flattenContentText(content) {
  if (!Array.isArray(content)) return "";
  const parts = [];
  for (const item of content) {
    if (!item || typeof item !== "object") continue;
    if (item.type === "text" && typeof item.text === "string" && item.text.trim()) {
      parts.push(item.text.trim());
    }
  }
  return parts.join("\n").trim();
}

function stripReplyMarker(text) {
  return safeString(text).replace(/^\[\[reply_to_current\]\]\s*/, "").trim();
}

function parseTranscript(transcriptPath) {
  const rawLines = fs.existsSync(transcriptPath) ? fs.readFileSync(transcriptPath, "utf8").split(/\r?\n/).filter(Boolean) : [];
  const pendingCalls = new Map();
  const events = [];
  const transcriptMessages = [];
  let finalText = "";
  let runtimeModel = "";
  let stopReason = "";

  for (const line of rawLines) {
    let record;
    try {
      record = JSON.parse(line);
    } catch {
      continue;
    }
    if (record?.type !== "message" || typeof record.message !== "object" || !record.message) continue;
    const message = record.message;
    const role = safeString(message.role);
    if (role === "user") {
      transcriptMessages.push({ role: "user", text: flattenContentText(message.content) });
      continue;
    }
    if (role === "assistant") {
      const content = Array.isArray(message.content) ? message.content : [];
      let assistantText = "";
      for (const part of content) {
        if (!part || typeof part !== "object") continue;
        if (part.type === "toolCall") {
          pendingCalls.set(safeString(part.id), {
            tool_name: safeString(part.name) || "unknown",
            args: part.arguments && typeof part.arguments === "object" ? part.arguments : {},
          });
          continue;
        }
        if (part.type === "text" && typeof part.text === "string" && part.text.trim()) {
          assistantText = `${assistantText}\n${part.text.trim()}`.trim();
        }
      }
      runtimeModel = safeString(message.provider) && safeString(message.model) ? `${message.provider}/${message.model}` : runtimeModel;
      stopReason = safeString(message.stopReason) || stopReason;
      if (assistantText) {
        finalText = stripReplyMarker(assistantText);
        transcriptMessages.push({ role: "assistant", text: finalText });
      }
      continue;
    }
    if (role === "toolResult") {
      const callId = safeString(message.toolCallId);
      const pending = pendingCalls.get(callId) ?? {};
      pendingCalls.delete(callId);
      const text = flattenContentText(message.content);
      const toolName = safeString(message.toolName) || safeString(pending.tool_name) || "unknown";
      const args = pending.args && typeof pending.args === "object" ? pending.args : {};
      const isError = message.isError === true;
      events.push({
        tool_name: toolName,
        args,
        result: text,
        error: isError ? text || "tool error" : "",
        blocked: isError,
        phase: "after",
        timestamp_ms: Number.isFinite(Date.parse(safeString(record.timestamp))) ? Date.parse(safeString(record.timestamp)) : undefined,
      });
      transcriptMessages.push({
        role: "toolResult",
        tool_name: toolName,
        text,
        is_error: isError,
      });
    }
  }

  for (const [callId, pending] of pendingCalls.entries()) {
    events.push({
      tool_name: safeString(pending.tool_name) || "unknown",
      args: pending.args && typeof pending.args === "object" ? pending.args : {},
      result: "",
      error: `tool call ${callId} did not produce a toolResult entry`,
      blocked: true,
      phase: "after",
    });
  }

  return {
    events,
    transcriptMessages,
    finalText,
    runtimeModel,
    stopReason,
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const request = loadJson(args.requestPath, {});
  const prompt = fs.readFileSync(args.promptFile, "utf8");
  const originalSessionKey = safeString(request.original_session_key || request.original_metadata?.session_key);
  const agentId = parseAgentId(originalSessionKey);
  const sessionKey = `agent:${agentId}:gbt-replay:${safeString(request.job_id || "job")}:attempt:${args.attempt}`;
  const sessionId = `gbt-replay-${safeString(request.job_id || "job")}-${args.attempt}`;
  const workspaceDir = resolveWorkspaceDir(request);
  const desiredModel = resolveDesiredModelRef(request);
  const agentDir = path.join(os.homedir(), ".openclaw", "agents", agentId, "agent");

  if (desiredModel?.provider === "openai") {
    ensureOpenAiAuth(agentDir);
  }
  if (desiredModel) {
    ensureSessionOverride(sessionKey, sessionId, desiredModel.provider, desiredModel.model, agentId);
  }

  const runtime = {
    log() {},
    warn(...argsList) {
      console.error(...argsList);
    },
    error(...argsList) {
      console.error(...argsList);
    },
  };

  try {
    const result = await agentCommand(
      {
        message: prompt,
        sessionKey,
        workspaceDir,
        timeout: Math.max(30, Number.parseInt(String(request.timeout_sec || request.replay_timeout_sec || 300), 10) || 300),
        thinking: "high",
      },
      runtime,
      createDefaultDeps(),
    );
    const sessionsPath = path.join(os.homedir(), ".openclaw", "agents", agentId, "sessions", "sessions.json");
    const store = loadJson(sessionsPath, {});
    const entry = store[sessionKey] && typeof store[sessionKey] === "object" ? store[sessionKey] : {};
    const transcriptPath =
      safeString(entry.sessionFile) ||
      path.join(os.homedir(), ".openclaw", "agents", agentId, "sessions", `${safeString(result?.meta?.agentMeta?.sessionId || sessionId)}.jsonl`);
    const transcript = parseTranscript(transcriptPath);
    const payload = {
      completed_run: result?.meta?.aborted !== true,
      runtime_model: transcript.runtimeModel || (result?.meta?.agentMeta?.provider && result?.meta?.agentMeta?.model ? `${result.meta.agentMeta.provider}/${result.meta.agentMeta.model}` : ""),
      events: transcript.events,
      transcript_messages: transcript.transcriptMessages,
      final_text: transcript.finalText,
      stop_reason: transcript.stopReason || safeString(result?.meta?.stopReason),
      session_id: safeString(result?.meta?.agentMeta?.sessionId || sessionId),
      session_key: sessionKey,
      transcript_path: transcriptPath,
      raw_payloads: Array.isArray(result?.payloads) ? result.payloads : [],
      failure_reason: "",
      error: "",
    };
    process.stdout.write(JSON.stringify(payload));
  } catch (error) {
    process.stdout.write(
      JSON.stringify({
        completed_run: false,
        runtime_model: desiredModel ? `${desiredModel.provider}/${desiredModel.model}` : "",
        events: [],
        transcript_messages: [],
        final_text: "",
        stop_reason: "",
        session_id: sessionId,
        session_key: sessionKey,
        transcript_path: "",
        failure_reason: error instanceof Error ? error.message : String(error),
        error: error instanceof Error ? error.message : String(error),
      }),
    );
  }
}

await main();
