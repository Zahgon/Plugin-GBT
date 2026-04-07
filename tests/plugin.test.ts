import { describe, expect, it } from "vitest";
import plugin from "../src/index.js";
import pkg from "../package.json";

describe("plugin manifest shape", () => {
  it("exports the expected plugin id and register function", () => {
    expect(plugin.id).toBe("gbt-skill");
    expect(typeof plugin.register).toBe("function");
  });

  it("declares OpenClaw extension entrypoints for installation", () => {
    expect(pkg.openclaw.extensions).toContain("./dist/index.js");
  });

  it("exposes replay-backed self-evolve configuration", () => {
    expect((plugin as any).configSchema.properties.selfEvolveReplayCommand).toBeTruthy();
    expect((plugin as any).configSchema.properties.selfEvolveReplayTimeoutSec).toBeTruthy();
  });
});
