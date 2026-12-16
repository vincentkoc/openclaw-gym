// Synthetic executables for the real Node bridge. No SDK, model or task code.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
  appendFileSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";

const [command, ...args] = process.argv.slice(2);
const option = (key) => args[args.indexOf(key) + 1];
const configPath = process.env.OPENCLAW_CONFIG_PATH;
const hash = (data) => createHash("sha256").update(data).digest("hex");
const session = option("--session-key");
const config =
  command === "setup" ? null : JSON.parse(readFileSync(configPath));
const provider = config?.models.providers.openai;

if (session === "agent:main:gym") {
  assert.ok(command === "agent" || command === "sessions");
  assert.equal(process.env.OPENAI_API_KEY, undefined);
  assert.equal(process.env.OPENAI_BASE_URL, undefined);
  assert.equal(provider.apiKey, "local-gym");
  assert.match(provider.baseUrl, /^http:\/\/127\.0\.0\.1:\d+\/v1$/);
  console.log(command);
  process.exit(0);
}

assert.ok(process.env.OPENAI_API_KEY === "local-gym", "missing local marker");
assert.match(
  process.env.OPENAI_BASE_URL ?? "",
  /^http:\/\/127\.0\.0\.1:\d+\/v1$/,
);
assert.ok(
  !Object.keys(process.env).some((name) =>
    name.startsWith("OPENCLAW_GYM_TOKEN_"),
  ),
);
assert.equal(process.env.OPENAI_API_KEYS, undefined);
if (command !== "setup") {
  assert.equal(provider.apiKey, "local-gym");
  assert.equal(provider.baseUrl, process.env.OPENAI_BASE_URL);
}

if (command === "setup") {
  assert.deepEqual(args.slice(0, 3), ["--baseline", "--workspace", "."]);
  writeFileSync(configPath, "{}");
  console.log(JSON.stringify({ args, baseUrl: process.env.OPENAI_BASE_URL }));
} else if (command === "agent") {
  assert.deepEqual(config.tools.deny, ["message", "ask_user", "group:web"]);
  assert.deepEqual(provider.models, [{ id: "test-model", name: "test-model" }]);
  assert.equal(option("--model"), "openai/test-model");
  assert.equal(option("--agent"), "main");
  assert.match(session, /^agent:main:terminal-bench-[0-9a-f-]+$/);
  assert.equal(option("--thinking"), "medium");
  const turns = Number(process.env.TEST_STREAM_TURNS || 0);
  for (let id = 1; id <= (turns || 1); id++) {
    const response = await fetch(process.env.OPENAI_BASE_URL + "/responses", {
      method: "POST",
      body: JSON.stringify({
        model: "test-model",
        stream: true,
        reasoning: { effort: "medium" },
        input: String(id),
      }),
    });
    if (!turns) {
      assert.match(await response.text(), /response.completed/);
      console.log(session);
    } else {
      assert.equal(response.status, 200);
      let bytes = 0;
      const notifyAt = Number(process.env.TEST_NOTIFY_AT);
      for await (const chunk of response.body) {
        appendFileSync(`received-${id}`, chunk);
        bytes += chunk.length;
        if (bytes === notifyAt)
          await fetch(process.env.TEST_OBSERVER + "/" + id);
        if (process.env.TEST_DISCONNECT) break;
      }
    }
  }
  if (turns)
    console.log(
      JSON.stringify({ meta: { agentMeta: { agentHarnessId: "openclaw" } } }),
    );
} else {
  assert.equal(command, "export");
  assert.ok(process.argv[1].endsWith("dist/cli-main.js"));
  assert.ok(args.includes("--keep-source-bundles") && args.includes("--json"));
  const atif = option("--output");
  const root = join(process.env.TMPDIR, ".openclaw-atif-test");
  const bundleDir = "attempt-2/.openclaw/trajectory-exports/session-0001";
  mkdirSync(atif, { recursive: true });
  mkdirSync(join(root, bundleDir), { recursive: true });
  const events = JSON.stringify({
    type: "assistant.message",
    source: "transcript",
    data: { message: { responseId: "resp_test" } },
  });
  const trajectory = JSON.stringify({
    schema_version: "ATIF-v1.8",
    session_id: "s",
    trajectory_id: "t",
    agent: { name: "test", version: "1" },
    steps: [{ step_id: 1, source: "user", message: "fixture" }],
  });
  const status = process.env.TEST_EXPORT_STATUS;
  const node = { sessionKey: session, sessionId: "s" };
  writeFileSync(join(root, bundleDir, "events.jsonl"), events);
  writeFileSync(
    join(root, "graph.json"),
    JSON.stringify({
      schema: "openclaw-atif-bundle-graph-v1",
      rootKey: session,
      nodes: [{ sessionKey: session, bundleDir }],
    }),
  );
  writeFileSync(join(atif, "trajectory.json"), trajectory);
  writeFileSync(
    join(atif, "receipt.json"),
    JSON.stringify({
      schema: "openclaw-atif-receipt-v1",
      status,
      root: { ...node, trajectoryId: "t" },
      output: { trajectorySha256: hash(trajectory) },
      nodes: [{ ...node, sourceHashes: { "events.jsonl": hash(events) } }],
    }),
  );
  process.exitCode = status === "complete" ? 0 : 2;
}
