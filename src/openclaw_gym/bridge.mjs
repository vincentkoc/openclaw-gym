// Run inside the task. Keep provider traffic on loopback and transfer complete
// requests across Harbor's file boundary. Stdout carries only sequence numbers.
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { closeSync, openSync, unlinkSync } from "node:fs";
import {
  lstat,
  mkdir,
  open,
  readFile,
  rename,
  writeFile,
} from "node:fs/promises";
import { createServer } from "node:http";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [root, packageRoot] = process.argv.slice(2);
const json = async (path) => JSON.parse(await readFile(path, "utf8"));
async function privateAccess(path) {
  const file = await lstat(path);
  const mode = file.mode & 0o7777;
  if (
    !file.isFile() ||
    file.uid !== process.geteuid() ||
    file.gid !== process.getegid() ||
    mode !== 0o600
  ) {
    throw new Error(
      "Expected a private file owned by the effective agent user",
    );
  }
  return { uid: file.uid, gid: file.gid, mode };
}

const jobPath = join(root, "job.json");
const jobAccess = await privateAccess(jobPath);
const job = await json(jobPath);
const incremental = job.evaluation?.transport === "incremental-sse";
if (job.nodeVersion && job.nodeVersion !== process.versions.node) {
  throw new Error("OpenClaw Node runtime mismatch");
}
const pkg = await json(join(packageRoot, "package.json"));
const build = await json(join(packageRoot, "dist/build-info.json"));
if (
  pkg.name !== "openclaw" ||
  pkg.version !== job.package.version ||
  build.version !== pkg.version ||
  build.commit !== job.package.commit
) {
  throw new Error("Installed OpenClaw build mismatch");
}

const cli = join(
  packageRoot,
  typeof pkg.bin === "string" ? pkg.bin : pkg.bin.openclaw,
);
const configPath = join(root, "openclaw.json");
const session = job.evaluation
  ? `agent:main:terminal-bench-${randomUUID()}`
  : "agent:main:gym";
const env = {
  ...process.env,
  OPENCLAW_CONFIG_PATH: configPath,
  OPENCLAW_STATE_DIR: join(root, "state"),
};

let child;
async function run(name, args, program = cli, options = {}) {
  if (failed) throw new Error("Evaluation bridge stopped");
  const out = openSync(join(root, name + ".txt"), "wx", 0o600);
  const err = openSync(join(root, name + ".stderr.txt"), "wx", 0o600);
  try {
    child = spawn(process.execPath, [program, ...args], {
      env,
      ...options,
      stdio: ["ignore", out, err],
    });
    const [code] = await once(child, "close");
    return code;
  } finally {
    child = undefined;
    closeSync(out);
    closeSync(err);
  }
}

async function familyExporter(pin) {
  const dir = join(packageRoot, "..", "@openclaw", "openclaw-atif");
  const meta = await json(join(dir, "package.json"));
  const identity = await json(join(dir, "dist/benchmark-build.json"));
  const program = join(dir, "dist/cli-main.js");
  if (
    meta.name !== "@openclaw/openclaw-atif" ||
    meta.version !== pin.version ||
    identity.version !== pin.version ||
    identity.commit !== pin.commit ||
    meta.bin?.["openclaw-atif"] !== "dist/cli-main.js" ||
    !(await lstat(program)).isFile()
  ) {
    throw new Error("Installed OpenClaw ATIF build mismatch");
  }
  return { program, version: meta.version, commit: identity.commit };
}

async function exportFamily({ program, version, commit }) {
  const started = performance.now();
  const source = join(job.logs, "atif-source");
  let exitCode = null;
  try {
    await mkdir(source, { mode: 0o700, recursive: true });
    exitCode = await run(
      "export",
      [
        "export",
        "--openclaw",
        cli,
        "--session-key",
        session,
        "--output",
        join(job.logs, "atif"),
        "--keep-source-bundles",
        "--json",
      ],
      program,
      { env: { ...env, TMPDIR: source }, timeout: 120_000 },
    );
  } catch {
    // Missing telemetry must not replace the agent result or the task grade.
  }
  return {
    version,
    commit,
    exitCode,
    session,
    elapsedMs: Math.round(performance.now() - started),
  };
}

let active = false;
let sequence = 0;
let pending;
let failed = false;

function abortStream() {
  if (failed) return;
  failed = true;
  process.exitCode = 1;
  child?.kill();
  process.stdin.destroy();
  server.closeAllConnections();
  if (pending?.path) unlinkSync(pending.path);
  pending = undefined;
}

// One block at a time. Acknowledge only after the HTTP write callback, so
// the host stops reading upstream while the loopback client is backpressured.
function receive(chunk) {
  const turn = pending;
  if (!turn || turn.writing) return abortStream();
  turn.buffer = Buffer.concat([turn.buffer, chunk]);
  if (turn.buffer.length < 12) return;
  const id = turn.buffer.readUInt32BE(0);
  const part = turn.buffer.readUInt32BE(4);
  const flags = turn.buffer.readUInt32BE(8);
  const final = Boolean(flags & 0x80000000);
  const size = flags & 0x7fffffff;
  if (
    id !== turn.id ||
    part !== turn.part + 1 ||
    !size ||
    size > 65536 ||
    turn.buffer.length > size + 12
  )
    return abortStream();
  if (turn.buffer.length < size + 12) return;
  if (turn.path) {
    unlinkSync(turn.path);
    turn.path = undefined;
    turn.res.writeHead(200, { "Content-Type": "text/event-stream" });
  }
  turn.part = part;
  turn.writing = true;
  const data = turn.buffer.subarray(12);
  turn.buffer = Buffer.alloc(0);
  const ack = (error) => {
    if (error || pending !== turn) return abortStream();
    turn.writing = false;
    if (final) {
      pending = undefined;
      active = false;
    }
    process.stdout.write("gym-ack " + id + " " + part + "\n");
  };
  if (final) turn.res.end(data, ack);
  else turn.res.write(data, ack);
}

const server = createServer(async (req, res) => {
  if (
    req.method !== "POST" ||
    req.url !== "/v1/responses" ||
    active ||
    failed
  ) {
    res.writeHead(400).end();
    return;
  }
  active = true;
  try {
    const id = ++sequence;
    const path = join(root, `request-${id}.json`);
    const file = await open(path, "wx", 0o600);
    try {
      await file.writeFile(req);
    } catch (error) {
      unlinkSync(path);
      throw error;
    } finally {
      await file.close();
    }
    if (incremental) {
      if (failed || res.destroyed) {
        unlinkSync(path);
        abortStream();
        return;
      }
      pending = { id, res, path, part: 0, buffer: Buffer.alloc(0) };
      res.once("close", () => {
        if (pending?.id === id && !res.writableFinished) {
          process.stdout.write("gym-cancel " + id + "\n");
          abortStream();
        }
      });
    }
    process.stdout.write(`gym-request ${id}\n`);
    if (incremental) return;
    // The driver publishes by rename only after the full reply is available.
    while (!res.destroyed) {
      try {
        const reply = join(root, `reply-${id}.sse`);
        await privateAccess(reply);
        const data = await readFile(reply);
        res.writeHead(200, { "Content-Type": "text/event-stream" }).end(data);
        return;
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
        await delay(15);
      }
    }
  } catch {
    if (incremental) abortStream();
    else res.writeHead(500).end();
  } finally {
    if (!incremental) active = false;
  }
});

server.listen(0, "127.0.0.1");
await once(server, "listening");
if (incremental) {
  process.stdin.on("data", receive);
  process.stdin.on("end", abortStream);
  process.stdin.on("error", abortStream);
  process.stdout.on("error", abortStream);
  process.on("SIGTERM", abortStream);
}
try {
  const config = job.config;
  const openai = config.models.providers.openai;
  openai.baseUrl = `http://127.0.0.1:${server.address().port}/v1`;
  let exporter;
  if (job.evaluation) {
    // Native skill eligibility checks the child environment separately from
    // provider JSON. Keep both on the same credential-free loopback route.
    for (const name of Object.keys(env)) {
      if (name.startsWith("OPENAI_") || name.startsWith("OPENCLAW_GYM_TOKEN_"))
        delete env[name];
    }
    const marker = "local-gym";
    openai.apiKey = marker;
    env.OPENAI_API_KEY = marker;
    env.OPENAI_BASE_URL = openai.baseUrl;
    exporter = await familyExporter(job.evaluation.exporter);
    if (config.agents.defaults.skipBootstrap)
      job.setup.push("--skip-bootstrap");
    if ((await run("setup", job.setup)) !== 0) {
      throw new Error("OpenClaw baseline setup failed");
    }
  } else {
    config.agents.defaults.workspace = process.cwd();
  }
  // Native setup writes a starter config. Replace it with Harbor's private one.
  const staged = job.evaluation ? configPath + ".new" : configPath;
  await writeFile(staged, JSON.stringify(config), {
    mode: 0o600,
    flag: "wx",
  });
  if (job.evaluation) await rename(staged, configPath);
  await privateAccess(configPath);
  await writeFile(join(root, "instruction.txt"), job.instruction, {
    mode: 0o600,
    flag: "wx",
  });
  const code = await run("openclaw", [
    "agent",
    "--local",
    "--json",
    ...(job.evaluation ? job.agentFlags : ["--thinking", job.thinking]),
    "--session-key",
    session,
    "--model",
    job.model,
    "--message-file",
    join(root, "instruction.txt"),
  ]);
  if (failed || pending) throw new Error("Incomplete evaluation stream");
  // Export into the agent's private area even when the task workspace is read-only.
  let telemetry;
  if (exporter) {
    telemetry = { family: await exportFamily(exporter) };
  } else {
    const result = await run("export", [
      "sessions",
      "export-trajectory",
      "--session-key",
      session,
      "--workspace",
      root,
      "--output",
      "episode",
      "--json",
    ]);
    telemetry = { exported: result === 0 };
  }
  await writeFile(
    join(root, "runtime.json"),
    JSON.stringify({
      node: process.versions.node,
      version: pkg.version,
      commit: build.commit,
      jobAccess,
      requests: sequence,
      agentOk: code === 0,
      ...telemetry,
    }),
  );
  if (code !== 0) process.exitCode = 1;
} finally {
  if (incremental) {
    if (pending) abortStream();
    process.stdin.destroy();
  }
  server.close();
  server.closeAllConnections();
}
