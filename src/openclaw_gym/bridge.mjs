// Run inside the task. Keep provider traffic on loopback and transfer complete
// requests across Harbor's file boundary. Stdout carries only sequence numbers.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { closeSync, openSync } from "node:fs";
import { lstat, readFile, writeFile } from "node:fs/promises";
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
const session = "agent:main:gym";
const env = {
  ...process.env,
  OPENCLAW_CONFIG_PATH: configPath,
  OPENCLAW_STATE_DIR: join(root, "state"),
};

async function run(name, args) {
  const out = openSync(join(root, name + ".txt"), "wx", 0o600);
  const err = openSync(join(root, name + ".stderr.txt"), "wx", 0o600);
  try {
    const child = spawn(process.execPath, [cli, ...args], {
      env,
      stdio: ["ignore", out, err],
    });
    const [code] = await once(child, "close");
    return code === 0;
  } finally {
    closeSync(out);
    closeSync(err);
  }
}

let active = false;
let sequence = 0;
const server = createServer(async (req, res) => {
  if (req.method !== "POST" || req.url !== "/v1/responses" || active) {
    res.writeHead(400).end();
    return;
  }
  active = true;
  try {
    const id = ++sequence;
    await writeFile(join(root, `request-${id}.json`), req, {
      mode: 0o600,
      flag: "wx",
    });
    process.stdout.write(`gym-request ${id}\n`);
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
    res.writeHead(500).end();
  } finally {
    active = false;
  }
});

server.listen(0, "127.0.0.1");
await once(server, "listening");
try {
  const config = job.config;
  config.models.providers.openai.baseUrl = `http://127.0.0.1:${server.address().port}/v1`;
  config.agents.defaults.workspace = process.cwd();
  await writeFile(configPath, JSON.stringify(config), {
    mode: 0o600,
    flag: "wx",
  });
  await privateAccess(configPath);
  await writeFile(join(root, "instruction.txt"), job.instruction, {
    mode: 0o600,
    flag: "wx",
  });
  const ok = await run("openclaw", [
    "agent",
    "--local",
    "--json",
    "--thinking",
    job.thinking,
    "--session-key",
    session,
    "--model",
    config.agents.defaults.model.primary,
    "--message-file",
    join(root, "instruction.txt"),
  ]);
  // Export into the agent's private area even when the task workspace is read-only.
  const exported = await run("export", [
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
  await writeFile(
    join(root, "runtime.json"),
    JSON.stringify({
      node: process.versions.node,
      version: pkg.version,
      commit: build.commit,
      jobAccess,
      requests: sequence,
      agentOk: ok,
      exported,
    }),
  );
  if (!ok) process.exitCode = 1;
} finally {
  server.close();
  server.closeAllConnections();
}
