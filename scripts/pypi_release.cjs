const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const verifyRelease = require("./verify_release.cjs");

function inputs(context) {
  if (context.ref !== "refs/heads/main" || process.env.PUBLISH_PYPI !== "true") {
    throw new Error("PyPI publishing requires explicit opt-in on main");
  }
  const projects = process.env.PYPI_PROJECTS;
  if (!["both", "gym", "prime"].includes(projects)) {
    throw new Error("Choose both, gym or prime for PyPI");
  }
  let pins;
  if (process.env.PYPI_RECOVERY) {
    pins = JSON.parse(process.env.PYPI_RECOVERY);
    if (!pins || JSON.stringify(Object.keys(pins).sort()) !== '["revision","sha256","tag"]' ||
        Object.values(pins).some(value => typeof value !== "string") ||
        !/^v\d+\.\d+\.\d+$/.test(pins.tag) || !/^[a-f0-9]{40}$/.test(pins.revision) ||
        !/^[a-f0-9]{64}$/.test(pins.sha256) || process.env.PUBLISH_HF !== "false") {
      throw new Error("Recovery requires stable tag, original revision and checksum pins, with Hugging Face off");
    }
  }
  return {projects, pins};
}

async function recover({github, context, core}) {
  const {pins} = inputs(context);
  if (!pins) throw new Error("Recovery pins are required");
  await verifyRelease({github, context, tag: pins.tag, revision: pins.revision,
    checksum: pins.sha256, stable: true, download: true,
    directory: path.join(process.env.RUNNER_TEMP, "release")});
  core.setOutput("tag", pins.tag);
  core.setOutput("digest", pins.sha256);
}

async function prepare({github, context, core, stage = true, fetch = globalThis.fetch}) {
  const {projects, pins} = inputs(context);
  const tag = pins?.tag ?? process.env.TAG;
  const directory = path.join(process.env.RUNNER_TEMP, "release");
  const packages = await verifyRelease({github, context, tag, directory, stable: true,
    revision: pins?.revision ?? context.sha, checksum: pins?.sha256 ?? process.env.DIGEST});
  const missing = {};
  // Check both projects before creating either upload directory, even for a single-project run.
  for (const [project, name] of [["prime", "openclaw_gym_prime"], ["gym", "openclaw_gym"]]) {
    const expected = packages.filter(file => file.startsWith(name + "-"));
    const response = await fetch(`https://pypi.org/pypi/${name.replaceAll("_", "-")}/${tag.slice(1)}/json`, {
      redirect: "error", signal: AbortSignal.timeout(30000)
    });
    const existing = new Set();
    if (response.status !== 404) {
      if (response.status !== 200) throw new Error(`PyPI preflight failed for ${name}: ${response.status}`);
      const data = await response.json();
      if (!data || data.info?.name !== name.replaceAll("_", "-") || data.info?.version !== tag.slice(1) ||
          !Array.isArray(data.urls) || data.urls.length < 1 || data.urls.length > 2) {
        throw new Error("Malformed PyPI version response");
      }
      for (const file of data.urls) {
        if (!expected.includes(file.filename) || existing.has(file.filename)) {
          throw new Error("Unexpected PyPI file inventory");
        }
        const bytes = fs.readFileSync(path.join(directory, file.filename));
        const digest = createHash("sha256").update(bytes).digest("hex");
        if (file.yanked !== false || file.size !== bytes.length || file.digests?.sha256 !== digest) {
          throw new Error("Conflicting PyPI file: " + file.filename);
        }
        existing.add(file.filename);
      }
    }
    missing[project] = expected.filter(name => !existing.has(name));
  }
  const selected = Object.keys(missing).filter(project =>
    (projects === "both" || projects === project) && missing[project].length > 0);
  if (stage) {
    for (const project of selected) {
      const destination = path.join("pypi-dist", project);
      fs.mkdirSync(destination, {recursive: true});
      if (fs.readdirSync(destination).length) throw new Error("PyPI upload directory must be empty");
      for (const name of missing[project]) {
        fs.copyFileSync(path.join(directory, name), path.join(destination, name), fs.constants.COPYFILE_EXCL);
      }
    }
  }
  core.setOutput("pending", selected.length > 0);
  core.setOutput("projects", JSON.stringify({project: selected}));
}

module.exports = {recover, prepare};
