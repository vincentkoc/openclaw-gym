const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");

module.exports = async function verifyRelease({github, context, tag, directory, stable = false}) {
  const repo = context.repo;
  const {data: commit} = await github.rest.repos.getCommit({...repo, ref: "refs/tags/" + tag});
  const {data: release} = await github.rest.repos.getReleaseByTag({...repo, tag});
  if (commit.sha !== context.sha || release.draft || release.tag_name !== tag) {
    throw new Error("Publish the reviewed main commit as a GitHub release first");
  }
  if (stable && (release.prerelease || !/^v\d+\.\d+\.\d+$/.test(tag))) {
    throw new Error("PyPI publishing requires a stable GitHub release");
  }
  const packages = ["openclaw_gym", "openclaw_gym_prime"].flatMap(name =>
    ["-py3-none-any.whl", ".tar.gz"].map(suffix => `${name}-${tag.slice(1)}${suffix}`)
  );
  const names = [...packages, "REVISION", "SHA256SUMS", "openclaw-gym-hub.zip"].sort();
  if (JSON.stringify(fs.readdirSync(directory).sort()) !== JSON.stringify(names)) {
    throw new Error("Expected exactly the seven reviewed release assets");
  }
  if (release.assets.length !== names.length) {
    throw new Error("Expected exactly seven GitHub release assets");
  }
  if (fs.readFileSync(path.join(directory, "REVISION"), "utf8") !== context.sha + "\n") {
    throw new Error("Release REVISION does not match the reviewed main commit");
  }
  for (const name of names) {
    const hash = createHash("sha256").update(fs.readFileSync(path.join(directory, name))).digest("hex");
    const asset = release.assets.find(a => a.name === name);
    if (!asset || asset.state !== "uploaded" || asset.digest !== "sha256:" + hash) {
      throw new Error("Missing or different release asset: " + name);
    }
  }
  return packages;
};
