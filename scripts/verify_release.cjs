const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");

module.exports = async function verifyRelease({
  github, context, tag, directory, stable = false,
  revision = context.sha, checksum, download = false
}) {
  const repo = context.repo;
  const {data: commit} = await github.rest.repos.getCommit({...repo, ref: "refs/tags/" + tag});
  const {data: release} = await github.rest.repos.getReleaseByTag({...repo, tag});
  if (!/^[a-f0-9]{40}$/.test(revision) || commit.sha !== revision ||
      release.draft !== false || typeof release.published_at !== "string" ||
      !release.published_at || release.tag_name !== tag) {
    throw new Error("Publish the reviewed main commit as a GitHub release first");
  }
  if (stable && (release.prerelease !== false || !/^v\d+\.\d+\.\d+$/.test(tag))) {
    throw new Error("PyPI publishing requires a stable GitHub release");
  }
  const packages = ["openclaw_gym", "openclaw_gym_prime"].flatMap(name =>
    ["-py3-none-any.whl", ".tar.gz"].map(suffix => `${name}-${tag.slice(1)}${suffix}`)
  );
  const names = [...packages, "REVISION", "SHA256SUMS", "openclaw-gym-hub.zip"].sort();
  if (JSON.stringify(release.assets.map(a => a.name).sort()) !== JSON.stringify(names)) {
    throw new Error("Expected exactly seven GitHub release assets");
  }
  if (download) {
    fs.mkdirSync(directory);
    for (const asset of release.assets) {
      const {data} = await github.rest.repos.getReleaseAsset({
        ...repo, asset_id: asset.id, headers: {accept: "application/octet-stream"}
      });
      fs.writeFileSync(path.join(directory, asset.name), Buffer.from(data), {flag: "wx"});
    }
  }
  if (JSON.stringify(fs.readdirSync(directory).sort()) !== JSON.stringify(names) ||
      names.some(name => !fs.lstatSync(path.join(directory, name)).isFile())) {
    throw new Error("Expected exactly the seven regular reviewed release assets");
  }
  if (fs.readFileSync(path.join(directory, "REVISION"), "utf8") !== revision + "\n") {
    throw new Error("Release REVISION does not match the reviewed main commit");
  }
  const hashes = {};
  for (const name of names) {
    const bytes = fs.readFileSync(path.join(directory, name));
    const hash = createHash("sha256").update(bytes).digest("hex");
    const asset = release.assets.find(a => a.name === name);
    if (asset.state !== "uploaded" || asset.size !== bytes.length || asset.digest !== "sha256:" + hash) {
      throw new Error("Missing or different release asset: " + name);
    }
    hashes[name] = hash;
  }
  if (checksum !== undefined && (!/^[a-f0-9]{64}$/.test(checksum) || hashes.SHA256SUMS !== checksum)) {
    throw new Error("Release checksum manifest does not match the reviewed digest");
  }
  const manifest = fs.readFileSync(path.join(directory, "SHA256SUMS"), "utf8");
  const expected = names.filter(name => name !== "SHA256SUMS")
    .map(name => `${hashes[name]}  ${name}\n`).join("");
  if (manifest !== expected) {
    throw new Error("Release checksum manifest does not match every file");
  }
  return packages;
};
