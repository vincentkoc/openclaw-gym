"""Exercise the release boundary without a Hub account, token or network."""

import hashlib
import json
import os
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import yaml
from huggingface_hub import CommitOperationAdd, DatasetInfo, HfApi, SpaceInfo
from huggingface_hub.hf_api import RepoSibling


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import hub_release

    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("HF_ENVIRONMENT_ID", "example/tasks")
    monkeypatch.setenv("HF_TRANSITIONS_ID", "example/rows")
    monkeypatch.setenv("HF_SPACE_ID", "example/demo")
    # Track the absent key too: publish assigns it directly for each target.
    monkeypatch.setenv("HF_OIDC_RESOURCE", "")
    return hub_release


def test_release_stages_fresh_files_and_all_checksums(release, tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "private.jsonl").write_text("do not include me")
    packages = set()
    for root in [release.ROOT, release.ROOT / "integrations/prime"]:
        project = release.project(root)
        for ext in ("-py3-none-any.whl", ".tar.gz"):
            name = f"{project['name'].replace('-', '_')}-{project['version']}{ext}"
            (dist / name).write_bytes(name.encode())
            packages.add(name)
    release.stage(dist, tmp_path)
    assets = tmp_path / "release"
    assert {p.name for p in assets.iterdir()} == packages | {
        "REVISION",
        "SHA256SUMS",
        "openclaw-gym-hub.zip",
    }
    assert (assets / "REVISION").read_text().strip() == os.environ["GITHUB_SHA"]
    assert (assets / "SHA256SUMS").read_text().splitlines() == [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(assets.iterdir())
        if p.name != "SHA256SUMS"
    ]
    root = tmp_path / "hub"
    with ZipFile(assets / release.ARCHIVE) as archive:
        assert {k: archive.read(k) for k in archive.namelist()} == {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        }
        assert "space/outputs/.gitignore" in archive.namelist()
        assert "transitions/data/train.parquet" in archive.namelist()
        assert (
            archive.getinfo("environment/tasks/inbox/tests/test.sh").external_attr >> 16
            == 0o100755
        )
    with pytest.raises(FileExistsError):
        release.stage(dist, tmp_path)


@pytest.fixture
def sync(tmp_path, release, monkeypatch):
    archive = tmp_path / release.ARCHIVE
    with ZipFile(archive, "w") as files:
        for name in release.TARGETS:
            files.writestr(name + "/README.md", name)
    reads, writes = [], []

    def existing(repo_id, repo_type):
        scope = f"{repo_type}s/{repo_id}"
        assert os.environ["HF_OIDC_RESOURCE"] == scope
        reads.append(scope)
        cls = DatasetInfo if repo_type == "dataset" else SpaceInfo
        return cls(
            id=repo_id,
            sdk="docker",
            sha=str(len(reads)) * 40,
            siblings=[
                {"rfilename": ".gitattributes"},
                {"rfilename": "README.md"},
            ],
        )

    def commit(self, *, repo_id, repo_type, operations, parent_commit, commit_message):
        assert len(reads) == 3
        assert os.environ["HF_OIDC_RESOURCE"] == f"{repo_type}s/{repo_id}"
        assert os.environ["GITHUB_SHA"] in commit_message
        (op,) = operations
        assert isinstance(op, CommitOperationAdd) and op.path_in_repo == "README.md"
        writes.append((repo_id, parent_commit, op.path_or_fileobj))
        return SimpleNamespace(commit_url="https://example.com/commit", oid="4" * 40)

    def snapshot(*, repo_id, repo_type, revision, token, allow_patterns):
        assert (
            revision == "4" * 40 and token is True and allow_patterns == ["README.md"]
        )
        assert os.environ["HF_OIDC_RESOURCE"] == f"{repo_type}s/{repo_id}"
        assert writes[-1][0] == repo_id
        (tmp_path / "README.md").write_bytes(writes[-1][2])
        return str(tmp_path)

    monkeypatch.setattr(release, "snapshot_download", snapshot)

    monkeypatch.setattr(
        HfApi, "dataset_info", lambda self, repo: existing(repo, "dataset")
    )
    monkeypatch.setattr(HfApi, "space_info", lambda self, repo: existing(repo, "space"))
    monkeypatch.setattr(HfApi, "create_commit", commit)
    return archive, reads, writes


def test_sync_uses_the_right_resource_and_existing_head(release, sync):
    archive, reads, writes = sync
    release.publish(archive)
    assert reads == [
        "datasets/example/tasks",
        "datasets/example/rows",
        "spaces/example/demo",
    ]
    assert writes == [
        ("example/tasks", "1" * 40, b"environment"),
        ("example/rows", "2" * 40, b"transitions"),
        ("example/demo", "3" * 40, b"space"),
    ]


def test_bad_third_target_never_writes_to_the_first_two(release, sync, monkeypatch):
    archive, reads, writes = sync
    original = HfApi.space_info

    def unexpected(self, repo):
        info = original(self, repo)
        assert info.siblings is not None
        info.siblings.append(RepoSibling(rfilename="unrelated.py"))
        return info

    monkeypatch.setattr(HfApi, "space_info", unexpected)
    with pytest.raises(ValueError, match="review the file list"):
        release.publish(archive)
    assert len(reads) == 3 and not writes


def test_never_overlay_both_datasets(release, sync, monkeypatch):
    archive, _, writes = sync
    monkeypatch.setenv("HF_TRANSITIONS_ID", "example/tasks")
    with pytest.raises(ValueError, match="distinct"):
        release.publish(archive)
    assert not writes


def test_unconfigured_or_non_docker_space_prevents_any_upload(
    release, sync, monkeypatch
):
    archive, _, writes = sync
    monkeypatch.delenv("HF_SPACE_ID")
    with pytest.raises(ValueError, match="HF_SPACE_ID"):
        release.publish(archive)
    monkeypatch.setenv("HF_SPACE_ID", "example/demo")
    monkeypatch.setattr(
        HfApi, "space_info", lambda self, repo: SpaceInfo(id=repo, sdk="gradio")
    )
    with pytest.raises(ValueError, match="Docker Space"):
        release.publish(archive)
    assert not writes


def test_failed_readback_stops_following_uploads(release, sync, monkeypatch, tmp_path):
    archive, _, writes = sync
    (tmp_path / "README.md").write_bytes(b"different")
    monkeypatch.setattr(release, "snapshot_download", lambda **_: tmp_path)
    with pytest.raises(ValueError, match="Hub verification failed"):
        release.publish(archive)
    assert len(writes) == 1


@pytest.fixture
def workflow(release):
    path = release.ROOT / ".github/workflows/publish.yml"
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def test_publish_jobs_require_explicit_main_opt_in_and_honor_cancellation(workflow):
    assert set(workflow["on"]) == {"workflow_dispatch"}
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert inputs["publish"]["default"] == "false"
    assert inputs["publish_pypi"]["default"] == "false"
    assert inputs["pypi_recovery"]["default"] == ""
    assert inputs["pypi_projects"]["options"] == ["both", "gym", "prime"]
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    for name in ("prepare", "recover", "pypi"):
        assert "permissions" not in jobs[name] and "environment" not in jobs[name]
    assert jobs["publish"]["if"] == "inputs.publish"
    assert jobs["publish"]["needs"] == "prepare"
    assert jobs["publish"]["environment"] == "huggingface"
    upload = jobs["upload_pypi"]
    assert upload["environment"] == "pypi"
    assert upload["permissions"] == {"contents": "read", "id-token": "write"}
    assert upload["strategy"]["max-parallel"] == "1"
    assert upload["strategy"]["fail-fast"] == "true"
    assert (
        upload["strategy"]["matrix"] == "${{ fromJSON(needs.pypi.outputs.projects) }}"
    )
    action = upload["steps"][-1]
    assert action["uses"] == (
        "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
    )
    assert action["if"] == "steps.select.outputs.pending == 'true'"
    assert action["with"] == {"packages-dir": "pypi-dist/${{ matrix.project }}/"}
    for job in jobs.values():
        assert not any("continue-on-error" in step for step in job["steps"])
        for step in job["steps"]:
            if "actions/github-script@" in step.get("uses", ""):
                assert "${{" not in step["with"]["script"]
    assert not any("run" in step for step in jobs["recover"]["steps"])
    subprocess.run(
        [
            "node",
            "-e",
            r"""
const assert = require("node:assert/strict");
const jobs = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const inputs = {publish: false, publish_pypi: false, pypi_recovery: ""};
const needs = {prepare: {result: "success"}, recover: {result: "skipped"},
  pypi: {result: "success", outputs: {pending: "true"}}};
const github = {ref: "refs/heads/main"};
let cancelled = false;
function allowed(name) {
  return new Function("inputs", "needs", "github", "cancelled", "return " + jobs[name].if)(
    inputs, needs, github, () => cancelled);
}
assert.equal(allowed("prepare"), true);
assert.equal(allowed("recover"), false);
assert.equal(allowed("pypi"), false);
inputs.publish_pypi = true;
assert.equal(allowed("pypi"), true);
assert.equal(allowed("upload_pypi"), true);
inputs.pypi_recovery = "explicit pins";
needs.prepare.result = "skipped";
needs.recover.result = "success";
assert.equal(allowed("prepare"), false);
assert.equal(allowed("recover"), true);
assert.equal(allowed("pypi"), true);
needs.recover.result = "failure";
assert.equal(allowed("pypi"), false);
needs.recover.result = "success";
cancelled = true;
assert.equal(allowed("pypi"), false);
assert.equal(allowed("upload_pypi"), false);
cancelled = false;
github.ref = "refs/heads/other";
for (const job of ["prepare", "recover", "pypi"]) assert.equal(allowed(job), false);
""",
        ],
        input=json.dumps(jobs),
        text=True,
        check=True,
        timeout=10,
    )


@pytest.fixture
def gate(release, workflow, tmp_path):
    assets = tmp_path / "release"
    assets.mkdir()
    for package in ("openclaw_gym", "openclaw_gym_prime"):
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            name = f"{package}-1.0.0{suffix}"
            (assets / name).write_bytes(name.encode())
    (assets / "REVISION").write_text(os.environ["GITHUB_SHA"] + "\n")
    (assets / release.ARCHIVE).write_bytes(b"reviewed archive")
    manifest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(assets.iterdir())
    )
    (assets / "SHA256SUMS").write_text(manifest)

    def execute(job, tests):
        step = next(
            s
            for s in workflow["jobs"][job]["steps"]
            if "actions/github-script@" in s.get("uses", "")
        )
        subprocess.run(
            [
                "node",
                "-e",
                r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {createRequire} = require("node:module");
const scriptSource = fs.readFileSync(0, "utf8");
const directory = path.join(process.env.RUNNER_TEMP, "release");
const original = Object.fromEntries(fs.readdirSync(directory).map(name =>
  [name, fs.readFileSync(path.join(directory, name))]));
const assets = Object.entries(original).map(([name, data], i) => ({
  id: i + 1, name, size: data.length, state: "uploaded",
  digest: "sha256:" + createHash("sha256").update(data).digest("hex")
}));
const published = {draft: false, prerelease: false, published_at: "2026-01-01T00:00:00Z",
  tag_name: process.env.TAG, assets};
const context = {repo: {}, sha: process.env.GITHUB_SHA, ref: "refs/heads/main"};
const commit = {sha: context.sha};
let downloads = 0;
let outputs = {};
const core = {setOutput(name, value) { outputs[name] = value; }};
const github = {rest: {repos: {
  async getCommit({ref}) {
    assert.equal(ref, "refs/tags/" + process.env.TAG); return {data: commit};
  },
  async getReleaseByTag({tag}) {
    assert.equal(tag, process.env.TAG); return {data: published};
  },
  async getReleaseAsset({asset_id, headers}) {
    assert.equal(headers.accept, "application/octet-stream");
    downloads++;
    return {data: original[assets.find(a => a.id === asset_id).name]};
  }
}}};
const registry = {};
const fetches = [];
let networkError = false;
globalThis.fetch = async (url, options) => {
  if (networkError) throw new Error("network unavailable");
  assert.equal(options.redirect, "error");
  assert(options.signal instanceof AbortSignal);
  const parsed = new URL(url);
  assert.equal(parsed.origin, "https://pypi.org");
  assert.equal(parsed.pathname.split("/")[3], "1.0.0");
  const project = parsed.pathname.split("/")[2];
  fetches.push(project);
  return {status: registry[project]?.status ?? 404, async json() {
    if (registry[project]?.badJSON) throw new Error("invalid JSON");
    return registry[project]?.body;
  }};
};
const file = name => {
  const asset = assets.find(a => a.name === name);
  return {filename: name, size: asset.size, yanked: false,
    digests: {sha256: asset.digest.slice(7)}};
};
const response = (project, names) => ({status: 200,
  body: {info: {name: project, version: "1.0.0"}, urls: names.map(file)}});
const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
const script = new AsyncFunction("require", "github", "context", "core", scriptSource);
const execute = async () => {
  outputs = {};
  await script(createRequire(process.env.REPO_ROOT + "/package.json"), github, context, core);
};
const cleanup = () => fs.rmSync("pypi-dist", {recursive: true, force: true});
const reject = async pattern => {
  await assert.rejects(execute, pattern);
  assert.equal(fs.existsSync("pypi-dist"), false);
};
"""
                + "\n(async () => {\n"
                + tests
                + r"""
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
            ],
            cwd=tmp_path,
            env={
                "PATH": os.environ["PATH"],
                "RUNNER_TEMP": str(tmp_path),
                "REPO_ROOT": str(release.ROOT),
                "TAG": "v1.0.0",
                "JOB": job,
                "GITHUB_SHA": os.environ["GITHUB_SHA"],
                "DIGEST": hashlib.sha256(manifest.encode()).hexdigest(),
                "PUBLISH_HF": "false",
                "PUBLISH_PYPI": "true",
                "PYPI_PROJECTS": "both",
                "PYPI_RECOVERY": "",
            },
            input=step["with"]["script"],
            text=True,
            check=True,
            timeout=20,
        )

    return execute


@pytest.mark.parametrize("job", ["publish", "pypi", "upload_pypi"])
def test_normal_release_gates_reject_unapproved_inputs(gate, job):
    gate(
        job,
        r"""
await execute(); cleanup();
commit.sha = "b".repeat(40); await reject(/reviewed/); commit.sha = context.sha;
published.draft = true; await reject(/reviewed/); published.draft = false;
published.published_at = null; await reject(/reviewed/); published.published_at = "published";
published.tag_name = "v0.1.0"; await reject(/reviewed/); published.tag_name = process.env.TAG;
published.assets = []; await reject(/seven/);
published.assets = [...assets, {...assets[0], name: "unapproved.whl"}]; await reject(/seven/);
published.assets = assets.map(a => ({...a, digest: "sha256:different"})); await reject(/asset/);
published.assets = assets.map(a => ({...a, state: "new"})); await reject(/asset/);
published.assets = assets.map(a => ({...a, size: a.size + 1})); await reject(/asset/);
published.assets = assets;
const revision = path.join(directory, "REVISION");
fs.writeFileSync(revision, "b".repeat(40) + "\n"); await reject(/REVISION/);
fs.writeFileSync(revision, original.REVISION);
const archive = path.join(directory, "openclaw-gym-hub.zip");
fs.unlinkSync(archive); await reject(/seven/); fs.writeFileSync(archive, original["openclaw-gym-hub.zip"]);
const extra = path.join(directory, "extra.whl");
fs.writeFileSync(extra, "extra"); await reject(/seven/); fs.unlinkSync(extra);
fs.unlinkSync(archive); fs.symlinkSync(revision, archive); await reject(/regular/);
fs.unlinkSync(archive); fs.writeFileSync(archive, original["openclaw-gym-hub.zip"]);
const manifest = path.join(directory, "SHA256SUMS");
fs.writeFileSync(manifest, "bad manifest\n");
const digest = createHash("sha256").update("bad manifest\n").digest("hex");
published.assets = assets.map(a => a.name === "SHA256SUMS" ? {...a, size: 13, digest: "sha256:" + digest} : a);
process.env.DIGEST = digest;
await reject(/manifest/);
fs.writeFileSync(manifest, original.SHA256SUMS); published.assets = assets;
process.env.DIGEST = createHash("sha256").update(original.SHA256SUMS).digest("hex");
published.prerelease = true;
if (process.env.JOB === "publish") {
  await execute();
} else {
  await reject(/stable/);
  published.prerelease = false;
  process.env.TAG = "v1.0.0rc1"; published.tag_name = process.env.TAG;
  await reject(/stable/);
}
""",
    )


def test_pypi_preflight_is_read_only_and_requires_explicit_opt_in(gate):
    gate(
        "pypi",
        r"""
await execute();
assert.equal(fs.existsSync("pypi-dist"), false);
assert.deepEqual(fetches, ["openclaw-gym-prime", "openclaw-gym"]);
assert.equal(outputs.pending, true);
assert.deepEqual(JSON.parse(outputs.projects), {project: ["prime", "gym"]});
process.env.PUBLISH_PYPI = "false"; await reject(/opt-in/); process.env.PUBLISH_PYPI = "true";
context.ref = "refs/heads/other"; await reject(/opt-in/); context.ref = "refs/heads/main";
process.env.PYPI_PROJECTS = "other"; await reject(/Choose/); process.env.PYPI_PROJECTS = "both";
context.sha = "b".repeat(40); await reject(/reviewed/);
""",
    )


def test_pypi_omits_only_matching_files_and_supports_selection_and_noop(gate):
    gate(
        "upload_pypi",
        r"""
const gymWheel = "openclaw_gym-1.0.0-py3-none-any.whl";
registry["openclaw-gym"] = response("openclaw-gym", [gymWheel]);
for (const selection of ["both", "gym", "prime"]) {
  process.env.PYPI_PROJECTS = selection;
  fetches.length = 0;
  await execute();
  assert.deepEqual(fetches, ["openclaw-gym-prime", "openclaw-gym"]);
  const selected = selection === "both" ? ["prime", "gym"] : [selection];
  assert.deepEqual(JSON.parse(outputs.projects), {project: selected});
  assert.equal(outputs.pending, true);
  for (const project of selected) {
    const names = fs.readdirSync(path.join("pypi-dist", project)).sort();
    const expected = project === "gym" ? ["openclaw_gym-1.0.0.tar.gz"] :
      ["openclaw_gym_prime-1.0.0-py3-none-any.whl", "openclaw_gym_prime-1.0.0.tar.gz"];
    assert.deepEqual(names, expected);
    for (const name of names) assert.deepEqual(fs.readFileSync(path.join("pypi-dist", project, name)), original[name]);
  }
  cleanup();
}
for (const name of ["openclaw_gym", "openclaw_gym_prime"]) {
  const project = name.replaceAll("_", "-");
  registry[project] = response(project, assets.filter(a => a.name.startsWith(name + "-")).map(a => a.name));
}
process.env.PYPI_PROJECTS = "both";
await execute();
assert.equal(outputs.pending, false);
assert.deepEqual(JSON.parse(outputs.projects), {project: []});
assert.equal(fs.existsSync("pypi-dist"), false);
""",
    )


def test_pypi_conflicts_and_registry_errors_stop_both_uploads(gate):
    gate(
        "upload_pypi",
        r"""
const name = "openclaw_gym-1.0.0-py3-none-any.whl";
const good = response("openclaw-gym", [name]);
const invalidFiles = [
  {...file(name), filename: "unapproved.whl"},
  {...file(name), size: file(name).size + 1},
  {...file(name), size: String(file(name).size)},
  {...file(name), yanked: true}, {...file(name), yanked: undefined},
  {...file(name), digests: {sha256: "0".repeat(64)}},
];
for (const invalid of invalidFiles) {
  registry["openclaw-gym"] = structuredClone(good);
  registry["openclaw-gym"].body.urls = [invalid];
  await reject();
}
for (const invalid of [null, {}, {info: good.body.info, urls: []},
  {...good.body, urls: [file(name), file(name)]},
  {...good.body, info: {...good.body.info, version: "2.0.0"}}]) {
  registry["openclaw-gym"] = {status: 200, body: invalid}; await reject();
}
registry["openclaw-gym"] = {status: 200, badJSON: true}; await reject();
for (const status of [301, 401, 403, 429, 500]) {
  registry["openclaw-gym"] = {status}; await reject(/preflight/);
}
process.env.PYPI_PROJECTS = "prime";
await reject(/preflight/); // A conflicting unselected project also stops the upload.
networkError = true; await reject(/network/);
""",
    )


def test_recovery_uses_original_revision_and_pinned_assets_without_building(gate):
    gate(
        "recover",
        r"""
context.sha = "b".repeat(40);
const pins = {tag: process.env.TAG, revision: commit.sha, sha256: process.env.DIGEST};
process.env.PYPI_RECOVERY = JSON.stringify(pins);
fs.rmSync(directory, {recursive: true});
await execute();
assert.equal(downloads, 7);
assert.equal(fetches.length, 0);
assert.deepEqual(outputs, {tag: pins.tag, digest: pins.sha256});
for (const [name, data] of Object.entries(original)) assert.deepEqual(fs.readFileSync(path.join(directory, name)), data);
fs.rmSync(directory, {recursive: true});
process.env.PUBLISH_HF = "true"; await reject(/Hugging Face/); process.env.PUBLISH_HF = "false";
process.env.PUBLISH_PYPI = "false"; await reject(/opt-in/); process.env.PUBLISH_PYPI = "true";
for (const invalid of ["", "not JSON", JSON.stringify({...pins, revision: "short"}),
  JSON.stringify({...pins, sha256: "short"}), JSON.stringify({...pins, tag: "v1.0.0rc1"}),
  JSON.stringify({...pins, tag: [pins.tag]}), JSON.stringify({...pins, extra: true})]) {
  process.env.PYPI_RECOVERY = invalid; await reject();
}
assert.equal(downloads, 7);
process.env.PYPI_RECOVERY = JSON.stringify({...pins, revision: context.sha});
await reject(/reviewed/);
process.env.PYPI_RECOVERY = JSON.stringify({...pins, sha256: "0".repeat(64)});
await reject(/manifest/);
fs.rmSync(directory, {recursive: true});
process.env.PYPI_RECOVERY = JSON.stringify(pins);
original["openclaw_gym-1.0.0.tar.gz"] = Buffer.from("different download");
await reject(/asset/);
""",
    )


def test_recovery_upload_preflight_keeps_the_original_revision_boundary(gate):
    gate(
        "upload_pypi",
        r"""
context.sha = "b".repeat(40);
process.env.PYPI_RECOVERY = JSON.stringify({tag: process.env.TAG, revision: commit.sha, sha256: process.env.DIGEST});
await execute();
assert.equal(outputs.pending, true);
cleanup();
process.env.PUBLISH_HF = "true";
await reject(/Hugging Face/);
""",
    )


def test_release_versions_stay_aligned(release):
    version = release.project(release.ROOT)["version"]
    assert release.project(release.ROOT / "integrations/prime")["version"] == version
    assets = release.ROOT / "src/openclaw_gym/space_assets"
    assert (
        tomllib.loads((assets / "project.toml").read_text())["project"]["version"]
        == version
    )
    spec = yaml.load((assets / "openenv.yaml.in").read_text(), Loader=yaml.BaseLoader)
    assert spec["version"] == version
    assert (
        f'org.opencontainers.image.version="{version}"'
        in (assets / "Dockerfile").read_text()
    )
