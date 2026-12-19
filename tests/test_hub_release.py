"""Exercise the release boundary without a Hub account, token or network."""

import hashlib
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


def test_hub_write_requires_explicit_opt_in_after_read_only_preview(workflow):
    assert set(workflow["on"]) == {"workflow_dispatch"}
    dispatch = workflow["on"]["workflow_dispatch"]
    assert dispatch["inputs"]["publish"]["default"] == "false"
    assert workflow["permissions"] == {"contents": "read"}
    prepare = workflow["jobs"]["prepare"]
    assert prepare["if"] == "github.ref == 'refs/heads/main'"
    assert "permissions" not in prepare and "environment" not in prepare
    publish = workflow["jobs"]["publish"]
    assert publish["if"] == "inputs.publish" and publish["needs"] == "prepare"
    assert publish["environment"] == "huggingface"
    assert publish["permissions"] == {"contents": "read", "id-token": "write"}


def test_pypi_write_is_independent_and_requires_explicit_main_opt_in(workflow):
    dispatch = workflow["on"]["workflow_dispatch"]
    assert dispatch["inputs"]["publish_pypi"]["default"] == "false"
    publish = workflow["jobs"]["pypi"]
    assert publish["if"] == "inputs.publish_pypi && github.ref == 'refs/heads/main'"
    assert publish["needs"] == "prepare" and publish["environment"] == "pypi"
    assert publish["permissions"] == {"contents": "read", "id-token": "write"}
    action = publish["steps"][-1]
    assert action["uses"] == (
        "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
    )
    assert action["with"] == {"packages-dir": "pypi-dist/"}
    assert not any("continue-on-error" in step for step in publish["steps"])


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


@pytest.mark.parametrize("job", ["publish", "pypi"])
def test_release_gate_and_pypi_selection_reject_unapproved_inputs(
    release, workflow, tmp_path, job
):
    steps = workflow["jobs"][job]["steps"]
    gate = next(s for s in steps if "actions/github-script@" in s.get("uses", ""))
    assets = tmp_path / "release"
    assets.mkdir()
    for package in ("openclaw_gym", "openclaw_gym_prime"):
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            name = f"{package}-1.0.0{suffix}"
            (assets / name).write_bytes(name.encode())
    (assets / "REVISION").write_text(os.environ["GITHUB_SHA"] + "\n")
    (assets / "SHA256SUMS").write_bytes(b"reviewed checksums")
    (assets / release.ARCHIVE).write_bytes(b"reviewed archive")
    # Execute the actual workflow gate and selection, including the shared module.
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
const sha = process.env.GITHUB_SHA;
const directory = path.join(process.env.RUNNER_TEMP, "release");
const assets = fs.readdirSync(directory).map(name => ({
  name, state: "uploaded",
  digest: "sha256:" + createHash("sha256").update(fs.readFileSync(path.join(directory, name))).digest("hex")
}));
const release = {draft: false, prerelease: false, tag_name: process.env.TAG, assets};
const commit = {sha};
const github = {rest: {repos: {
  async getCommit({ref}) {
    assert.equal(ref, "refs/tags/" + process.env.TAG);
    return {data: commit};
  },
  async getReleaseByTag({tag}) {
    assert.equal(tag, process.env.TAG);
    return {data: release};
  }
}}};
const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
const verify = new AsyncFunction("require", "github", "context", fs.readFileSync(0, "utf8"));
const check = async () => {
  await verify(createRequire(process.env.REPO_ROOT + "/package.json"), github, {repo: {}, sha});
  if (process.env.JOB === "pypi") {
    assert.deepEqual(fs.readdirSync("pypi-dist").sort(), assets.map(a => a.name).filter(n => /whl$|tar.gz$/.test(n)).sort());
    for (const name of fs.readdirSync("pypi-dist")) {
      assert.deepEqual(fs.readFileSync(path.join("pypi-dist", name)), fs.readFileSync(path.join(directory, name)));
    }
    fs.rmSync("pypi-dist", {recursive: true});
  } else {
    assert.equal(fs.existsSync("pypi-dist"), false);
  }
};
const reject = async pattern => {
  await assert.rejects(check, pattern);
  assert.equal(fs.existsSync("pypi-dist"), false);
};
(async () => {
  await check();
  commit.sha = "b".repeat(40);
  await reject(/reviewed/);
  commit.sha = sha;
  release.draft = true;
  await reject(/reviewed/);
  release.draft = false;
  release.tag_name = "v0.1.0";
  await reject(/reviewed/);
  release.tag_name = process.env.TAG;
  release.assets = [];
  await reject(/asset/);
  release.assets = [...assets, {name: "unapproved.whl", state: "uploaded"}];
  await reject(/seven/);
  release.assets = assets.map(a => ({...a, digest: "sha256:different"}));
  await reject(/asset/);
  release.assets = assets.map(a => ({...a, state: "new"}));
  await reject(/asset/);
  release.assets = assets;
  const revision = path.join(directory, "REVISION");
  fs.writeFileSync(revision, "b".repeat(40) + "\n");
  await reject(/REVISION/);
  fs.writeFileSync(revision, sha + "\n");
  const archive = path.join(directory, "openclaw-gym-hub.zip");
  const original = fs.readFileSync(archive);
  fs.unlinkSync(archive);
  await reject(/seven/);
  fs.writeFileSync(archive, original);
  const extra = path.join(directory, "unrelated-1.0.0-py3-none-any.whl");
  fs.writeFileSync(extra, "unapproved");
  await reject(/seven/);
  fs.unlinkSync(extra);
  release.prerelease = true;
  if (process.env.JOB === "pypi") {
    await reject(/stable/);
    release.prerelease = false;
    process.env.TAG = "v1.0.0rc1";
    release.tag_name = process.env.TAG;
    await reject(/stable/);
  } else {
    await check();
  }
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
        },
        text=True,
        input=gate["with"]["script"],
        check=True,
        timeout=15,
    )
