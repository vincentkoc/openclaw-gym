"""Prepare a GitHub release and sync only the approved Hub archive."""

import argparse
import asyncio
import hashlib
import os
import shutil
import tomllib
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download
from huggingface_hub.utils import validate_repo_id

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "environment": ("dataset", "HF_ENVIRONMENT_ID"),
    "transitions": ("dataset", "HF_TRANSITIONS_ID"),
    "space": ("space", "HF_SPACE_ID"),
}
ARCHIVE = "openclaw-gym-hub.zip"


def project(root: Path) -> dict:
    return tomllib.loads((root / "pyproject.toml").read_text())["project"]


def stage(dist: Path, output: Path) -> None:
    """Build the three Hub layouts with the just-installed Gym wheel."""
    from openclaw_gym.hub import export_bundle

    release = output / "release"
    release.mkdir(mode=0o700)
    for root in (ROOT, ROOT / "integrations/prime"):
        package = project(root)
        stem = f"{package['name'].replace('-', '_')}-{package['version']}"
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            shutil.copyfile(dist / (stem + suffix), release / (stem + suffix))

    bundle = output / "hub"
    print(asyncio.run(export_bundle(bundle)))
    # Ignore owner, timestamps and umask when comparing two builds of a release.
    with ZipFile(release / ARCHIVE, "x") as archive:
        for path in sorted(bundle.rglob("*")):
            if path.is_symlink():
                raise ValueError("unexpected link in staged bundle")
            if path.is_file():
                entry = ZipInfo(path.relative_to(bundle).as_posix())
                entry.external_attr = (
                    0o100755 if path.name == "test.sh" else 0o100644
                ) << 16
                archive.writestr(entry, path.read_bytes())

    (release / "REVISION").write_text(os.environ["GITHUB_SHA"] + "\n")
    checksums = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(release.iterdir())
    ]
    (release / "SHA256SUMS").write_text("".join(checksums))


def publish(archive: Path) -> None:
    """Preflight each existing repo, then add or update the staged files in order."""
    api = HfApi(token=True)
    repos = {}
    with ZipFile(archive) as files:
        operations = {name: [] for name in TARGETS}
        for entry in files.infolist():
            name, path = entry.filename.split("/", 1)
            operations[name].append(
                CommitOperationAdd(path_in_repo=path, path_or_fileobj=files.read(entry))
            )

    for name, (kind, variable) in TARGETS.items():
        repo = os.environ.get(variable, "")
        if repo.count("/") != 1 or (kind, repo.lower()) in repos:
            raise ValueError(f"set {variable} to a distinct owner/name")
        validate_repo_id(repo)
        os.environ["HF_OIDC_RESOURCE"] = f"{kind}s/{repo}"
        if kind == "space":
            info = api.space_info(repo)
            if info.sdk != "docker":
                raise ValueError(f"expected a Docker Space for {repo}")
        else:
            info = api.dataset_info(repo)
        if info.id != repo or not info.sha or info.siblings is None:
            raise ValueError(f"expected an initialized Hub repository for {name}")
        expected = {op.path_in_repo for op in operations[name]}
        extras = (
            {item.rfilename for item in info.siblings} - expected - {".gitattributes"}
        )
        if extras or "README.md" not in expected:
            raise ValueError(f"review the file list for {repo} before syncing")
        repos[kind, repo.lower()] = (name, repo, info.sha)

    for (kind, _), (name, repo, parent) in repos.items():
        os.environ["HF_OIDC_RESOURCE"] = f"{kind}s/{repo}"
        commit = api.create_commit(
            repo_id=repo,
            repo_type=kind,
            operations=operations[name],
            parent_commit=parent,
            commit_message=f"OpenClaw Gym {os.environ['GITHUB_SHA']}",
        )
        print(f"{name} {commit.commit_url}", flush=True)
        root = Path(
            snapshot_download(
                repo_id=repo,
                repo_type=kind,
                revision=commit.oid,
                token=True,
                allow_patterns=[op.path_in_repo for op in operations[name]],
            )
        )
        for op in operations[name]:
            if (root / op.path_in_repo).read_bytes() != op.path_or_fileobj:
                raise ValueError(
                    f"Hub verification failed for {repo}/{op.path_in_repo}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("stage")
    prepare.add_argument("dist", type=Path)
    prepare.add_argument("output", type=Path)
    commands.add_parser("publish").add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.dist, args.output)
    else:
        publish(args.archive)
