"""Exercise Harbor's actual filtered artifact staging under a private umask."""

import asyncio
import hashlib
import os
import stat
from pathlib import Path

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.trial.config import ArtifactConfig
from harbor.trial.trial import Trial
from pydantic import ValidationError

from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.runtime import observe

PLAN = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())


def mode(path):
    return stat.S_IMODE(path.lstat().st_mode)


def test_transfer_mode_is_opt_in_and_part_of_the_manifest_digest():
    assert "artifact_transfer" not in PLAN.model_dump()
    original = PLAN.model_dump_json(exclude={"artifact_transfer"}).encode()
    assert PLAN.digest == "sha256:" + hashlib.sha256(original).hexdigest()
    plan = Manifest.model_validate(
        dict(PLAN.model_dump(), artifact_transfer="safe-directory-modes-v1")
    )
    assert plan.digest != PLAN.digest
    with pytest.raises(ValidationError):
        Manifest.model_validate(dict(PLAN.model_dump(), artifact_transfer="unknown"))


@pytest.mark.parametrize("stop", ["success", "error", "cancel", "native"])
def test_directory_modes_and_staging_cleanup(tmp_path, monkeypatch, stop):
    seen = []

    async def empty_dirs(self, dirs, *, chmod):
        assert chmod

    async def upload_dir(self, source_dir, target_dir):
        if target_dir == "/logs/artifacts":
            return
        assert target_dir == "/app/out"
        assert (source_dir / "shared/report.txt").read_text() == "synthetic"
        assert not (source_dir / "outside").exists()
        assert (source_dir / "alias").is_symlink()
        seen.append(
            [mode(source_dir / name) for name in ("shared", "shared/sub", "private")]
        )
        if stop == "error":
            raise OSError("upload failed")
        if stop == "cancel":
            raise asyncio.CancelledError

    monkeypatch.setattr(DockerEnvironment, "empty_dirs", empty_dirs)
    monkeypatch.setattr(DockerEnvironment, "upload_dir", upload_dir)

    async def exercise():
        driver = HarborDriver(PLAN, PLAN.trials[0], tmp_path / "unused", tmp_path)
        config = driver.config()
        config.artifacts = [ArtifactConfig(source="/app/out", destination="custom")]
        trial = await Trial.create(config)
        plan = (
            PLAN
            if stop == "native"
            else PLAN.model_copy(
                update={"artifact_transfer": "safe-directory-modes-v1"}
            )
        )
        artifacts = trial.paths.artifacts_dir
        source = artifacts / "custom"
        public = source / "shared"
        (public / "sub").mkdir(parents=True)
        try:
            (source / "private").mkdir(mode=0o700)
            (public / "report.txt").write_text("synthetic")
            (public / "sub").chmod(0o777)
            public.chmod(0o555)
            (source / "alias").symlink_to("shared")
            (source / "outside").symlink_to(tmp_path)
            try:
                with observe(trial, plan, []):
                    await trial._artifact_handler.upload_artifacts(
                        trial.agent_environment,
                        artifacts,
                        source_artifacts_dir="/logs/artifacts",
                        target_artifacts_dir="/logs/artifacts",
                    )
            except (OSError, asyncio.CancelledError) as exc:
                assert stop == ("error" if isinstance(exc, OSError) else "cancel")
            else:
                assert stop in ("success", "native")
            assert mode(public) == 0o555
            assert mode(public / "sub") == 0o777
            assert not list(artifacts.parent.glob(".verifier-artifacts-*"))
            expected = [0o700] * 3 if stop == "native" else [0o555, 0o755, 0o700]
            assert seen == [expected]
        finally:
            trial._close_logger_handler()
            public.chmod(0o755)

    previous = os.umask(0o077)
    try:
        asyncio.run(exercise())
    finally:
        os.umask(previous)
