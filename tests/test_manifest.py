import hashlib
import io
import json
import shutil
import subprocess
import tarfile

import pytest
from pydantic import ValidationError

from openclaw_gym.manifest import PRACTICE, REFERENCE_EXPORTER, Manifest

from . import EXAMPLE


def test_installed_cli_validates_packaged_task():
    result = subprocess.run(
        ["openclaw-gym", "validate", str(EXAMPLE)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["order"] == ["practice-1"]


def test_order_and_unresolved_provider_are_explicit():
    data = json.loads(EXAMPLE.read_text())
    data["model"].update(
        provider="router", requested="org/model:variant", resolved=None
    )
    data["trials"].insert(0, dict(data["trials"][0], id="z"))
    plan = Manifest.model_validate_json(json.dumps(data))
    assert plan.model.resolved is None
    assert [t.id for t in plan.trials] == ["z", "practice-1"]
    data["trials"].reverse()
    assert Manifest.model_validate_json(json.dumps(data)).digest != plan.digest
    del data["model"]["resolved"]
    with pytest.raises(ValidationError):
        Manifest.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("schema_version", "future"),
        ("harbor", "latest"),
        ("split", "evaluation"),
        ("limits.requests", True),
        ("limits.total_tokens", 100),
        ("openclaw.commit", "abc"),
        ("openclaw.digest", "latest"),
        ("model.api_key", "unexpected"),
    ],
)
def test_rejects_ambiguous_plans(field, replacement):
    data = json.loads(EXAMPLE.read_text())
    path = field.split(".")
    target = data if len(path) == 1 else data[path[0]]
    target[path[-1]] = replacement
    with pytest.raises(ValidationError):
        Manifest.model_validate_json(json.dumps(data))


def test_duplicate_id_and_benchmark_training_rejected():
    data = json.loads(EXAMPLE.read_text())
    data["trials"] *= 2
    with pytest.raises(ValidationError, match="unique"):
        Manifest.model_validate_json(json.dumps(data))
    data["trials"].pop()
    data["trials"][0]["task"].update(name="terminal-bench/example", source="local")
    with pytest.raises(ValidationError, match="evaluation only"):
        Manifest.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    "name",
    [
        "shellbench/example",
        "parsewave/e4ecde-t2-browser-form-fix",
        "computer-use/denver-reimbursement-pack",
    ],
)
def test_public_shellbench_native_names_cannot_bypass_training_guard(name):
    data = json.loads(EXAMPLE.read_text())
    data["trials"][0]["task"].update(name=name, source="local")
    with pytest.raises(ValidationError, match="evaluation only"):
        Manifest.model_validate_json(json.dumps(data))


def test_checks_task_resources_and_verifier_bytes(tmp_path):
    data = json.loads(EXAMPLE.read_text())
    task = data["trials"][0]["task"]
    task["source"] = "local"
    local = shutil.copytree(PRACTICE, tmp_path / task["name"])
    plan = Manifest.model_validate_json(json.dumps(data))
    plan.check_inputs(tmp_path)
    task["resources"]["cpus"] = 1
    with pytest.raises(ValueError, match="resource"):
        Manifest.model_validate_json(json.dumps(data)).check_inputs(tmp_path)
    (local / "tests/test.sh").write_text("exit 1")
    with pytest.raises(ValueError, match="digest"):
        plan.check_inputs(tmp_path)


@pytest.mark.parametrize(
    ("package", "name", "build"),
    [
        (
            Manifest.load(EXAMPLE).openclaw,
            "openclaw",
            "build-info",
        ),
        (REFERENCE_EXPORTER, "@openclaw/openclaw-atif", "benchmark-build"),
    ],
)
def test_checks_both_digest_and_build_metadata(tmp_path, package, name, build):
    path = tmp_path / "agent.tgz"
    with tarfile.open(path, "w:gz") as archive:
        for file, extra in (
            ("package.json", {"name": name}),
            (f"dist/{build}.json", {"commit": package.commit}),
        ):
            payload = json.dumps(dict(extra, version=package.version)).encode()
            info = tarfile.TarInfo("package/" + file)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    candidate = package.model_copy(update={"digest": digest})
    candidate.verify(path)
    with pytest.raises(ValueError, match="identity"):
        candidate.model_copy(update={"commit": "0" * 40}).verify(path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        candidate.verify(path)


def test_pin_local_task_rechecks_content_and_split(tmp_path):
    import openclaw_gym as gym

    source = shutil.copytree(PRACTICE, tmp_path / "local/fruit")
    config = source / "task.toml"
    config.write_text(
        config.read_text().replace("openclaw-gym/fruit-count", "local/fruit")
    )
    task = gym.TaskRef.from_local(source)
    assert task.source == "local" and task.name == "local/fruit"
    plan = gym.Manifest.practice().with_trials(gym.TrialSpec(id="one", task=task))
    assert plan.trial().task == task
    plan.check_inputs(tmp_path)
    with pytest.raises(ValidationError, match="unique"):
        plan.with_trials(plan.trial(), plan.trial())
    with pytest.raises(ValidationError, match="evaluation only"):
        plan.with_trials(
            gym.TrialSpec(
                id="eval", task=task.model_copy(update={"source": "registry"})
            )
        )
    (source / "instruction.md").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        plan.check_inputs(tmp_path)
