"""The public Python surface also works outside a source checkout."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import openclaw_gym as gym

EXAMPLE = Path("examples/practice.json").absolute()


def test_installed_practice_plan_roundtrips_without_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = gym.Manifest.practice()
    assert plan == gym.Manifest.load(EXAMPLE)
    plan.check_inputs()
    assert plan.trial() == plan.trial("practice-1")
    plan.save("plan.json")
    assert gym.Manifest.load("plan.json").digest == plan.digest
    assert Path("plan.json").stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        plan.save("plan.json")


def test_installed_cli_creates_an_offline_plan(tmp_path):
    command = ["openclaw-gym", "init", "--output", "local.json"]
    created = subprocess.run(
        command, check=False, cwd=tmp_path, capture_output=True, text=True
    )
    assert created.returncode == 0, created.stderr
    plan = tmp_path / "local.json"
    original = plan.read_bytes()
    checked = subprocess.run(
        ["openclaw-gym", "validate", plan], check=True, capture_output=True, text=True
    )
    assert json.loads(checked.stdout)["manifest"] == gym.Manifest.load(EXAMPLE).digest
    assert (
        subprocess.run(
            command, check=False, cwd=tmp_path, capture_output=True
        ).returncode
        == 2
    )
    assert plan.read_bytes() == original


def test_trial_selection_is_explicit_and_rejects_unknown_ids():
    data = json.loads(EXAMPLE.read_text())
    data["trials"].insert(0, dict(data["trials"][0], id="first"))
    plan = gym.Manifest.model_validate_json(json.dumps(data))
    assert plan.trial("practice-1") == plan.trials[1]
    with pytest.raises(ValueError, match="trial_id"):
        plan.trial()
    with pytest.raises(ValueError, match="trial ID"):
        plan.trial("absent")


def test_base_import_does_not_load_optional_integrations_or_harbor_driver(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from openclaw_gym import Episode, Frame, Manifest, Outcome, ResponsesPolicy, Trace, practice

Manifest.practice()
for name in ("gymnasium", "openenv", "datasets", "openclaw_gym.harbor"):
    assert name not in sys.modules, name
""",
        ],
        cwd=tmp_path,
        check=True,
    )
