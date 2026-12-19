"""Run the documented examples without allocating a container or calling a model."""

import re
import runpy
import shutil
import subprocess
import sys
from importlib.metadata import metadata
from pathlib import Path

import pytest

import openclaw_gym as gym
from openclaw_gym.accounting import Turn
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.trace import Environment

from .test_shellbench import release

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_installed_quickstart_needs_no_checkout(tmp_path):
    description = metadata("openclaw-gym")["Description"]
    assert not re.search(r"\]\((?![a-z]+:|#)", description)
    snippet = re.search(r"```python\n(.+?)\n```", description, re.DOTALL)
    assert snippet
    output = subprocess.check_output(
        [sys.executable, "-c", snippet[1]], cwd=tmp_path, text=True, timeout=30
    )
    assert output.strip() == "3 decisions, reward 1.0"


def test_offline_example_from_an_empty_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, EXAMPLES / "offline.py"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == [
        "read fruit.txt",
        "write out/count.txt",
        "simulation only: 3 decisions, reward 1.0",
    ]


def example(monkeypatch, name, *args):
    script = str(EXAMPLES / f"{name}.py")
    monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
    runpy.run_path(script, run_name="__main__")


@pytest.fixture
def local_driver(monkeypatch):
    async def trial(self, decide):
        self.private = self.output / self.spec.id
        self.private.mkdir(parents=True)
        reply = await decide(
            {"model": self.plan.model.requested, "input": [{"type": "message"}]}
        )
        assert reply["output"][0]["name"] == "read"
        return gym.Outcome(status="graded", rewards={"reward": 0}, reward_valid=True)

    monkeypatch.setattr(HarborDriver, "__call__", trial)


def test_collect_and_dataset_examples(tmp_path, monkeypatch, local_driver, capsys):
    output = tmp_path / "run"
    example(monkeypatch, "collect", "--package", "unused", "--output", output)
    assert capsys.readouterr().out.splitlines() == [
        "practice-1 0.0 1",
        "practice-2 0.0 1",
    ]
    assert (output / "practice-2.jsonl").is_file()
    example(monkeypatch, "dataset", output / "0001.json", output / "0002.json")
    report = capsys.readouterr().out
    assert "2 training transitions" in report and "observation" not in report


def test_gymnasium_example_keeps_zero_grade(
    tmp_path, monkeypatch, local_driver, capsys
):
    output = tmp_path / "gym"
    example(monkeypatch, "gymnasium_loop", "--package", "unused", "--output", output)
    assert capsys.readouterr().out.strip() == "0.0 graded"
    assert gym.Trace.load(output / "trace.json").final.reward == 0


def test_openenv_client_example_uses_the_worker_session(
    tmp_path, monkeypatch, local_driver, capsys, on_loopback
):
    from openclaw_gym.openenv import create_app

    episode = gym.make(gym.Manifest.practice(), package="unused", output=tmp_path)
    on_loopback(
        create_app(episode),
        lambda port: example(monkeypatch, "openenv_client", "--port", port),
    )
    assert "0.0 graded" in capsys.readouterr().out
    assert gym.Trace.load(tmp_path / episode.trial.id / "trace.json").final.reward == 0


def test_local_plan_example_pins_the_selected_task(tmp_path, monkeypatch):
    source = gym.Manifest.practice().trial().task.path(None)
    task = shutil.copytree(source, tmp_path / "local/fruit")
    config = task / "task.toml"
    config.write_text(
        config.read_text().replace("openclaw-gym/fruit-count", "local/fruit")
    )
    plan = tmp_path / "plan.json"
    example(
        monkeypatch,
        "local_plan",
        "--template",
        EXAMPLES / "practice.json",
        "--output",
        plan,
        task,
    )
    pinned = gym.Manifest.load(plan)
    assert pinned.trial().task.name == "local/fruit"
    pinned.check_inputs(tmp_path)


def test_local_plan_rejects_tasks_from_different_roots(tmp_path, monkeypatch):
    source = gym.Manifest.practice().trial().task.path(None)
    paths = [
        shutil.copytree(source, tmp_path / root / "openclaw-gym/fruit-count")
        for root in ("first", "second")
    ]
    output = tmp_path / "plan.json"
    with pytest.raises(ValueError, match="TASKS_DIR"):
        example(
            monkeypatch,
            "local_plan",
            "--template",
            EXAMPLES / "practice.json",
            "--output",
            output,
            *paths,
        )
    assert not output.exists()


def test_terminal_bench_example_pins_dataset_revision(tmp_path, monkeypatch):
    output = tmp_path / "runs/logs.json"
    example(monkeypatch, "terminal_bench", "--model", "test-model", "--output", output)
    plan = gym.Manifest.load(output)
    assert plan.split == "evaluation" and plan.incremental
    assert plan.evaluation and plan.evaluation.task_native
    assert not plan.evaluation.baseline_comparable
    assert plan.model.requested == "test-model" and plan.model.resolved is None
    task = plan.trial().task
    assert (
        task.source == "registry"
        and task.name == "terminal-bench/log-summary-date-ranges"
    )
    assert (
        task.digest
        == "sha256:bd0eb5e8434840a46c623c8d29c71b4a6d0fc5c7bcbf637b6d1aef36b98f5cc5"
    )
    assert task.resources == gym.Resources(
        cpus=1, memory_mb=2048, storage_mb=10240, gpus=0
    )


@pytest.fixture
def browser_plans(tmp_path, monkeypatch):
    snapshot = release(
        tmp_path / "synthetic", monkeypatch, slug="e4ecde-t2-browser-form-fix"
    )
    out = tmp_path / "browser"
    example(monkeypatch, "shellbench", "--snapshot", snapshot, "--output", out)
    return gym.Manifest.load(out / "seven.json"), gym.Manifest.load(out / "six.json")


def test_shellbench_plans_change_only_ls(browser_plans, tmp_path):
    seven, six = browser_plans
    assert six.split == "evaluation" and six.trial().task.source == "shellbench"
    assert six.model.action_format == "ollama-json-v1"
    assert six.workspace_tools == (
        "apply_patch",
        "edit",
        "exec",
        "process",
        "read",
        "write",
    )
    assert six.with_workspace_tools(*six.workspace_tools, "ls") == seven
    six.check_inputs(tmp_path / "browser/tasks")
    with pytest.raises(ValueError, match="evaluation only"):
        gym.Manifest.practice().with_trials(six.trial())


def browser_trace(plan, *, clean=True, image="a", reward=0.0):
    env = Environment(
        project="fixture",
        resources=plan.trial().task.resources,
        image_id="sha256:" + image * 64,
        containers_removed=clean,
        project_removed=clean,
    )
    turn = Turn(
        request={
            "model": plan.model.requested,
            "input": ["private text"],
            "max_output_tokens": 8,
        },
        requested_ms=1,
        answered_ms=2,
        response={
            "id": "resp_fixture",
            "status": "completed",
            "output": [],
            "service_tier": "default",
            "model": plan.model.resolved,
            "usage": {
                "input_tokens": 90,
                "input_tokens_details": {"cached_tokens": 60},
                "output_tokens": 5,
            },
        },
    )
    return gym.Trace(
        schema_version="openclaw-gym/trace-v1",
        manifest=plan,
        manifest_digest=plan.digest,
        trial_id=plan.trial().id,
        attempt="fixture",
        phase_ms={},
        elapsed_ms=3,
        gateway_receipts=True,
        environments=(env,),
        turns=(turn,),
        outcome=gym.Outcome(
            status="graded", rewards={"reward": reward}, reward_valid=True
        ),
    )


def test_compare_tools_keeps_zero_grade_and_counts_cache_once(
    browser_plans, tmp_path, monkeypatch, capsys
):
    seven, six = browser_plans
    a, b = tmp_path / "before", tmp_path / "after"
    browser_trace(seven).save(a)
    browser_trace(six, reward=1).save(b)
    capsys.readouterr()
    example(monkeypatch, "compare_tools", a, b)
    assert [line.split() for line in capsys.readouterr().out.splitlines()] == [
        ["run", "tools", "reward", "requests", "tokens"],
        ["before", "7", "0", "1", "95"],
        ["after", "6", "1", "1", "95"],
    ]


@pytest.mark.parametrize(
    "fault", ["same", "budget", "unclean", "image", "tier", "truncated"]
)
def test_compare_tools_refuses_incomplete_pairs(
    browser_plans, tmp_path, monkeypatch, capsys, fault
):
    seven, six = browser_plans
    a, b = tmp_path / "before", tmp_path / "after"
    browser_trace(seven).save(a)
    if fault == "budget":
        limits = six.limits.model_copy(update={"requests": 1})
        six = six.model_copy(update={"limits": limits})
    other = browser_trace(
        seven if fault == "same" else six,
        clean=fault != "unclean",
        image="b" if fault == "image" else "a",
    )
    if fault == "tier":
        other.turns[0].response["service_tier"] = "fast"
    if fault == "truncated":
        turn = other.turns[0].model_copy(update={"response": None, "answered_ms": None})
        other = other.model_copy(
            update={"turns": (turn,), "outcome": gym.Outcome(status="timeout")}
        )
    other.save(b)
    capsys.readouterr()
    with pytest.raises(SystemExit, match="2"):
        example(monkeypatch, "compare_tools", a, b)
    result = capsys.readouterr()
    assert not result.out and "private text" not in result.err
    assert "Could not load" not in result.err
