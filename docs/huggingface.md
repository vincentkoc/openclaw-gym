# Hugging Face RL environments

Use the [Hub RL environment format](https://huggingface.co/docs/hub/datasets-cards#declare-an-rl-environment-dataset) to share a task. Use [Hugging Face Datasets](training.md#hugging-face-datasets) to inspect private training transitions. These workflows use different files.

## Build the practice dataset

Install the project in a fresh Python 3.12 environment. Use new output directories. These commands work offline after installation.

```sh
python -m pip install '.[huggingface,openenv]'
openclaw-gym hf dataset --output runs/fruit-hub
openclaw-gym hf load runs/fruit-hub --output runs/fruit-local
openclaw-gym validate runs/fruit-local/practice.json --tasks-dir runs/fruit-local/tasks
```

The first Gym command stages a dataset card and five files under `tasks/fruit-count/`. Only this directory layout goes to the Hub. The card declares `rl-environment`, `harbor` and `openenv`. The operation never uploads anything. Review the fresh dataset directory before any separate publication. Never upload a run directory, checkout, evaluation task or trace.

Harbor reads `tasks/` as a local dataset. OpenEnv discovers the same task from the dataset root.

```python
from openenv.harbor.tasks import resolve_task_dirs

(task,) = resolve_task_dirs("runs/fruit-hub")
print(task.name)
```

## Load a pinned Hub revision

For an existing practice dataset, set `REPO` to the Hub dataset ID and `REVISION` to its full 40-character commit SHA. The following command uses the Hugging Face Hub SDK and its usual cache.

```sh
openclaw-gym hf load "$REPO" --revision "$REVISION" --output runs/from-hub
```

Gym reads only the five expected task files. It compares the bytes with the installed practice task before parsing any downloaded config. It writes regular files under `tasks/openclaw-gym/fruit-count/` and creates a training plan with the installed model and limits. It ignores any plan supplied by the dataset. A changed task requires a separate review. This loader accepts only the practice fixture.

In Python, use `export_practice(output)` and `load_practice(source, output, revision=...)` from `openclaw_gym.hub`. Use a `Path` for local directories, or a string repo ID and pinned revision for the Hub. The loader returns a `Manifest`.

## Run the loaded task

Use the package and worker from the [practice run](../README.md#run-the-secretless-example). The task root is the `tasks/` directory in the new local copy. This command uses the original Harbor lifecycle and grader.

```sh
openclaw-gym run runs/fruit-local/practice.json \
  --tasks-dir runs/fruit-local/tasks --package openclaw-2026.11.5.tgz --output runs/hf-episode
openclaw-gym replay runs/hf-episode/0001.json
```

Expect a grade of 1, three decisions and confirmed project cleanup. An uncertain result needs [worker reconciliation](runtime.md#check-shutdown).
