# Hugging Face RL environments

Choose the format for the job. All three paths use training data only.

| Goal | Format |
| --- | --- |
| Play a native environment with a small action space | [OpenEnv Docker Space](#build-an-openenv-space) |
| Run a pinned task on Harbor | [Hub RL environment dataset](https://huggingface.co/docs/hub/datasets-cards#declare-an-rl-environment-dataset) |
| Analyze private training transitions | [Hugging Face Datasets](training.md#hugging-face-datasets) |

## Build an OpenEnv Space

Use `openclaw-gym hf space` to stage a self-contained [OpenEnv](https://huggingface.co/docs/openenv/getting_started/environment-builder) package. It includes `openenv.yaml`, a Dockerfile, the Python server and client, and a three-action validation plan. The command reads the installed package. It does no network I/O and never uploads files.

```sh
python -m pip install '.[openenv]'
openclaw-gym hf space --output runs/fruit-space
openenv validate runs/fruit-space --level static --skip-build
docker build -t openclaw-practice runs/fruit-space
docker run --rm --init --cpus 2 --memory 4g -p 127.0.0.1:8000:8000 openclaw-practice
```

The build needs the Python and npm registries. It checks the OpenClaw package digest before installation. Use Docker for the native runtime. The image supplies Node, OpenClaw and the absolute task paths. It runs one non-root worker without access to the Docker socket.

In another terminal, run `openclaw-gym hf play`. For a different port, use `--port PORT`. The [client](../src/openclaw_gym/space_assets/client.py) reads the fruit list through OpenClaw, counts matching lines and sends an integer. OpenClaw writes the answer. The original grader decides the reward. Expect `{"status": "graded", "reward": 1.0}`. The generated `client.py` also works with just OpenEnv installed.

To play a public Space after a separate Hub deployment, set `SPACE` to its `OWNER/NAME`. The client opens a secure WebSocket to the hosted Space. This path needs no local Docker daemon.

```sh
openclaw-gym hf play --space "$SPACE"
```

Each episode uses private temporary state. The Space accepts only `read`, `write` with a count, and `finish`. For full Responses actions and persistent private traces, use the [OpenEnv worker on Harbor](training.md#hugging-face-openenv). Keep all benchmark tasks and results out of both training paths.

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

Expect a grade of 1, three decisions and a clean project shutdown. An uncertain result needs [worker reconciliation](runtime.md#check-shutdown).
