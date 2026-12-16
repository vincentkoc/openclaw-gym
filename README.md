# OpenClaw Gym

Train or evaluate an OpenClaw agent one model decision at a time. Your policy answers a Responses request. OpenClaw runs the tools. [Harbor](https://github.com/harbor-framework/harbor) starts the task, grades the workspace and shuts it down.

## Try a decision loop offline

Use Python 3.12 or later in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install .
python examples/offline.py
```

The [offline example](examples/offline.py) runs the real episode loop with synthetic tool results and a simulated grade. It needs no Docker daemon, OpenClaw package or model credentials.

```text
read fruit.txt
write out/count.txt
simulation only: 3 decisions, reward 1.0
```

The wheel includes a [practice plan](src/openclaw_gym/practice.json) and the fruit-count task. You can inspect them from any directory.

```python
import openclaw_gym as gym

plan = gym.Manifest.practice()
print(plan.trial().id, plan.trial().task.name)
```

## Run the secretless example

Use a trusted Linux or macOS worker with npm and Docker Compose v2. Choose a new plan filename and run directory. The first two commands work offline. The remaining commands need the package, task image and npm dependencies.

```sh
openclaw-gym init --output practice.json
openclaw-gym validate practice.json
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym validate practice.json --package openclaw-2026.11.5.tgz
openclaw-gym run practice.json --package openclaw-2026.11.5.tgz --output runs/demo
```

The scripted policy makes three decisions. A non-root agent reads the fruit list and writes the count under `out/`. Expect a grade of `1.0` and a private trace at `runs/demo/0001.json`. The policy reports no token usage. You can also invoke the CLI with `python -m openclaw_gym`.

## Replay and export

```sh
openclaw-gym replay runs/demo/0001.json
openclaw-gym export runs/demo/0001.json --output runs/demo/rows.jsonl
```

Both commands work offline. Expect four replay frames and three training rows. A zero grade is valid. A truncated episode has an unknown reward. Keep traces, exports and logs private. **Evaluation traces support replay only. Keep benchmarks out of training.**

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Build a plan, run trials or step an episode | [Python API](docs/api.md) |
| Pin local tasks or collect training rows | [Training examples](docs/training.md) |
| Use Hugging Face | [Build a native OpenEnv Space](docs/huggingface.md#build-an-openenv-space) · [Share a Harbor dataset](docs/huggingface.md#build-the-practice-dataset) |
| Use a training library | [Gymnasium](docs/training.md#gymnasium) · [Hugging Face Datasets](docs/training.md#hugging-face-datasets) · [OpenEnv](docs/training.md#hugging-face-openenv) · [Prime Intellect Verifiers](integrations/prime/README.md) |
| Connect a gateway, check costs or diagnose a failed run | [Runtime guide](docs/runtime.md) |
| Evaluate registry tasks or select a frozen Terminal-Bench profile | [Evaluation guide](docs/evaluation.md) |
| Run the offline test suites or check a real worker | [Development guide](CONTRIBUTING.md) |
