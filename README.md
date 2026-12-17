# OpenClaw Gym

OpenClaw Gym is a Python environment for reinforcement learning with [OpenClaw](https://github.com/openclaw/openclaw) agents. Choose actions, replay a run and collect training data.

**How many pears are in the file?** In the first task, the agent reads `fruit.txt` and writes the count to `out/count.txt`. A correct reply in chat earns zero if the file is missing.

## Try it without Docker

Run these commands from the repository root with Python 3.12 or later. This demo simulates the tools and the grade in memory. It needs no API key and writes no task files.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/offline.py
```

```text
read fruit.txt
write out/count.txt
simulation only: 3 decisions, reward 1.0
```

## Run it with OpenClaw

OpenClaw runs the tools in a container and [Harbor](https://github.com/harbor-framework/harbor) grades the file. A [Python policy](src/openclaw_gym/policy.py) chooses each action without calling a model.

Use npm and Docker Compose v2 on Linux or macOS. The first run downloads the task image and dependencies. Choose a new output directory each time.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym run examples/practice.json \
  --package openclaw-2026.11.5.tgz --output runs/pears
```

Look for `"status": "graded"` and `"reward": 1.0`. Gym saves the run in `runs/pears/0001.json`.

## Read the saved run

```python
from openclaw_gym import Trace

trace = Trace.load("runs/pears/0001.json")
for step in trace.transitions():
    action = step["action"]["output"][0]
    print(action.get("name", "finish"), step["reward"])
```

```text
read 0.0
write 0.0
finish 1.0
```

The first two zeros mean the [grader](src/openclaw_gym/practice/tests/test.sh) hasn't run yet. The last step carries the score for the whole task.

**[Change one decision](docs/training.md#supply-a-policy)** to see what happens when the agent writes the wrong answer.

Keep traces private. [Benchmark runs](docs/evaluation.md) support replay only. Never use them for training.

[Gymnasium](docs/training.md#gymnasium) · [Hugging Face](docs/training.md#build-an-openenv-space) · [Prime Intellect](integrations/prime/README.md) · [Examples](examples) · [Contributing](CONTRIBUTING.md)
