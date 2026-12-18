# OpenClaw Gym

OpenClaw Gym is a Python environment for reinforcement learning with [OpenClaw](https://github.com/openclaw/openclaw) agents. Your policy chooses each action. A grader scores the result.

**How many pears are in `fruit.txt`?** The agent must write the answer to `out/count.txt`. A correct chat reply earns zero if the file is missing.

## Try it without Docker

Use Python 3.12+ from the repository root. Already installed? Run the last command anywhere.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo
```

```text
read fruit.txt -> pear, lime, pear, kiwi, pear
write out/count.txt -> 3
simulated reward 1.0
```

Try `openclaw-gym demo --count 0`. The reward drops to `0.0`. The demo runs offline and simulates the tools and grade in memory.

## Run it with OpenClaw

OpenClaw runs the tools in a container. [Harbor](https://github.com/harbor-framework/harbor) grades the file. The [Python policy](src/openclaw_gym/policy.py) needs no model or API key.

Use npm and Docker Compose v2 on Linux or macOS. Run `init` once. The first run downloads the task image.

```sh
openclaw-gym init
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym run practice.json \
  --package openclaw-2026.11.5.tgz --output runs/pears
```

Look for `"status": "graded"` and `"reward": 1.0`. Use a fresh output directory for each run.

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

The [grader](src/openclaw_gym/practice/tests/test.sh) scores the whole task at the last step. That's why the first two rewards are zero.

**[Write your own Python policy](docs/training.md#supply-a-policy)** and test it offline with `gym.demo()`.

Keep traces private. [Benchmark runs](docs/evaluation.md) support replay only. Never use them for training.

[Gymnasium](docs/training.md#gymnasium) · [Hugging Face](docs/training.md#build-an-openenv-space) · [Prime Intellect](integrations/prime/README.md) · [Examples](examples) · [Contributing](CONTRIBUTING.md)
