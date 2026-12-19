![A lobster navigating a wooden maze toward a pear, seen from above](docs/openclaw-gym.jpg)

# OpenClaw Gym

Train and evaluate [OpenClaw](https://github.com/openclaw/openclaw) agents in Python. Score a change to the workspace, then inspect the tool calls and token usage behind it.

[![Python 3.12+](docs/badges/python.svg)](pyproject.toml) [![Harbor 0.27.0](docs/badges/harbor.svg)](pyproject.toml) [![Sponsor Vincent on GitHub](docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

**English** · [简体中文](docs/i18n/README.zh-CN.md) · [日本語](docs/i18n/README.ja.md) · [한국어](docs/i18n/README.ko.md) · [Español](docs/i18n/README.es.md) · [Français](docs/i18n/README.fr.md) · [Deutsch](docs/i18n/README.de.md) · [Русский](docs/i18n/README.ru.md)

## Does an agent need `ls` to fix a browser form?

We ran the same [ShellBench](https://huggingface.co/datasets/OpenClaw/ShellBench) task twice with OpenClaw and a local `qwen3-coder:30b`. Both attempts passed. The only change to the plan was whether OpenClaw offered a directory listing tool.

| Workspace tools | Reward | Model requests | Input + output tokens |
| --- | ---: | ---: | ---: |
| `read`, `write`, `edit`, `apply_patch`, `exec`, `process`, `ls` | 1 | 14 | 91,292 |
| Same tools without `ls` | 1 | 7 | 40,012 |

That’s one pair on one task. The agent could still list files with `exec`. Token totals count cached input once.

**Prepare both plans** from the repository root with Python 3.12+. This downloads one pinned task from Hugging Face. It needs no Docker, model or API key.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[huggingface]'
python examples/shellbench.py --output runs/browser
openclaw-gym validate runs/browser/six.json --tasks-dir runs/browser/tasks
```

The [example](examples/shellbench.py) writes `seven.json` and `six.json` alongside the task. [Run the pair and compare traces](docs/evaluation.md#compare-two-tool-sets) on an isolated worker. Keep benchmarks and their traces out of training.

## Check a Terminal-Bench task

The [log summary example](examples/terminal_bench.py) pins one task from Terminal-Bench 2.0. Set `MODEL` to the OpenAI model ID you plan to evaluate. Harbor downloads and checks the task without running it.

```sh
python examples/terminal_bench.py --model "$MODEL" --output runs/logs.json
openclaw-gym validate runs/logs.json --resolve-tasks
```

Look for an empty `pending_registry_tasks` list and the task’s declared 1 CPU and 2 GiB. The plan keeps `baseline_comparable` set to `false`. Check the [frozen runtime requirements](docs/evaluation.md#frozen-terminal-bench-profile) before running it.

## More examples

| Try it | What you’ll see | Python |
| --- | --- | --- |
| [Drive a browser](docs/training.md#drive-a-browser-from-a-screenshot) | Use a [screenshot](docs/computer-use.png) to click pears or type the count in Chrome. Gym grades the saved answer. | [computer_use.py](examples/computer_use.py) |
| [Learn from 60 decisions](docs/training.md#learn-from-hugging-face-rows) | Learn from a synthetic Hugging Face Dataset and compare two policies in Gymnasium. | [learn_index.py](examples/learn_index.py) |
| [Make preference pairs](docs/training.md#build-preference-pairs) | Turn synthetic rewards into `prompt`, `chosen` and `rejected` rows for TRL. | [preferences.py](examples/preferences.py) |
| [Compare tool sets](docs/evaluation.md#compare-two-tool-sets) | Check two private traces and print rewards, request counts and tokens. | [compare_tools.py](examples/compare_tools.py) |

## Try it without Docker

**Train on a synthetic inbox.** Which index helps SQLite fetch the 20 newest unread messages in a mailbox? Use the environment above, or install just Gym with `python -m pip install .` in a fresh environment.

```sh
openclaw-gym demo sqlite
```

The [trainer](src/openclaw_gym/examples/sqlite.py) tries five indexes on mailbox and sender searches. After 20 episodes it tests the winning mailbox index on 50,000 fresh messages. SQLite measures the query work. The reward is the fraction of steps saved if the same 20 rows come back in order.

```text
write out/index.sql
  CREATE INDEX lookup ON messages(mailbox_id, received_at);
157,139 -> 361 SQLite VM steps
20 rows unchanged, reward 0.9977
```

File access is simulated. Step counts vary by SQLite version and exclude index creation.

## Give your trainer the OpenClaw skill

Preview the [bundled skill](src/openclaw_gym/skills/openclaw-gym/SKILL.md) with `openclaw-gym skill`. Install it in your trainer’s workspace with the virtual environment active.

```sh
openclaw skills install "$(openclaw-gym skill --path)"
openclaw skills info openclaw-gym
```

Try asking “Use OpenClaw Gym to run the SQLite demo and explain why the winning index worked.” OpenClaw needs `openclaw-gym` on its `PATH`. Keep the skill out of workspaces you score.

## Run it with OpenClaw

On Linux or macOS, install npm and Docker Compose v2. The first run downloads the package and task image. OpenClaw reads the query and writes the migration. [Harbor](https://github.com/harbor-framework/harbor) grades the file in a container. Use a fresh output directory for each run.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

[Inspect each decision](docs/training.md#collect-and-replay-runs) or [write your own policy](docs/training.md#supply-a-policy).

[Gymnasium](docs/training.md#gymnasium) · [Hugging Face Datasets](docs/training.md#hugging-face-datasets) · [OpenEnv Space](docs/training.md#build-an-openenv-space) · [Prime Intellect](integrations/prime/README.md) · [Examples](examples) · [Releases](https://github.com/vincentkoc/openclaw-gym/releases) · [Contributing](CONTRIBUTING.md)

[MIT license](LICENSE) for Gym, its examples and synthetic data. External benchmarks and dependencies keep their own terms.
