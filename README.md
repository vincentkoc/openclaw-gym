![A lobster navigating a wooden maze toward a pear, seen from above](docs/openclaw-gym.jpg)

# OpenClaw Gym

Train [OpenClaw](https://github.com/openclaw/openclaw) agents in Python and score what they change.

[![Python 3.12+](docs/badges/python.svg)](pyproject.toml) [![Harbor 0.27.0](docs/badges/harbor.svg)](pyproject.toml) [![Sponsor Vincent on GitHub](docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

**English** · [简体中文](docs/i18n/README.zh-CN.md) · [日本語](docs/i18n/README.ja.md) · [한국어](docs/i18n/README.ko.md) · [Español](docs/i18n/README.es.md) · [Français](docs/i18n/README.fr.md) · [Deutsch](docs/i18n/README.de.md) · [Русский](docs/i18n/README.ru.md)

OpenClaw Gym is a reinforcement learning environment for agents that use tools. Each attempt at a task is an episode. At each step, your policy decides what to do next based on the task and the results of previous tool calls. When the agent finishes, a grader checks what changed in the workspace and returns a reward.

You can start with a Python function and simulated tools, then run the same policy with OpenClaw in a container. Inspect the saved trace to see which files the agent read, what it wrote, and how the grader scored the result.

## Try it without Docker

Run these commands from the repository root with Python 3.12 or later. You don’t need a model or an API key.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

The [OpenClaw skill](src/openclaw_gym/skills/openclaw-gym/SKILL.md) ships with Gym. Preview it with `openclaw-gym skill`. To install it in your trainer’s workspace, run these commands with the virtual environment active.

```sh
openclaw skills install "$(openclaw-gym skill --path)"
openclaw skills info openclaw-gym
```

Try asking “Use OpenClaw Gym to run the SQLite demo and explain why the winning index worked.” OpenClaw needs `openclaw-gym` on its `PATH`. Keep the skill out of workspaces you score.

## Example: choosing a SQLite index

**50,000 messages. One index.** Which index would you add to fetch the 20 newest unread messages in a mailbox? The best index for a sender search can score zero here.

The [trainer](src/openclaw_gym/examples/sqlite.py) tries five indexes for two kinds of searches: by mailbox and by sender. After 20 episodes, it keeps the index with the highest average reward for each search. The agent then reads [the query](src/openclaw_gym/examples/inbox/environment/query.sql) and writes a migration for a fresh inbox.

```text
read query.sql
  SELECT id, subject
  FROM messages
  WHERE mailbox_id = ? AND unread = 1
  ORDER BY received_at DESC
  LIMIT 20;
write out/index.sql
  CREATE INDEX lookup ON messages(mailbox_id, received_at);
157,139 -> 361 SQLite VM steps
20 rows unchanged, reward 0.9977
```

Gym simulates file access, but [SQLite runs the query](src/openclaw_gym/examples/inbox/environment/workload.py) before and after indexing. The reward is the fraction of query steps saved, provided the same 20 rows come back in the same order. Step counts vary by SQLite version and exclude index creation.

## Run it with OpenClaw

On Linux or macOS, install npm and Docker Compose v2. The first run downloads the package and task image. OpenClaw reads the query and writes the migration. [Harbor](https://github.com/harbor-framework/harbor) grades the file in a container. Use a fresh output directory for each run.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**Keep traces private.** [Inspect each decision](docs/training.md#collect-and-replay-runs) or [write your own policy](docs/training.md#supply-a-policy). Use [public ShellBench tasks](docs/evaluation.md#try-a-public-shellbench-task) and [other benchmarks](docs/evaluation.md) only for evaluation, never for training.

[Gymnasium](docs/training.md#gymnasium) · [Hugging Face Datasets](docs/training.md#hugging-face-datasets) · [OpenEnv Space](docs/training.md#build-an-openenv-space) · [Prime Intellect](integrations/prime/README.md) · [Examples](examples) · [Contributing](CONTRIBUTING.md)

[MIT license](LICENSE) for Gym, its examples and synthetic data. External benchmarks and dependencies keep their own terms.
