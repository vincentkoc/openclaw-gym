# OpenClaw Gym

OpenClaw Gym is a Python environment for reinforcement learning with [OpenClaw](https://github.com/openclaw/openclaw). Your policy chooses the next tool call. A grader checks what the agent actually changed.

**Your inbox has 50,000 messages and room for one index.** How would you fetch the 20 newest unread messages in a mailbox? An index that works well for a sender search can earn zero here.

## Try it without Docker

From the repository root, use Python 3.12 or newer. No model or API key needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

The [trainer](src/openclaw_gym/examples/sqlite.py) tries five indexes on two kinds of searches. After 20 episodes, it keeps the index with the highest average reward for each search. The agent then reads [the query](src/openclaw_gym/examples/inbox/environment/query.sql) and writes a migration for a fresh inbox.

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

Gym simulates the file tools. [SQLite runs the query](src/openclaw_gym/examples/inbox/environment/workload.py) before and after indexing. The reward is the fraction of query steps saved if the same 20 rows come back in order. Counts vary by SQLite version and exclude index creation.

## Try the wrong index

Give the mailbox search the sender's index, then try the date alone and the learned choice.

```python
import asyncio
from openclaw_gym.examples import sqlite

best = sqlite.winners(asyncio.run(sqlite.train()))
for index in (best["sender"], "received_at", best["mailbox"]):
    env = sqlite.episode("mailbox")
    agent = sqlite.policy({"mailbox": index})
    result = asyncio.run(env.rollout(agent))
    print(f"{index:<25} {result.reward:.4f}")
```

```text
sender_id, received_at    0.0000
received_at               0.9419
mailbox_id, received_at   0.9977
```

The last index lets SQLite scan a single mailbox, newest first, and stop after 20 matches.

## Run it with OpenClaw

With npm and Docker Compose v2 on Linux or macOS, let OpenClaw perform the read and write. [Harbor](https://github.com/harbor-framework/harbor) grades the file in a container. Use a fresh output directory.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

Keep traces private. [Inspect each decision](docs/training.md#collect-and-replay-runs) or [write your own policy](docs/training.md#supply-a-policy). Use [benchmark runs](docs/evaluation.md) for evaluation only.

[Gymnasium](docs/training.md#gymnasium) · [Hugging Face](docs/training.md#hugging-face-datasets) · [Prime Intellect](integrations/prime/README.md) · [Examples](examples) · [Contributing](CONTRIBUTING.md)
