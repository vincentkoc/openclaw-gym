---
title: OpenClaw fruit count
emoji: 🍐
colorFrom: green
colorTo: yellow
sdk: docker
license: mit
app_port: 8000
tags:
  - openenv
  - agent-environment
  - reinforcement-learning
---

# Count pears with OpenClaw

This OpenEnv practice environment gives you three actions. Read the fruit list, submit your count, then finish to run the original grader. A correct answer earns 1 and an incorrect answer earns 0. A truncated run has no grade.

## Run locally

Use Python 3.12 and Docker. The build installs the versions in `requirements.txt`, checks the OpenClaw package against the SHA-256 in `openclaw_gym/practice.json` and runs its postinstall offline. Episodes need no API key. Each has a 150-second deadline, including grading.

```sh
python -m pip install openenv==1.0.0
docker build -t openclaw-practice .
docker run --rm --init --cpus 2 --memory 4g -p 127.0.0.1:8000:8000 openclaw-practice
```

From another terminal, run `python client.py`. Expect `reward 1.0`. To play an existing public Space, use `python client.py --space OWNER/SPACE`. This connects to the hosted worker over a secure WebSocket.

## Write a policy

Use one WebSocket session per episode. Send these actions to `client.step` after `client.reset()`.

| Action | Result |
| --- | --- |
| `{"operation": "read"}` | The OpenClaw read tool returns the fruit list in `observation["result"]`. |
| `{"operation": "write", "count": n}` | OpenClaw writes the nonnegative integer `n` and a newline. |
| `{"operation": "finish"}` | OpenClaw exports the session. The grader checks the exact answer. |

Use `observation["next_operation"]` to choose the next action. Only `read` returns a non-null `result`. See [client.py](client.py) for an example. Use the `/docs` endpoint for the API schema.

The image runs as a non-root user with a read-only workspace root. It accepts one session at a time. Each reset starts a fresh OpenClaw process. Closing a session clears its private files. The server chooses both file paths. It accepts no arbitrary commands, provider requests, task uploads or evaluation plans.

This single-container exercise uses the training bridge from OpenClaw Gym. Use the Harbor dataset for separate task containers, full Responses actions and durable traces.
