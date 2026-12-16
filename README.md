# OpenClaw Gym

Run reproducible OpenClaw training and evaluation episodes on [Harbor](https://github.com/harbor-framework/harbor) tasks. Python 3.12 or later is required.

## Validate a plan

From the repository root, in a fresh Python environment, run

```sh
python -m pip install .
openclaw-gym validate examples/practice.json
```

The example selects a synthetic counting task with a non-root agent, a read-only workspace root, and a writable output directory. Harbor's packager hashes the instruction, environment and verifier. To verify the OpenClaw tarball as well, run

```sh
npm pack --ignore-scripts openclaw@2026.11.5
openclaw-gym validate examples/practice.json --package openclaw-2026.11.5.tgz
```

The manifest fixes a serial trial order, unique IDs, per-trial budgets, Harbor version, OpenClaw build and model selection. Set `model.resolved` to `null` when the provider snapshot is unknown. Keep credentials out of plans. The reported manifest digest covers normalized inputs, including trial order.

- Use `bundled` for the included practice task. For `local` tasks, pass `--tasks-dir DIR` containing `ORG/NAME/task.toml` and the rest of each task. Use the Harbor package digest and match the task's declared resources. This version targets CPU tasks with one instruction.
- Keep held-out benchmarks in separate `evaluation` plans. Registry tasks use an immutable Harbor package digest. Validation lists their IDs as pending until Harbor resolves them. Validation alone does not run a task or establish the image, provider snapshot, or billing.
- Never adjust a grader to improve a score. Use fresh output directories and keep raw logs private.

For development, install with `python -m pip install --group dev .` using pip 25.1 or newer. Run `ruff format --check .`, `ruff check .`, `ty check`, and `python -m pytest -q`.

## Step a policy

`Episode` is an async, single-consumer interface. A driver runs one attempt, offers each native Responses request through `await decide(request)`, and returns the grader's `Outcome`. A policy supplies a completed Responses object containing the model, output items and any observed usage. The agent executes tool calls between decisions. A trainer can consume the same five fields at reset and after every action.

```python
from openclaw_gym.episode import Episode


async def rollout(plan, driver, policy):
    async with Episode(plan, plan.trials[0], driver) as env:
        observation, reward, terminated, truncated, info = await env.reset()
        while observation is not None:
            action = await policy(observation)
            observation, reward, terminated, truncated, info = await env.step(action)
        return reward, terminated, truncated, info
```

A valid grade terminates the episode, even when the score is zero. A setup failure, interruption, invalid reply, missing score or exhausted budget truncates it with an unknown reward. Any raw grade remains available in `info.rewards`. Reset and context exit wait for the previous driver to clean up. Keep `env.turns` private. These snapshots include the full model inputs and outputs.

The loop reserves the declared input allowance and capped output before yielding each request. Complete usage releases unused tokens. Unknown usage consumes the full reservation. Input is checked against reported usage after a response. Set the input allowance to the maximum the model can accept and enforce provider quotas at the endpoint. `accounting(plan, env.turns)` in `openclaw_gym.accounting` reports coverage and separates observed price estimates from cumulative reservation ceilings. It has no invoice source.

## Check the native bridge

For an isolated, secretless integration check with Node 24 or 26, use the verified package from the validation example in a temporary installation outside the checkout. The commands below assume a fresh directory in `$GYM_PREFIX`.

```sh
npm install --prefix "$GYM_PREFIX" --ignore-scripts --no-audit --no-fund ./openclaw-2026.11.5.tgz
python tests/native_smoke.py "$GYM_PREFIX/node_modules/openclaw"
```

The smoke runs `openclaw agent --local` with a fresh home and state, a read-only workspace root and a scripted Responses policy on loopback. It checks the native read and write events and a different fruit count from the packaged example. OpenClaw exports its session into the private agent directory. The policy sees the whole request body, including any `additional_tools`. The trainer supplies actions, while OpenClaw owns tool execution. The script uses a synthetic input and does not grade a benchmark.
