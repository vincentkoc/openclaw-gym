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

## Run a Harbor trial

Install Docker with Compose v2. The first run needs access to the task image and npm registry. Only run trusted tasks on a suitable isolated worker. Harbor owns the task, environments, artifact transfer, grader and teardown. Run the following check from the repository root with the verified tarball.

```sh
python tests/harbor_smoke.py openclaw-2026.11.5.tgz --controls
```

The controls run serially. The first policy writes the correct answer. The second writes the wrong answer to the same grader. The last stops at the first decision. The checks require real image IDs and removal of the trial containers. Omit `--controls` for just the positive run.

For the Python API, pass `HarborDriver(plan, spec, package, output, tasks_dir=None)` from `openclaw_gym.harbor` to `Episode` with the same plan and trial spec. Use `pathlib.Path` for paths. On exit, `driver.result` holds the Harbor trial result when available. Each reset creates a unique private directory under `output` for Harbor logs and native events. `driver.runtimes` records the agent environment and any separate verifier with their declared resources, running main container image IDs and container cleanup results. Harbor Docker does not enforce the declared storage limit. Account for disk capacity on the worker.

The adapter uses Node 24 or 26 from the image when available and Harbor's Node installation path otherwise. It stages the checked package and trainer replies outside the task workspace under the effective agent UID. The loopback endpoint only speaks Responses. Provider selection and credentials belong to the host policy. User-supplied tasks may have their own network or installation requirements.

## Inspect native timing

Use `openclaw_gym.timing.read_events(path)` on the private `events.jsonl` from one native session. Its `summary(env.turns)` compares the ordered response IDs against the trainer exchange and reports missing, malformed and duplicate tool evidence. The parser uses runtime events for tool clocks and transcript messages for response IDs.

Each tool preserves its own start and return. A background exec also records the first matching terminal process poll with an exit code or signal in the same trace, session and run. A missing or ambiguous match leaves `settled_at` unknown. The poll bounds completion from above. Nested intervals can overlap, so adding them would overstate elapsed time. A grade alone establishes neither complete timing nor usage coverage.

## Replay and export

After exiting `async with Episode(...)` and before resetting, call `Trace.capture(env)` from `openclaw_gym.trace`, then `trace.save(driver.private / "trace.json")`. The private trace contains the manifest, trial identity, Harbor timings and runtime evidence, full decisions, native tool clocks when available, and the original outcome. Recording is synchronous. In an async trainer use `await asyncio.to_thread(Trace.capture, env)`.

`Trace.load(path)` checks manifest identity, decision order, budgets and timing. `trace.replay()` iterates the observations and final frame offline. It uses the recorded grade. It never invokes OpenClaw, a model, Docker or a verifier. `trace.summary()` omits prompts, actions, model names, error details and raw tool content. Use non-sensitive trial IDs.

For training plans, iterate `trace.transitions()` or call `trace.export(path)` for private JSONL. Each `openclaw-gym/transition-v1` row contains the observation, submitted Responses action, next observation, reward, termination flags, timing, usage and attempt identity. The last row carries episode provenance, tool clocks and outcome. When a policy is interrupted, the last submitted action can have both a next observation and a truncation with unknown reward. An unanswered observation never creates an action. An episode with no submitted actions has no rows. Filter truncated or invalid actions according to your learner's needs. Evaluation export is disabled.

Trace and export files require fresh paths and are created with owner-only access. Keep them, task outputs and Harbor logs private. A trace is a local record of a trusted run. Its manifest digest does not authenticate the results.
