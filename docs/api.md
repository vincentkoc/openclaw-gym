# Python API

Use `import openclaw_gym as gym`. The base install includes the plan, runner, policy and trace APIs. Optional integrations have their own [training guide](training.md).

## Prepare a plan offline

```python
import asyncio
import openclaw_gym as gym

plan = gym.Manifest.practice()
print(asyncio.run(gym.validate(plan)))
plan.save("practice.json", indent=2)
assert gym.Manifest.load("practice.json").digest == plan.digest
```

This checks the installed Harbor version and bundled task. It needs no Docker daemon, model or OpenClaw tarball. Use a new filename. In a notebook, use `await gym.validate(plan)` directly.

| Call | Result |
| --- | --- |
| `Manifest.load(path)` | Parse a strict JSON manifest. The digest covers the normalized fields and trial order. |
| `plan.trial()` | Select the only trial. For multiple trials, use `plan.trial("trial-id")`. |
| `plan.with_trials(first, second)` | Create another plan and check IDs, split and resource constraints again. |
| `TaskRef.from_local(path, reward_key="reward")` | Read a trusted Harbor task. Pin its name, package digest and declared resources. |
| `await gym.validate(plan, package=..., tasks_dir=..., exporter_package=...)` | Check local files. Set `resolve_tasks=True` to fetch and rehash registry tasks. |

Check `package_checked`, `pending_registry_tasks` and, for a frozen profile, `exporter_checked` before a run. Validation cannot establish the image, actual provider snapshot, resource enforcement or bill.

### Choose a training model

Start a training plan without editing JSON. This example keeps the fruit-count task, package and limits. Replace the sample limits with the actual budget before connecting a policy.

```python
import openclaw_gym as gym

sample = gym.Manifest.practice()
plan = gym.Manifest.training(
    trials=sample.trials,
    openclaw=sample.openclaw,
    limits=sample.limits,
    model=gym.Model(
        provider="local",
        requested="my-model",
        resolved=None,
        thinking="off",
        service_tier=None,
    ),
)
plan.save("training.json", indent=2)
```

Use `gym.Package` for a different pinned OpenClaw build and `gym.Limits` for request, token and time budgets. Pass `usd_per_million=gym.Prices(...)` when you know all three rates. The builder sets the split to `train` and rejects registry tasks. Use [the frozen evaluation builder](evaluation.md#frozen-terminal-bench-profile) for Terminal-Bench.

### Add a local task

Use a trusted training plan with your model, limits and package. Store the task under `TASKS_DIR/ORG/NAME`. Keep the agent instruction, environment and verifier together. Harbor computes the digest from those files.

```python
from pathlib import Path
import openclaw_gym as gym

template = gym.Manifest.load("training.json")
task = gym.TaskRef.from_local("tasks/my-org/my-task")
plan = template.with_trials(gym.TrialSpec(id="first", task=task))
plan.check_inputs(Path("tasks"))
```

Gym supports single-instruction CPU tasks. Pass the same task root to validation, `gym.make` and `gym.run`. Never use held-out tasks as training inputs. Keep registry tasks in [evaluation plans](evaluation.md).

## Run an entire plan

Use a trusted Docker worker with Compose v2. Supply the [practice package](../README.md#run-the-secretless-example) and a fresh directory.

```python
import asyncio
import openclaw_gym as gym

result = asyncio.run(
    gym.run(
        gym.Manifest.practice(),
        package="openclaw-2026.11.5.tgz",
        output="runs/python",
    )
)
for trace in result.traces():
    print(trace.trial_id, trace.final.reward, trace.outcome.status)
if not result.ok:
    raise SystemExit("Check private traces and Harbor cleanup before continuing.")
```

`gym.run` starts trials serially in manifest order. It saves one numbered trace per attempt. `RunResult.trace_paths` lists those paths. Each call to `result.traces()` reads them one at a time. A grade of zero counts as a completed trial. Any truncation or uncertain cleanup sets `ok` to false.

The runner stops on uncertain cleanup, a failed policy or a truncated custom or gateway trial. Only the built-in practice policy can continue after other truncations. Cancellation joins the driver and saves the available outcome before propagating. The Python runner leaves process streams and signal handlers with the caller. Keep worker logs private.

### Supply a policy

The built-in `gym.practice` handles only the fruit-count fixture. Pass `policy=` for other plans. A policy receives one native Responses request and returns a completed Responses dictionary. A synchronous function must return immediately. Use an async function for I/O so Gym can cancel it at the agent deadline.

For a gateway, pass a `gym.ResponsesPolicy(endpoint, token)` object directly. Gym uses the object to enable receipt checks and incremental transport. A wrapper function loses that identity. For multiple trials, supply a mapping from each trial ID to its own policy. The runner checks the keys before starting Harbor.

The Python API accepts explicit host tokens. Only the CLI reads the numbered token variables. Keep credentials out of plans, agent environments and traces. Follow the [gateway and budgeting rules](runtime.md#connect-a-host-policy).

## Step one episode

`gym.make` binds the same plan and trial to an `Episode` and a Harbor driver. It starts no trial until `reset()` or `rollout()`. With multiple trials, pass `trial_id=`. Use one consumer per episode.

```python
import asyncio
import openclaw_gym as gym


async def step_through_practice():
    env = gym.make(
        gym.Manifest.practice(),
        package="openclaw-2026.11.5.tgz",
        output="runs/steps",
    )
    async with env:
        frame = await env.reset()
        while frame.observation is not None:
            frame = await env.step(gym.practice(frame.observation))
    trace = await asyncio.to_thread(gym.Trace.capture, env)
    await asyncio.to_thread(trace.save, "runs/steps/trace.json")
    print(frame.reward, trace.outcome.status)


asyncio.run(step_through_practice())
```

For automatic sampling, use `await env.rollout(policy)`. Incremental evaluation requires a direct Responses gateway rollout. A custom driver can still use `Episode(plan, spec, driver)` to implement its own decision loop.

Each `Frame` keeps the five original tuple fields. `frame.done` combines the two end flags.

| State | Observation | Reward | Flags |
| --- | --- | --- | --- |
| Waiting for a response | Native request | `0.0` | Both false |
| Graded after a decision | `None` | Selected grade, including zero | `terminated` |
| Failed or interrupted | `None` | `None` | `truncated` |

The final `frame.info` holds the outcome and any raw rewards. Exiting the context waits for teardown. Capture the trace before another reset. A reset refuses to replace an attempt with unconfirmed cleanup. Check the exact worker projects before continuing.

## Replay and export

```python
import openclaw_gym as gym

trace = gym.Trace.load("runs/python/0001.json")
print(trace.summary())
print(trace.final.reward, trace.final.truncated)
```

- `trace.final` returns the last frame without copying earlier observations.
- `trace.replay()` yields one frame per request and the final frame. Replay uses the original outcome offline.
- `trace.summary()` omits prompts, actions, model names, error details and raw tool content. Use non-sensitive trial IDs.
- `trace.transitions()` yields independent training rows. `trace.export(path)` writes them to a new private JSONL file. Both reject evaluation.

`Trace.capture` requires a matching Harbor driver. Direct driver users can inspect `driver.result`, `driver.private` and `driver.runtimes` after shutdown. A manifest digest identifies inputs. It cannot authenticate a result. Keep full traces, native events and training exports private.
