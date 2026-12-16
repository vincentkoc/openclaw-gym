# Train on OpenClaw decisions

Use a trusted training plan, an isolated Docker worker and the verified package from the [practice example](../README.md#run-the-secretless-example). Keep prompts, actions, session files and exports private. Registry tasks and held-out evaluation plans stay on the [evaluation path](evaluation.md).

## Gymnasium

Install with `python -m pip install '.[gymnasium]'`. This example runs an entire Harbor trial from the repository root. Replace `practice(request)` with a policy that returns a completed Responses object.

```python
from pathlib import Path

import gymnasium as gym

from openclaw_gym.episode import Episode
from openclaw_gym.harbor import HarborDriver
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import practice
from openclaw_gym.trace import Trace

plan = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
spec = plan.trials[0]
driver = HarborDriver(plan, spec, Path("openclaw-2026.11.5.tgz"), Path("runs/gym"))
episode = Episode(plan, spec, driver)
with gym.make("openclaw_gym.gymnasium:OpenClaw-v0", episode=episode) as env:
    request, info = env.reset(seed=42)
    while True:
        request, reward, terminated, truncated, info = env.step(practice(request))
        if terminated or truncated:
            break
    print(reward if info["reward_known"] else None, info["outcome"]["status"])
trace = Trace.capture(episode)
trace.save(driver.private / "trace.json")
```

Expect `1.0 graded`. The environment also accepts direct construction via `OpenClawEnv(episode)` from `openclaw_gym.gymnasium`. Use a fresh episode and driver per environment. Each reset cancels and joins the previous driver before opening another trial. An unconfirmed Harbor cleanup raises and blocks reuse. Capture a trace before resetting to keep the previous attempt. Closing the context joins any pending work.

- Each step covers one model response. The custom spaces hold variable-length dictionaries, including tool calls and native context. They do not support numeric flattening or vector batching. Sampling an action returns a synthetic final message for API checks. Seeding controls Gymnasium randomness. Harbor, OpenClaw and the policy can be nondeterministic.
- An empty observation marks the end. A grade of zero is a valid termination. Gymnasium needs a numeric reward, so a truncation uses `0.0` with `info["reward_known"] == False`. Filter these transitions. The episode and trace retain the unknown reward.
- A failure before the first decision raises `gymnasium.error.Error` on reset. Inspect `episode.outcome`. Episode deadlines keep running while the policy computes. Use the async rollout API for cancellation of an in-flight policy call.

## Hugging Face Datasets

Install with `python -m pip install '.[huggingface]'`. After the [practice run](../README.md#run-the-secretless-example), create a local dataset in a new directory and reopen it offline.

```sh
openclaw-gym export runs/demo/0001.json --format huggingface --output runs/demo/dataset
```

```python
from datasets import load_from_disk

rows = load_from_disk("runs/demo/dataset")
assert list(rows["reward"]) == [0.0, 0.0, 1.0]
assert rows[2]["terminated"] and rows[2]["episode"]["outcome"]["reward_valid"]
```

For several traces, use `as_dataset(traces)` or `save_dataset(traces, path)` from `openclaw_gym.huggingface`. Pass an ordered iterable of `Trace` objects and a fresh local `Path`. Both functions materialize the batch in memory. Keep larger collections in bounded batches. The CLI and Python writer create an owner-only directory. Nothing is pushed to the Hub.

Each row is a [training transition](../README.md#replay-and-export). Hugging Face's `Json` columns preserve different native request, response and tool shapes. `episode` is null until the final transition. Usage and rewards remain nullable. Check `truncated` and the final outcome before training. A trace with no submitted decisions contributes no rows. Empty batches and any batch containing evaluation data are rejected before writing.

## Hugging Face OpenEnv

Install with `python -m pip install '.[openenv]'`. Start one worker on a **trusted, isolated** host. The worker binds to loopback and has no authentication. Any process with access to this port can see private observations or drive the task. Do not expose the port or use a shared untrusted host.

```sh
python -m openclaw_gym.openenv examples/practice.json \
  --package openclaw-2026.11.5.tgz --output runs/openenv --port 8000
```

Use a persistent WebSocket session through OpenEnv's client from a second process on the same host. The message timeout must allow for Harbor setup and grading. The following example uses the bundled plan's 1,200-second episode budget plus cleanup time.

```python
from pathlib import Path

from openenv import GenericEnvClient

from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import practice

plan = Manifest.model_validate_json(Path("examples/practice.json").read_bytes())
with GenericEnvClient(
    base_url="http://127.0.0.1:8000", message_timeout_s=1500
) as client:
    result = client.reset(manifest=plan.digest)
    while not result.done:
        response = practice(result.observation["request"])
        result = client.step({"response": response})
    print(result.reward, result.observation["outcome"]["status"])
```

Expect `1.0 graded` and a private `runs/openenv/<attempt>/trace.json`. Stop the worker with Ctrl-C after closing the client. Each reset starts a new Harbor attempt for the configured trial. The optional `manifest` argument checks the normalized plan digest before launch. A seed or client episode ID does not select a task or seed a model.

The worker returns the full Responses request and accepts a completed Responses object. Check `terminated`, `truncated` and `outcome` in the observation. OpenEnv retains a null reward for a failed attempt, including a failure on reset. Reset and disconnect close the previous attempt. If a connection is lost, verify the saved trace and the exact project cleanup before another attempt. Treat an absent trace as an unknown result.

For local Python use, wrap a training episode in `OpenClawEnvironment(episode)` from `openclaw_gym.openenv`. Call `reset()`, then `step(OpenClawAction(response=reply))`, and always `close()`. The server uses OpenEnv's session executor for these blocking calls.

## Prime Intellect Verifiers

Run one training plan through the [Verifiers taskset and harness](../integrations/prime/README.md) from a separate Python environment on the same host. The plugin uses the OpenEnv worker above. Choose the native Responses client for rollouts or [the Prime renderer](../integrations/prime/README.md#train-with-the-prime-renderer) for sampled tokens and log probabilities on text and function-call tasks. Verifiers records the policy calls and the original Harbor reward. Use the attempt in the worker metadata to join both traces.
