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
