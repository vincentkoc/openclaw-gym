# Train on OpenClaw decisions

Start with the [in-memory loop](../examples/offline.py) or the [graded practice run](../README.md#run-the-secretless-example). Run the commands below from the repository root. Use trusted tasks on an isolated worker. Keep prompts, actions, session files and exports private. Registry tasks and held-out benchmarks belong in [evaluation plans](evaluation.md).

## Collect two practice episodes

[collect.py](../examples/collect.py) builds an ordered plan, runs two Harbor trials and exports their transitions only after both finish. Supply the practice tarball and a new output path.

```sh
python examples/collect.py --package openclaw-2026.11.5.tgz --output runs/pair
```

Expect `0001.json` and `0002.json` in `runs/pair`, plus `practice-1.jsonl` and `practice-2.jsonl`. Each trace has three decisions. The CLI can also [export a single trace](../README.md#replay-and-export).

### Read a transition

Each `openclaw-gym/transition-v1` row represents one submitted response. It includes the observation, action, next observation, reward, end flags, timing, usage and attempt identity. The last row also carries episode provenance, tool clocks and outcome. Replay frames and rows are independent snapshots. Editing a nested tool argument leaves the trace and other rows unchanged.

- A grade of zero is valid. A truncation has an unknown reward. Check the final outcome and action validity before using a row.
- An interrupted final action can have both a next observation and a truncation. An unanswered observation creates no row. A trace with no submitted actions contributes no rows.
- JSONL and Datasets contain decision-level data. For sampled token IDs, masks and log probabilities, keep the [original Prime renderer trace](../integrations/prime/README.md#train-with-the-prime-renderer).

## Pin local training tasks

Start with the [Python training builder](api.md#choose-a-training-model) or `openclaw-gym init --output training.json`. Set the package, provider, requested model, resolved snapshot, effort and limits for your trainer. Use `null` for an unknown snapshot. Keep credentials out of the file.

Put each trusted single-instruction CPU task at `TASKS_DIR/ORG/NAME`. Match that name in `task.toml`. [local_plan.py](../examples/local_plan.py) replaces the template trials in argument order. It pins each task's Harbor digest and resources, checks the plan and writes a new file.

```sh
python examples/local_plan.py --template training.json --output pinned.json \
  tasks/my-org/first tasks/my-org/second
openclaw-gym validate pinned.json --tasks-dir tasks --package openclaw.tgz
```

For a grader metric other than `reward`, use [`TaskRef.from_local`](api.md#add-a-local-task) with `reward_key=`. Supply the same task root at run time. Choose a [Python policy](api.md#supply-a-policy) or [host gateway](runtime.md#connect-a-host-policy). The bundled policy only knows the fruit-count task.

## Gymnasium

[gymnasium_loop.py](../examples/gymnasium_loop.py) wraps a single episode with `gymnasium.make("openclaw_gym.gymnasium:OpenClaw-v0", episode=episode)`. You can also use `OpenClawEnv(episode)` from `openclaw_gym.gymnasium`.

```sh
python -m pip install '.[gymnasium]'
python examples/gymnasium_loop.py --package openclaw-2026.11.5.tgz --output runs/gym
```

Expect `1.0 graded` and `runs/gym/trace.json`. Give each environment its own episode. Reset and close join the previous driver. Unconfirmed cleanup blocks reuse. Capture a trace before the next reset.

- One step covers one model response. The spaces hold variable-length dictionaries with native context and tool calls. Numeric flattening and vector batching are unavailable. Sampling an action returns a synthetic final message for API checks.
- Seeding controls Gymnasium randomness. The task, OpenClaw and policy can still vary. Deadlines run while the policy samples. Use [async rollout](api.md#step-one-episode) for in-flight cancellation.
- An empty observation marks the end. Gymnasium represents an unknown reward as `0.0` with `info["reward_known"] == False`. The trace retains `None`. Inspect `episode.outcome` if reset raises `gymnasium.error.Error` before the first decision.

## Hugging Face Datasets

Use [dataset.py](../examples/dataset.py) to inspect the two traces above. The script prints only the trial, step, reward and end flags. To save one Dataset locally, use the CLI with a new path.

```sh
python -m pip install '.[huggingface]'
python examples/dataset.py runs/pair/0001.json runs/pair/0002.json
openclaw-gym export runs/pair/0001.json --format huggingface --output runs/pair/dataset
```

```python
from datasets import load_from_disk

rows = load_from_disk("runs/pair/dataset")
assert list(rows["reward"]) == [0.0, 0.0, 1.0]
assert rows[2]["terminated"] and rows[2]["episode"]["outcome"]["reward_valid"]
```

For multiple traces, pass an ordered iterable of `Trace` objects to `as_dataset(traces)` or `save_dataset(traces, path)` from `openclaw_gym.huggingface`. Use a fresh local `Path`. Both functions materialize the batch in memory. Keep batches small. The writer creates an owner-only directory. Nothing goes to the Hub.

`Json` columns preserve varying request, response and tool shapes. Usage and rewards can be null. Only the final transition includes `episode`. The adapter rejects empty batches and any evaluation data before writing.

## Hugging Face OpenEnv

Use a trusted, isolated host. The worker accepts one session at a time on unauthenticated loopback. Any process with port access can see private observations or drive the task. Keep the port private.

```sh
python -m pip install '.[openenv]'
python -m openclaw_gym.openenv examples/practice.json \
  --package openclaw-2026.11.5.tgz --output runs/openenv --port 8000
```

Run the [WebSocket client](../examples/openenv_client.py) in a second shell on the same host.

```sh
python examples/openenv_client.py --port 8000
```

Expect `1.0 graded` and `runs/openenv/<attempt>/trace.json`. Stop the worker with Ctrl-C after the client closes. The client checks the plan digest at reset. Its 1,500-second message timeout covers the 1,200-second practice budget and cleanup.

Each reset starts a fresh attempt for the configured trial. A seed or episode ID cannot change the task or seed the model. The observation contains the full Responses request. Send a completed Responses object. Check `terminated`, `truncated` and `outcome`. Failures retain a null reward, including on reset.

Reset and disconnect close the previous attempt. If a connection drops, check the saved trace and [project cleanup](runtime.md#check-shutdown). Treat an absent trace as an unknown result.

For local Python use, wrap a training episode in `OpenClawEnvironment(episode)` from `openclaw_gym.openenv`. Call `reset()`, then `step(OpenClawAction(response=reply))`, and always `close()`. The server runs these blocking calls on OpenEnv's session executor.

## Prime Intellect Verifiers

Connect the [Verifiers taskset and harness](../integrations/prime/README.md) to the OpenEnv worker from a separate Python environment on the same host. Verifiers and Harbor require different MCP versions. Choose native Responses for rollouts or the Prime renderer for text and function-call training. Join the Verifiers model calls to the Harbor grade using the worker attempt ID.
