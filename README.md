# OpenClaw Gym

Run reproducible OpenClaw training and evaluation episodes on [Harbor](https://github.com/harbor-framework/harbor) tasks. Python 3.12 or later is required.

Use `from openclaw_gym import Manifest` and `Manifest.practice()` in Python. Use `openclaw-gym init` to write the bundled practice plan in a new directory. Check it with `openclaw-gym validate practice.json` before you start Docker.

## Run the secretless example

Use Python 3.12+, npm, and Docker with Compose v2 on Linux or macOS. Start in the repository root with a fresh Python environment and a new output path. The fixture needs no model credentials. The first run downloads the base image and installs OpenClaw dependencies inside the task. The practice task uses Harbor's 600-second default for environment startup. The agent has 120 seconds and the verifier has 30 seconds. The whole episode is limited to 1,200 seconds.

```sh
python -m pip install .
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym validate examples/practice.json --package openclaw-2026.11.5.tgz
openclaw-gym run examples/practice.json --package openclaw-2026.11.5.tgz --output runs/demo
openclaw-gym replay runs/demo/0001.json
openclaw-gym export runs/demo/0001.json --output runs/demo/rows.jsonl
```

The example counts fruit using a non-root agent, a read-only workspace root and a writable output directory. Expect three decisions, a grade of 1, four replay frames including the final result, and three JSONL training rows. The scripted policy reports no token usage. Replay and export work offline.

Each trial prints one JSON summary and writes a numbered private trace in manifest order. An ordinary grade of zero exits successfully. Truncation or unconfirmed cleanup exits 1. Check the trace, `runner.log` and the matching attempt directory. Cleanup uncertainty stops the plan. Input errors exit 2. Ctrl-C or SIGTERM requests teardown and saves the available episode before exit. Use a fresh output directory on each invocation.

## Pin a plan

Harbor's packager hashes the instruction, environment and verifier. The manifest fixes a serial trial order, unique IDs, per-trial budgets, Harbor version, OpenClaw build and model selection. Set `model.resolved` to `null` when the provider snapshot is unknown. Keep credentials out of plans. The reported manifest digest covers normalized inputs, including trial order.

- Use `bundled` for the included practice task. For `local` tasks, pass `--tasks-dir DIR` containing `ORG/NAME/task.toml` and the rest of each task. Use the Harbor package digest and match the task's declared resources. This version targets CPU tasks with one instruction.
- Keep held-out benchmarks in separate `evaluation` plans. Registry tasks use an immutable Harbor package digest. Validation lists their IDs as pending. Add `--resolve-tasks` to fetch and rehash the pinned packages before starting a trial. See [Check a matched evaluation](docs/evaluation.md). Validation alone does not run a task or establish the image, provider snapshot, or billing.
- The optional [Terminal-Bench profiles](docs/evaluation.md#frozen-terminal-bench-profile) use native workspace setup, default model limits, Harbor's web tool denial and a pinned family exporter. The historical mode fixes both phases at 2 CPUs and 4,096 MiB; the task-native mode preserves each phase's declared resources. Set `evaluation.transport` to `incremental-sse` to relay raw events as they arrive. Both transports remain **non-comparable** pending independent runtime checks.
- Never adjust a grader to improve a score. Use fresh output directories and keep raw logs private.

For development, install with `python -m pip install --group dev '.[gymnasium,huggingface,openenv]'` using pip 25.1 or newer. Run `ruff format --check .`, `ruff check .`, `ty check src tests`, and `python -m pytest -q`.

## Step a policy

See [Train on OpenClaw decisions](docs/training.md) for Gymnasium, local Hugging Face Datasets and an OpenEnv WebSocket worker. Connect [Prime Intellect Verifiers](integrations/prime/README.md) from a separate client environment.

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

A valid grade after a completed decision terminates the episode, even when the score is zero. A setup failure, interruption, missing decision, invalid reply, missing score or exhausted budget truncates it with an unknown reward. Any raw grade remains available in `info.rewards`.

Reset and context exit wait for Harbor shutdown. If any project has unconfirmed cleanup, reset raises before replacing the previous attempt. Capture its trace and reconcile the exact projects on the worker before starting a fresh run. Keep `env.turns` private. These snapshots include the full model inputs and outputs.

The loop reserves the declared input allowance and capped output before yielding each request. Complete usage releases unused tokens. Unknown usage consumes the full reservation. Input is checked against reported usage after a response. Set the input allowance to the maximum the model can accept and enforce provider quotas at the endpoint.

`accounting(plan, env.turns)` in `openclaw_gym.accounting` reports `charged_tokens` against the local token budget. It adds valid input and output counts to the full reservations still held. `reserved_tokens` sums all original reservations, including released amounts. Cached input and reasoning output already count toward their respective totals. Missing cache counts leave the price estimate unknown. The gym has no invoice source.

## Connect a host policy

For an async Python policy, call `frame = await env.rollout(policy)` instead of driving the loop by hand. It cancels an in-flight sample when the agent deadline expires. A policy failure truncates the episode and leaves the outstanding decision unanswered.

For a Responses gateway, set the actual provider and requested model in a new manifest. Use the resolved snapshot when known. Set the input allowance to the gateway's maximum reservation and check its per-trial and campaign caps before starting.

```sh
openclaw-gym run plan.json --package openclaw.tgz --output runs/attempt \
  --gateway http://127.0.0.1:8765/v1/responses
```

Use HTTPS or numeric loopback HTTP with `/responses` or `/v1/responses`. For authenticated gateways, supply trial-scoped bearer tokens to the host process as `OPENCLAW_GYM_TOKEN_1`, `OPENCLAW_GYM_TOKEN_2`, etc., in manifest order. An unset variable means no authorization header. The CLI removes those variables before starting Harbor. It does not use ambient provider credentials, follow redirects or retry requests.

Set `model.thinking` to the supported effort for the selected model. By default, the adapter declares a reasoning-capable model for levels other than `off`. The frozen evaluation profile leaves model capabilities to OpenClaw. A different effort on the native request stops the episode before the policy sees it. An omitted effort or `none` means `off`.

The policy forwards the complete native body, including inline tool definitions, with `store: false` and the plan's output cap and service tier. By default it accepts JSON or an event stream with one terminal response. Incremental evaluation requires SSE. Both modes check SSE identity, completion and trailer through EOF. The host limits each event to 8 MiB and applies the same limit to the combined completion and trailer.

Each completed gateway response must identify the model, actual tier, input and output counts and a unique response ID within the episode. If supplied, cached input and reasoning output cannot exceed their respective totals. A conflicting or reused receipt leaves the affected turn unanswered and stops the plan. The gateway owns upstream billing and must withhold completion until it settles the request.

A gateway plan stops at the first truncation, including transport errors and timeouts. Reconcile the gateway ledger before starting a new plan. The summary reports unresolved reservations in `held_requests`, `held_tokens` and `held_reservation_usd`. They are included in the cumulative reservation figures. Missing usage also holds the full allowance for offline policies, even when no provider was involved.

## Check the native bridge

To check the frozen evaluation profile through real Harbor, Compose, OpenClaw and the family exporter, use the [native evaluation fixture](docs/evaluation.md#run-the-native-evaluation-fixture). It runs two serial trials with a local Responses server and requires the original tarballs.

For an isolated, secretless integration check with Node 24 or 26, use the verified package from the validation example in a temporary installation outside the checkout. The commands below assume a fresh directory in `$GYM_PREFIX`.

```sh
npm install --prefix "$GYM_PREFIX" --ignore-scripts --no-audit --no-fund ./openclaw-2026.11.5.tgz
python tests/native_smoke.py "$GYM_PREFIX/node_modules/openclaw"
```

The smoke runs `openclaw agent --local` with a fresh home and state, a read-only workspace root and a scripted Responses policy on loopback. It checks medium effort on all three requests, replay of synthetic opaque reasoning items, native read and write events and a different fruit count from the packaged example. OpenClaw exports its session into the private agent directory. The policy sees the whole request body, including any `additional_tools`. The trainer supplies actions, while OpenClaw owns tool execution. The script uses a synthetic input and does not grade a benchmark.

## Run a Harbor trial

Install Docker with Compose v2. The first run needs access to the task image and npm registry. Only run trusted tasks on a suitable isolated worker. Harbor owns the task, environments, artifact transfer, grader and teardown. Run the following check from the repository root with the verified tarball.

```sh
python tests/harbor_smoke.py openclaw-2026.11.5.tgz --controls
```

The controls run serially. The first policy writes the correct answer. The second writes the wrong answer to the same grader. The last stops at the first decision. The checks require real image and container IDs and a clean project after each trial. Omit `--controls` for just the positive run.

For the Python API, pass `HarborDriver(plan, spec, package, output, tasks_dir=None)` from `openclaw_gym.harbor` to `Episode` with the same plan and trial spec. Use `pathlib.Path` for paths. On exit, `driver.result` holds the Harbor trial result when available. Each reset creates a unique private directory under `output` for Harbor logs and native events. `driver.runtimes` records the agent environment and any separate verifier with their configured resources after Harbor overrides, running main container IDs, image IDs and cleanup results. After Harbor stops an environment the gym queries containers, networks and volumes with its exact Compose project label. Only an empty result from all three sets `project_removed` to true. Incomplete, failed or unavailable inspection stops the CLI before the next trial. Harbor Docker does not enforce the declared storage limit. Account for disk capacity on the worker.

The adapter uses Node 24 or 26 from the image when available. Set the optional top-level manifest field `node_version` to an exact version such as `24.22.3` for matched evaluations. An absent or mismatched image runtime uses Harbor's nvm installer, which needs network access and a writable agent home. Setup checks the selected Node and npm versions. The bridge checks the Node pin again before starting OpenClaw. Both observed versions are recorded in the private agent metadata.

The adapter stages the checked package, job and trainer replies outside the task workspace with mode `0600` and the effective numeric UID and GID. This includes an image `USER` inherited without a task user override. The bridge checks the job, generated config and replies as the agent. The private runtime record includes the observed job ownership and mode. The loopback endpoint only speaks Responses. Provider selection and credentials belong to the host policy. User-supplied tasks may have their own network or installation requirements.

When the native exchange completes, Harbor's `agent_result` includes `n_input_tokens` (including cached input), `n_cache_tokens` and `n_output_tokens` for each dimension with complete coverage. The adapter leaves `cost_usd` unset. The gym trace keeps the per-decision counts and separate price estimates.

### Interrupt a stalled policy

Use the following controls to check a real agent deadline or a supervisor sending SIGTERM to the gym. The loopback trainer deliberately leaves the first request unanswered. Each check requires the client to disconnect, the full reservation to remain held, the exact project to be gone and the second trial to stay unstarted.

```sh
python tests/timeout_smoke.py openclaw-2026.11.5.tgz
python tests/timeout_smoke.py openclaw-2026.11.5.tgz --interrupt
```

Give the CLI time to complete teardown. The episode deadline requests cancellation, so elapsed time can exceed it. If the worker is lost or force-stopped, reconcile the exact projects and gateway ledger independently before continuing. An absent trace cannot establish cleanup.

### Separate verifiers and private file modes

Harbor 0.27.0 stages artifact directories using the host umask. A worker with `umask 077` can turn a directory that a non-root verifier should traverse into an owner-only directory. To preserve directory access, set the top-level manifest field `"artifact_transfer": "safe-directory-modes-v1"`. Omit it for Harbor's default behavior. The choice is part of the manifest digest.

The opt-in applies the source directory modes masked with `0755` to this trial's filtered upload copy, then restores owner access for cleanup. It leaves files, symlinks, source artifacts and test scripts alone. Harbor still owns filtering, transfer and grading.

Run the loopback gateway smoke with an isolated copy of the practice task and a separate non-root verifier. Its trainer supplies simulated usage. It runs the same grading script and expects a score of 1 and two cleaned projects.

```sh
(umask 077 && python tests/gateway_smoke.py openclaw-2026.11.5.tgz)
```

## Inspect native timing

Use `openclaw_gym.timing.read_events(path)` on the private `events.jsonl` from one native session. Its `summary(env.turns)` compares the ordered response IDs against the trainer exchange and reports failed tools separately from missing, malformed and duplicate evidence. The parser uses runtime events for tool clocks and transcript messages for response IDs.

Each tool preserves its own start and return. For a background exec, the earliest matching terminal poll in the same trace, session and run bounds completion from above. Duplicate launch or poll identities cannot establish that bound. Missing evidence or conflicting exit codes or signals leave `settled_at` unknown. Nested intervals can overlap, so adding them would overstate elapsed time.

A successful poll can report a failed command. `failed_tools` counts unsuccessful tool results. `failed_processes` counts background commands with a confirmed nonzero exit or signal, once per launch. `pending_processes` counts launches without a confirmed completion. A grade alone establishes neither complete timing nor usage coverage.

## Replay and export

After exiting `async with Episode(...)` and before resetting, call `Trace.capture(env)` from `openclaw_gym.trace`, then `trace.save(driver.private / "trace.json")`. The private trace contains the manifest, trial identity, Harbor timings and runtime evidence, full decisions, native tool clocks when available, and the original outcome. Recording is synchronous. In an async trainer use `await asyncio.to_thread(Trace.capture, env)`.

`Trace.load(path)` checks manifest identity, decision order, budgets and timing. `trace.replay()` iterates the observations and final frame offline. It uses the recorded grade. It never invokes OpenClaw, a model, Docker or a verifier. `trace.summary()` omits prompts, actions, model names, error details and raw tool content. Use non-sensitive trial IDs.

For training plans, iterate `trace.transitions()`, call `trace.export(path)` for private JSONL, or [export a Hugging Face Dataset](docs/training.md#hugging-face-datasets). Each `openclaw-gym/transition-v1` row contains the observation, submitted Responses action, next observation, reward, termination flags, timing, usage and attempt identity. The last row carries episode provenance, tool clocks and outcome. When a policy is interrupted, the last submitted action can have both a next observation and a truncation with unknown reward. An unanswered observation never creates an action. An episode with no submitted actions has no rows. Filter truncated or invalid actions according to your learner's needs. Evaluation export is disabled.

Replay frames and training rows are independent snapshots. A learner can transform a nested tool argument or next observation without changing the next row or the recorded trace. Trace and export files require fresh paths and are created with owner-only access. Keep them, task outputs and Harbor logs private. A trace is a local record of a trusted run. Its manifest digest does not authenticate the results.
