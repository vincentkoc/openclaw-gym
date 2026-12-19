# Evaluate an OpenClaw agent

Start with one task and one attempt. Record the task version, the agent build and the model you want to test. After the run, check the grade, the provider's usage record and the worker separately. A passing grade tells you only that the task's verifier accepted the result.

**Keep benchmarks out of training.** Use a separate worker and a new private directory. Gym lets you replay evaluation traces, but it rejects training exports. Keep task files, responses and traces out of the repository.

For an interrupted run, go straight to [shutdown](#check-shutdown) and [usage](#reconcile-usage). For Terminal-Bench, use the [frozen profile](#frozen-terminal-bench-profile).

## Prepare a plan

Use the [practice plan](../src/openclaw_gym/practice.json) as a field reference. Replace the practice task, model and limits together. Keep the plan private.

| Field | What to set |
| --- | --- |
| `split` and `harbor` | `evaluation` and `0.27.0` |
| `openclaw` | Tarball version, full source commit and `sha256:` digest. Check the embedded build record. |
| `node_version` | Exact version from the reference run. Compare npm versions after startup. |
| `model` | Provider, requested ID, resolved snapshot, thinking level and requested service tier. Use `null` for an unknown snapshot. |
| `trials` | Unique IDs in run order. For each registry task use `source: registry`, `name: organization/task` and its immutable Harbor `sha256:` package revision. The legacy task checksum differs. |
| `task.resources` and `task.reward_key` | Declared CPU, memory, storage and GPU values and an existing grader metric. Preserve the original task and verifier. |
| `limits` | Setup, agent and episode deadlines, request count, input reservation, output cap and total tokens. The task's own deadlines still apply. |
| `usd_per_million` | Input, cached input and output rates for the model and tier, or `null` if unknown. |

Each plan uses one model. For interleaved comparisons, run single-trial plans in the original order. Keep a separate runner for the reference harness and one budget ledger across all attempts.

To compare tool sets, restrict the registry **before** starting OpenClaw. Filtering only the model request can leave hidden tools callable. For example, run these two plans in separate output directories.

```python
from openclaw_gym import Manifest

base = Manifest.load("evaluation.json")
tools = ("read", "write", "edit", "apply_patch", "exec", "process")
base.with_workspace_tools(*tools, "ls").save("seven.json")
base.with_workspace_tools(*tools).save("six.json")
```

The optional `workspace_tools` array accepts any nonempty subset of those seven names. Gym disables tool search and implicit skill reads. The choice changes the plan digest and may change the system prompt. `exec` can still run shell commands. Keep the task isolated. Omit the field for native defaults. The frozen Terminal-Bench profiles reject it.

## Try a public ShellBench task

Install `openclaw-gym[huggingface]`. Pick a directory from the [20 public Harbor tasks](https://huggingface.co/datasets/OpenClaw/ShellBench/blob/e823fefcd509c7767df7f63b4733b9fb3df1b5aa/tasks.md). This example prepares a browser task with declared resources and no judge variables. It downloads files without starting Docker or calling a model.

```sh
openclaw-gym hf shellbench --task e4ecde-t2-browser-form-fix --output browser
```

Gym fetches the selected task and two indexes anonymously at the pinned revision. It checks the release digest and each selected file, restores executable bits and writes `browser/trial.json`. Put that object in the [plan's](#prepare-a-plan) `trials` array. For offline use, add `--snapshot PATH` pointing to a directory with `release.json`, `task-modes.json` and `tasks/<directory>/`.

To reuse a general evaluation plan, add `--plan` and choose a fresh output path. Gym replaces the trial list and keeps your model, build, prices and limits. Training plans and frozen Terminal-Bench profiles are rejected.

```sh
openclaw-gym hf shellbench --snapshot browser --task e4ecde-t2-browser-form-fix \
  --plan "$PLAN" --output check
openclaw-gym validate check/evaluation.json --tasks-dir check/tasks
```

For the 15 tasks without resource declarations, supply CPU, memory and storage explicitly, for example `--resources 2 4096 8192` (memory and storage in MiB). The report lists any `AGENT_JUDGE_*` settings by name. Check the task image, verifier requirements and separate judge costs before running. Validation checks files and limits only.

Keep these files and traces private and evaluation-only. The [dataset card](https://huggingface.co/datasets/OpenClaw/ShellBench) provides no license for redistribution. Gym's MIT license covers Gym's own work.

### Compare two tool sets

The [ShellBench example](../examples/shellbench.py) builds two evaluation plans for the browser form task. They differ only in whether OpenClaw registers `ls`. To repeat the setup offline, add `--snapshot runs/browser` and choose a fresh output directory.

```sh
python examples/shellbench.py --output runs/browser
```

The README reports one cold start per plan on a previously attempted task. We selected the seven-tool policy on separate synthetic tasks before evaluation. The six-tool run used fewer tokens here. One pair cannot tell you how often that will happen.

| Input | Recorded value |
| --- | --- |
| Gym and agent | [Gym revision](https://github.com/vincentkoc/openclaw-gym/commit/fb837a0521802d2a1f06597905351d03f7f2d700), OpenClaw `2026.11.5`, Node `24.22.3` |
| Model | Ollama `0.40.18`, 32,768-token context, `qwen3-coder:30b` |
| Model digest | `15c77295170f2482d8743e86c8bc87b3512da5dab43a95c41a16522f1c73e6d9` |
| Task image ID | `sha256:1123200d0c6b1bcb8ef3bdfff674a0d2f1d21e398198a1e017e078112b4c99db` |

To **run** an attempt, check the [worker](#check-the-worker) and [local Ollama setup](#try-local-ollama-with-structured-actions) first. Use [the practice tarball](../README.md#run-it-with-openclaw). Leave `OPENCLAW_GYM_TOKEN_1` unset. Start with `seven`.

```sh
arm=seven
openclaw-gym run "runs/browser/$arm.json" --tasks-dir runs/browser/tasks \
  --package openclaw-2026.11.5.tgz --gateway http://127.0.0.1:11434/v1/responses \
  --output "runs/$arm"
```

Check [cleanup](#check-shutdown) and [usage](#reconcile-usage) before repeating the block with `arm=six` and the same initial model state. The [comparison script](../examples/compare_tools.py) reads both private traces locally. It checks the plans, grades, usage, served model and tier, recorded images, resources and project cleanup before printing counts. Check the model digest separately because a model tag can change.

```sh
python examples/compare_tools.py runs/seven/0001.json runs/six/0001.json
```

## Check the worker

Use an isolated Linux or macOS worker with Docker Compose v2. Allow access to the task image and npm dependencies. Check actual CPU, memory and disk limits on the worker. Harbor's Docker backend does not enforce the storage declaration.

<details>
<summary>Node setup, file ownership and verifier permissions</summary>

- The agent uses Node 24 or 26. If the image lacks a compatible version, Harbor needs network access and a writable agent home for nvm. Setup records Node and npm versions. The bridge checks the Node pin at startup.
- Gym puts the package, job and replies outside the workspace. It uses mode `0600` and the agent's numeric UID and GID, including an inherited image `USER`. The bridge checks the job, config and replies as that user.
- For a separate non-root verifier under `umask 077`, set `"artifact_transfer": "safe-directory-modes-v1"` to preserve directory access. Gym masks source directory modes with `0755` on Harbor's filtered upload copy and restores owner access for cleanup. Files, symlinks, source artifacts and graders stay unchanged. Omitting this setting keeps Harbor's default staging and changes the plan digest.

</details>

## Connect a gateway

Use a gateway that enforces separate input, output and dollar limits across the whole campaign. Match the per-request input allowance to the largest possible request. A combined token cap cannot enforce these limits independently.

Set `RESPONSES_URL` to a full URL ending in `/responses` or `/v1/responses`. Use HTTPS, or HTTP on `127.0.0.1` or `[::1]`. Leave credentials, query strings and fragments out of the URL.

For authentication, supply one host-only token per trial in order, starting with `OPENCLAW_GYM_TOKEN_1`. The CLI removes these variables before Harbor starts. An unset variable omits the authorization header. The agent uses a loopback endpoint. Keep provider credentials on the host.

### Try local Ollama with structured actions

If a model emits malformed tool markup, try `ollama-json-v1` in a separate plan. Use a local model with [structured outputs](https://docs.ollama.com/capabilities/structured-outputs) and an Ollama server started with `OLLAMA_NO_CLOUD=1`. Set `RESPONSES_URL` to its loopback endpoint, for example `http://127.0.0.1:11434/v1/responses`. Leave trial tokens unset. Check the model digest and context length on the server.

Add the following fields to a general plan, then validate and run it as below.

```json
{
  "workspace_tools": ["read", "write", "edit", "apply_patch", "exec", "process"],
  "model": {
    "provider": "ollama", "requested": "qwen3-coder:30b", "resolved": "qwen3-coder:30b",
    "thinking": "off", "service_tier": null, "action_format": "ollama-json-v1"
  }
}
```

Gym appends the tool descriptions to the native system message and requests one JSON action at temperature zero. It validates the choice and arguments, then maps the reply to an OpenClaw call or final message. The trace keeps the native observation, translated action and original receipt ID, model, tier and usage. A bad generation stops the run with a hold. Compare arms using the same action format. This adapter changes the prompt and decoding and cannot be used for frozen Terminal-Bench runs.

<details>
<summary>Request, streaming and receipt checks</summary>

The gateway client ignores ambient provider credentials and proxies. It follows no redirects and never retries. Gym forwards native tools, `store: false`, the output cap and any requested tier. An effort mismatch stops sampling. Missing effort or `none` means `off`. Gym normally declares reasoning support for other levels. The frozen profile leaves that choice to OpenClaw.

The default path accepts JSON or an SSE stream with one terminal response. Both SSE transports check identity, completion and the trailer through EOF. Each event can use at most 8 MiB. The combined completion and trailer have a separate 8 MiB limit.

Each completion needs the actual model and tier, input and output counts, and a response ID unique within the episode. Cached input and reasoning counts must fit their respective totals. A conflicting or reused receipt leaves the request unanswered. The gateway must settle its ledger before forwarding completion.

Replay checks the same receipts for both frozen transports. New buffered gateway traces record `gateway_receipts: true`. Replay them with the producing Gym wheel because older readers reject the new field.

For older frozen traces, reported usage on any turn requires a complete receipt on every answered turn. A script that supplies IDs without usage keeps the full reservation.

</details>

## Check the plan and run it

Set `PLAN` and `PACKAGE` to your private manifest and OpenClaw tarball. Set `RUN` to a new private directory. For a frozen profile, use the [two-package commands](#frozen-terminal-bench-profile) instead.

```sh
openclaw-gym validate "$PLAN" --package "$PACKAGE" --resolve-tasks
```

Validation can download and rehash pinned tasks. It starts no containers or model requests. Require `package_checked: true` and an empty `pending_registry_tasks` list. Check trial order and both sets of resources before you spend anything.

```sh
openclaw-gym run "$PLAN" --package "$PACKAGE" --gateway "$RESPONSES_URL" --output "$RUN"
openclaw-gym replay "$RUN/0001.json"
```

For local tasks, add `--tasks-dir` to both `validate` and `run`. Gym checks the Harbor lock and task contents again before startup. Run serially. Stop on any truncation, missing receipt or uncertain cleanup.

## Read the result

The CLI prints one JSON summary per attempt. Open `$RUN/0001.json` for the first private trace and `$RUN/runner.log` for diagnostics. Match the trace's `attempt` and Harbor trial ID to `$RUN/<attempt>/harbor/<attempt>/` for the lock, result and verifier output.

| Exit | What to do |
| --- | --- |
| `0` | Check the grade and usage. A score of zero is a valid result. |
| `1` | Inspect the incomplete attempt and check cleanup. |
| `2` | Check inputs, paths and package versions. Choose a fresh output directory. |
| `130` or `143` | After Ctrl-C or SIGTERM, check the last attempt and the worker before resuming. |

`Trace.load` checks the manifest, decision order, budgets and timing. The digest identifies the normalized inputs and trial order. It cannot authenticate a grade. Compare the original reward map, reward validity and termination separately.

OpenClaw can omit an assistant message when it rejects an unknown tool. `native.response_ids_match` always checks the transcript alone. `native.decision_ids_match` also checks IDs from the runtime snapshot when a failed call, both tool results and the recorded action agree in order. `snapshot_rejections` counts those extra records. A missing or ambiguous snapshot leaves the gap unresolved. These diagnostics never change a grade or release tokens.

### Check shutdown

Give Harbor time to stop after a deadline or signal. Saving the trace and removing environments can take longer than the deadline. A missing trace gives no proof of cleanup.

1. Read `trace.environments` or `driver.runtimes` for the agent and any separate verifier. Compare observed image IDs, container IDs, configured limits, user and workspace access.
2. Require `project_removed: true` for each environment. Gym checks containers, networks and volumes by exact Compose project label. All three queries must succeed and find nothing.
3. If any check fails or stays unknown, stop. Inspect those exact projects on the same worker before continuing. Gym blocks reset while cleanup remains uncertain.

### Reconcile usage

Match every response ID to the gateway ledger in order. Check the actual model, served tier, token counts and settlement. **Never release a hold because a task passed.** Stop until you can explain any discrepancy.

On an HTTP failure, `gateway_http_status` reports the status code without the URL or provider error body. Gym stops the rollout and holds the unanswered request. It never retries a failed generation.

Before each decision Gym reserves the input allowance plus the output cap. Complete usage releases the unused portion. Missing usage holds the full reservation, even for a scripted policy. Inspect `trace.summary()["accounting"]` or call `accounting(plan, env.turns)` from `openclaw_gym.accounting`.

| Field | Meaning |
| --- | --- |
| `reserved_tokens`, `reservation_usd` | All original reservations, including later releases. |
| `charged_tokens` | Accepted usage plus outstanding reservations. |
| `held_requests`, `held_tokens`, `held_reservation_usd` | Outstanding holds already included in the totals. |
| `coverage`, `tokens` | Counts by dimension. A total needs that count on every decision. |
| `observed_estimate_usd` | Estimate from complete input, cache and output counts and configured rates. |
| `invoice_usd` | Always unknown. Use the provider ledger. |

Input already includes cached tokens. Output already includes reasoning tokens. Count each once. For complete exchanges Harbor reports `n_input_tokens`, `n_cache_tokens` and `n_output_tokens` where available. The adapter leaves `cost_usd` unset.

<details>
<summary>Check tool timing and background work</summary>

Call `openclaw_gym.timing.read_events(path)` on a private session's `events.jsonl`. Call `summary(env.turns)` on the result to compare ordered response IDs with the policy exchange. Check for missing, malformed and duplicate events.

Tool intervals can overlap. A successful poll can report a failed command. The earliest matching terminal poll in the same trace, session and run gives an upper bound on completion. Missing evidence, duplicate identities or conflicting exit codes or signals leave `settled_at` unknown.

`failed_tools` counts unsuccessful tool results. `failed_processes` counts a nonzero exit or signal once per background command. `pending_processes` counts commands without completion evidence.

</details>

## Frozen Terminal-Bench profile

**Keep these results separate from the reference harness.** Both transports report `baseline_comparable: false` in validation, summaries and replay. Neither a fixture pass nor a matching plan proves score, billing or timing parity.

For one concrete task, follow the [log summary example](../README.md#check-a-terminal-bench-task). The [Terminal-Bench 2.0 dataset](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench-2) at Harbor revision 1 pins an earlier version of `log-summary-date-ranges` than the standalone task’s latest release. The example uses the dataset’s exact task digest, task-native resources and incremental streaming. Set `PLAN=runs/logs.json` for the package checks below.

To reuse an approved evaluation plan instead, this Python example writes a new plan without running it.

```python
import openclaw_gym as gym

source = gym.Manifest.load("evaluation.json")
if source.split != "evaluation":
    raise ValueError("supply an evaluation plan")
plan = gym.Manifest.terminal_bench(
    trials=source.trials,
    requested=source.model.requested,
    resolved=source.model.resolved,
    mode="terminal-bench-2026-12-16",
    transport="incremental-sse",
    usd_per_million=source.usd_per_million,
)
plan.save("frozen.json", indent=2)
```

Choose one resource policy. Keep each task's original storage declaration.

- `terminal-bench-2026-12-16` requires the task to declare 2 CPUs and 4,096 MiB for the agent. A separate verifier gets the same limits even if it declares only one CPU. If the agent declares different limits, keep the original task and plan declarations and use the task-native profile.
- `terminal-bench-task-native-2026-12-16` uses each phase's declared CPU and memory limits. It changes the manifest digest. Keep the two sets of results separate.

Set `PLAN` to the file you created, `PACKAGE` to the original OpenClaw tarball and `EXPORTER` to the family exporter tarball. Set `RUN` to a new private directory. Use the [gateway](#connect-a-gateway) and worker settings above.

```sh
openclaw-gym validate "$PLAN" --package "$PACKAGE" \
  --exporter-package "$EXPORTER" --resolve-tasks
```

Require `package_checked` and `exporter_checked` to be true and `pending_registry_tasks` to be empty. Compare `agent_resources` and `verifier_resources` with `effective_agent_resources` and `effective_verifier_resources`. Both verifier fields are null when the verifier shares the agent environment. Check enforcement on the worker.

| Pin | Required value |
| --- | --- |
| OpenClaw | `2026.12.12` at `a424da71de98ccc4e0fc38523c971a1160fbce9a`, SHA-256 `6b219dc203757409aba79207d602c237685b747d59c1fc429d4402eb72f1ab50` |
| Family exporter | `@openclaw/openclaw-atif` `0.1.6` at `52f0726a3ae8a4e1ef35f622f7de7f1dbb6713bd`, SHA-256 `3e08269865e21d8e77e897196893457b25217a0e40f2dba9e3c26a50eb4fe776` |
| Worker | Harbor `0.27.0`, Node `24.22.3`, no GPU, `safe-directory-modes-v1`. Compare npm with `11.19.1`. |
| Model | `openai`, medium thinking, priority requested. Check `fast_served` for the whole run. |
| Deadlines | 1,200 seconds for setup, 900 for the agent, 2,700 for the episode. |
| Gym limits | 80 requests, 1,050,000 input tokens reserved per request, 16,384 output tokens per request, 4,032,768 tokens total. |
| Gateway limits | 4,000,000 input tokens, 32,768 output tokens and the approved dollar caps. |

```sh
openclaw-gym run "$PLAN" --package "$PACKAGE" --exporter-package "$EXPORTER" \
  --gateway "$RESPONSES_URL" --output "$RUN"
openclaw-gym replay "$RUN/0001.json"
```

[Reconcile the result](#read-the-result) before the next trial. Compare prompts, tool schemas, workspace access and the served tier on every response.

<details>
<summary>Transport, settlement and runtime differences</summary>

In a JSON plan, set top-level `split` to `evaluation` and put `mode` and `transport` inside `evaluation`. Omitting `transport` selects `buffered-responses-to-sse`, which reconstructs events from a complete response. Omitting `evaluation` keeps the original behavior and digest. Training plans reject the profile.

`incremental-sse` needs a streaming request and a `text/event-stream` reply. The host forwards complete SSE events byte for byte, including reasoning and tool deltas, over the bridge's stdin. Only one block of up to 64 KiB can await Node's HTTP write acknowledgement. Each turn has its own sequence numbers.

The reference gateway settles after upstream EOF and before forwarding `response.completed` and its trailer. Gym checks gateway EOF, identity, usage, model and budget before delivering completion to Node. It keeps its reservation until Node acknowledges the final write. A disconnect can leave a local hold after gateway settlement. Stop and reconcile the ledger.

The default Gym agent skips bootstrap and uses the package's session exporter. Both frozen transports run `setup --baseline --workspace .`. They add `--skip-bootstrap` and `skipBootstrap` only for a read-only workspace root. The provider keeps the native model ID and name. The output cap sets neither `contextWindow` nor `maxTokens`.

Harbor's `disable_web_search` denies `group:web`. The headless agent also denies `message` and `ask_user`. Older builds could offer `ask_user` without a way to answer. Pin the Gym commit when comparing tool inventories.

The bridge drops inherited `OPENAI_*` and `OPENCLAW_GYM_TOKEN_*` values. It sets `OPENAI_API_KEY=local-gym` and a loopback `OPENAI_BASE_URL` for setup, the agent and the exporter. The marker preserves native skill selection, including `openai-whisper-api`, without a provider key. The bridge serves Responses only.

The family exporter writes the trajectory and receipt under `agent/atif/` and keeps bundles under `agent/atif-source/`. Gym checks the receipt and uses the root session's events for timing. Inspect child sessions in the family artifacts. A partial export leaves the grade intact but cannot establish parity. Gym never substitutes its bundled exporter.

</details>

## Run the native evaluation fixture

Use an authorized Docker Compose v2 worker with the Gym wheel installed. Supply the original packages above and a new `RUN` directory. Remove provider credentials and `OPENCLAW_GYM_TOKEN_*` variables first. The worker needs the Node image and normal nvm and npm access. A loopback server simulates the model, usage and Fast service tier. The fixture accepts only its own task, gateway and acknowledgement source.

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True python -I -m openclaw_gym.native_parity \
  --package "$PACKAGE" --exporter-package "$EXPORTER" --output "$RUN"
```

The fixture checks both package hashes and build records. It runs two serial trials with the real OpenClaw CLI and a separate verifier.

1. **Round trip.** OpenClaw reads a fresh challenge and writes it back. Require grade 1, a complete family export, matching response IDs and successful `read` and `write` events. Check both projects are gone before the next trial.
2. **Truncation.** The server cuts off `response.completed` after a split delta. Require `policy_failed` with `UncertainResponse`, no terminal acknowledgement or reward, and one hold of 1,066,384 tokens. Both projects must disappear. Never retry.

Each turn splits an argument or text delta across HTTP chunks, including a split within a UTF-8 character. The server waits up to 30 seconds for a passive observer to see `gym-ack` after Node's HTTP write callback. Turn, block and SHA-256 must match. This proves a write before upstream completion. It cannot establish when OpenClaw parsed the data.

Require exit 0 and `fixture_passed: true` in `$RUN/receipt.json`. Check `split_ns < delta_ack.observed_ns < release_ns` on the host monotonic clock. Expect three final acknowledgements in `roundtrip` and zero in `truncated`.

The fixed profile checks 2 CPUs and 4,096 MiB for each phase. To test task-native limits, add `--mode terminal-bench-task-native-2026-12-16` and use a new directory. The verifier then gets 1 CPU and the agent gets 2. Memory stays at 4,096 MiB each.

On failure, inspect `$RUN/roundtrip/0001.json` and `$RUN/truncated/0001.json`, the Harbor logs and the exact project labels. The fixture supplies no benchmark score, provider bill or training data.
