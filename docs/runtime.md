# Run and troubleshoot a worker

Use an isolated worker for trusted [Harbor tasks](https://github.com/harbor-framework/harbor). OpenClaw runs the tools inside the task. The host policy supplies actions. Harbor owns the environments, transfer, grading and teardown.

## Read a run

The CLI prints one JSON summary per attempt. In the output directory, `0001.json` is the first private trace. Its `attempt` identifies the matching directory of Harbor logs and native events. Read `runner.log` for CLI diagnostics. The [Python API](api.md#run-an-entire-plan) leaves process logging and signal handling to the caller.

| CLI exit | Meaning | Next action |
| --- | --- | --- |
| `0` | All trials completed with confirmed cleanup. | Check the grades, including zero, and usage coverage. |
| `1` | A trial ended early or cleanup is uncertain. | Inspect the trace and reconcile the worker and gateway. |
| `2` | Invalid input or file error. | Check paths, package identities and plan fields. Use a fresh output directory. |
| `130` or `143` | Ctrl-C or SIGTERM during the CLI run. | Check the last attempt and cleanup before resuming. |

A deadline requests cancellation. Teardown and saving the available trace can take longer. Give the CLI time to finish. If the worker stops abruptly, an absent trace proves nothing about cleanup.

The private trace includes the manifest, trial identity, timings, environments, decisions, available tool clocks and original outcome. `Trace.load` checks manifest identity, decision order, budgets and timing. The digest covers the normalized plan and trial order. It cannot authenticate the grade.

## Check the worker

- Use Docker Compose v2 on Linux or macOS. The first [practice run](../README.md#run-the-secretless-example) needs the task image and npm dependencies. Allow 600 seconds for environment startup, 120 for the agent and 30 for grading. The episode limit is 1,200 seconds.
- The adapter uses Node 24 or 26 from the image. Set `node_version` to an exact version such as `24.22.3` for a matched run. Harbor uses nvm if Node is missing or incompatible. This needs network access and a writable agent home. Setup records Node and npm versions. The bridge checks the Node pin again at startup.
- Gym stages the package, job and replies outside the workspace with mode `0600` and the effective numeric UID and GID. This includes an inherited image `USER`. The bridge checks the job, generated config and replies as the agent. The private metadata records job ownership and mode.
- The in-task endpoint serves Responses on loopback. Keep provider credentials on the host. Tasks can have their own network and installation requirements.

### Check shutdown

Each reset creates a private attempt directory. `driver.runtimes` records the agent and any separate verifier, their configured resources after overrides, container IDs, image IDs and cleanup. Check actual resource enforcement on the worker. Harbor Docker does not enforce the storage declaration.

After Harbor stops each environment, Gym checks containers, networks and volumes for its exact Compose project label. Only three successful empty results set `project_removed` to true. If any check fails or remains unknown, the runner stops and reset refuses to replace the attempt. Reconcile those exact projects on the worker before continuing.

### Preserve directory access for a separate verifier

Harbor 0.27.0 creates staging directories under the host umask. With `umask 077`, a non-root verifier can lose access. Set `"artifact_transfer": "safe-directory-modes-v1"` in the manifest to keep the source directory modes masked with `0755`. Omit the field for Harbor's default staging. This choice affects the plan digest.

The adapter changes only the filtered upload copy and restores owner access for cleanup. It leaves files, symlinks, source artifacts and grader scripts alone. Harbor still filters and transfers the artifacts.

## Connect a host policy

Set the provider, requested model and effort in a private plan. Use `null` for `model.resolved` when the provider snapshot is unknown. Match the input allowance to the maximum possible request. Check per-trial and campaign caps at the gateway before starting a run.

```sh
openclaw-gym run plan.json --package openclaw.tgz --output runs/attempt \
  --gateway http://127.0.0.1:8765/v1/responses
```

Use HTTPS or HTTP on `127.0.0.1` or `[::1]`. The path must be `/responses` or `/v1/responses`. Omit credentials, query parameters and fragments from the URL.

For authenticated requests, give the CLI one host-only bearer token per trial. Name them `OPENCLAW_GYM_TOKEN_1`, `OPENCLAW_GYM_TOKEN_2` and so on in manifest order. An unset token omits the authorization header. The CLI removes the corresponding variables before starting Harbor. The gateway client ignores ambient provider credentials and proxies, follows no redirects and never retries.

By default, Gym declares reasoning support for thinking levels other than `off`. The frozen profile leaves capabilities to OpenClaw. An omitted effort or `none` means `off`. An effort mismatch stops the episode before sampling.

The policy forwards the native request, including inline tools, with `store: false`, the output cap and any requested tier. It accepts JSON or SSE with one terminal response. [Incremental evaluation](evaluation.md#frozen-terminal-bench-profile) requires SSE. Both SSE paths check identity, completion and trailer through EOF. The size limit is 8 MiB per event and 8 MiB for the combined completion and trailer.

Each gateway completion needs the actual model, served tier, input and output counts and a response ID unique within the episode. Cached input and reasoning counts must fit their respective totals. Conflicting or reused receipts leave the turn unanswered. The gateway owns billing and must withhold completion until settlement.

## Reconcile usage

A gateway run stops at the first truncation, including a timeout or transport error. Check each response against the external ledger before starting another plan. Never release a hold based on a grade.

Gym reserves the input allowance and capped output before each decision. It checks reported input after the reply. Complete, valid usage releases unused tokens. Missing usage holds the full reservation, even for an offline script.

Read `trace.summary()["accounting"]` or call `accounting(plan, env.turns)` from `openclaw_gym.accounting`.

| Field | Meaning |
| --- | --- |
| `reserved_tokens`, `reservation_usd` | All original reservations, including amounts later released. |
| `charged_tokens` | Accepted input and output tokens plus outstanding reservations. |
| `held_requests`, `held_tokens`, `held_reservation_usd` | Outstanding reservations already included in the totals. |
| `coverage`, `tokens` | Counts per dimension. A total needs that count on every decision. |
| `observed_estimate_usd` | Estimate from complete input, cache and output counts and configured rates. Missing data leaves it unknown. |
| `invoice_usd` | Always unknown. Use the provider ledger for billing. |

Cached input is part of input. Reasoning output is part of output. Count each once. For a complete native exchange, Harbor's `agent_result` reports `n_input_tokens`, `n_cache_tokens` and `n_output_tokens` where coverage permits. The adapter leaves `cost_usd` unset.

## Inspect native timing

Use `openclaw_gym.timing.read_events(path)` on one session's private `events.jsonl`. Call `summary(env.turns)` on the result. It compares ordered response IDs from the transcript with the policy exchange. Runtime events supply tool clocks. Inspect missing, malformed and duplicate evidence separately.

Tool intervals can overlap. For a background command, the earliest matching terminal poll in the same trace, session and run gives an upper bound on completion. Missing evidence, duplicate identities or conflicting exit codes or signals leave `settled_at` unknown.

A successful poll can report a failed command. `failed_tools` counts unsuccessful tool results. `failed_processes` counts a nonzero exit or signal once per background command. `pending_processes` counts commands without evidence of completion. A grade alone cannot establish timing or usage coverage.
