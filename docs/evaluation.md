# Check a matched evaluation

Use a separate worker and output directory for evaluation. Start with one authorized task, one OpenClaw build, one model and one attempt. Keep the runner for any comparator independent. Treat the gym as a new harness configuration until a matched run has been checked.

## Prepare the private manifest

Use the shape of [the practice plan](../examples/practice.json). Replace the practice identities and limits as a unit. Keep the real plan, provider responses and task files out of the repository.

| Manifest field | Source |
| --- | --- |
| `split`, `harbor` | Use `evaluation` and `0.27.0`. |
| `openclaw` | Pin the tarball version, full source commit and `sha256:` digest. The package and its embedded build record must agree. |
| `node_version` | Set the exact Node version from the reference, for example `24.22.3`. Compare observed npm versions too. |
| `artifact_transfer` | Use `safe-directory-modes-v1` when matching a run with directory mode preservation. Omit it for unmodified staging. |
| `model` | Keep provider, requested ID, resolved snapshot, thinking level and requested service tier separate. Use `null` for an unresolved snapshot. The actual model and served tier are retained in the private replies. |
| `trials` | Use unique IDs in execution order. For a registry task set `source` to `registry`, `name` to `organization/task` and `digest` to the immutable Harbor package revision with its `sha256:` prefix. The legacy task checksum is a different value. |
| `task.resources`, `task.reward_key` | Copy the declared CPU, memory, storage and GPU values from the task. Select an existing grader metric. Never change verifier rules or task contents to accommodate an agent. |
| `limits` | Match setup, agent and episode wall times, request count, maximum input reservation, per-request output cap and total token allowance. Harbor retains the task's own deadlines, including the verifier deadline. |
| `usd_per_million` | Supply the reference rates for input, cached input and output, or use `null` if unknown. An estimate is meaningful only for the priced model and tier. |

The gym uses one model per manifest. For an interleaved comparison, drive one-trial plans in the original order under the same external budget owner. The gym never retries an HTTP decision. The gateway must enforce separate cumulative input and output caps, dollar ceilings and campaign-wide limits. Keep its ledger across invocations. A combined token budget cannot enforce those limits independently.

## Validate before spending

Set `PLAN` and `PACKAGE` to the private files. The following check may fetch pinned task packages into Harbor's cache. It rehashes the task contents, checks resources and lists separate verifier requirements without starting Docker, an agent or a model request.

```sh
openclaw-gym validate "$PLAN" --package "$PACKAGE" --resolve-tasks
```

Require `package_checked` to be true and `pending_registry_tasks` to be empty. Compare the reported trial order and the agent and verifier resources with the reference. The runner checks the Harbor lock and verifies the task again before environment startup. Runtime images can only be compared after startup.

## Run and reconcile

Use an authorized budget gateway. Supply a host-only trial token for each ordinal, starting with `OPENCLAW_GYM_TOKEN_1`. Set `RESPONSES_URL` to the full endpoint and `RUN` to a new private directory.

```sh
openclaw-gym run "$PLAN" --package "$PACKAGE" --gateway "$RESPONSES_URL" --output "$RUN"
openclaw-gym replay "$RUN/0001.json"
```

1. Match the manifest digest and attempt to the private trace and Harbor trial ID. Inspect `$RUN/<attempt>/harbor/<attempt>/` for Harbor's lock, result and verifier files. Check the original reward map and validity separately from termination.
2. Compare the observed image IDs for every environment, the Node/npm versions, effective user and workspace access. Check `project_removed` for each project. Let the CLI finish cleanup after a deadline or SIGTERM. If interrupted before a receipt, check the exact project labels on the same worker before continuing.
3. Reconcile each response ID with the external ledger in order. Compare served model and tier, observed usage coverage and the gateway's settled or held amounts. A missing receipt, outstanding reservation or uncertain cleanup stops the comparison. Do not release a hold based on a score or a local estimate.
4. Inspect native event coverage, failed tools, missing results and pending background commands. The gym runs the embedded OpenClaw harness with bootstrap skipped and a loopback Responses transport. It uses the package's own session export. A separately pinned trajectory exporter, different bootstrap settings or a different tool list requires a separate parity check.

Evaluation traces support replay only. Do not put benchmark data into training plans, transition exports or public reports. Keep verifier contract disputes separate from model correctness findings.
