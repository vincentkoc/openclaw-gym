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

## Frozen Terminal-Bench profile

In Python, build a plan from the approved trials and model ID. Select the resource mode and transport explicitly.
This example reads a private evaluation manifest. It starts no trial.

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

The builder supplies the runtime, provider and budget pins below. Check them against the intended comparison.

To stream gateway events, set these top-level fields in a private plan. Training plans reject the profile.

```json
{
  "split": "evaluation",
  "evaluation": {
    "mode": "terminal-bench-2026-12-16",
    "transport": "incremental-sse"
  }
}
```

**Both transports remain non-comparable.** Validation, the normalized manifest, run summaries and replay report the selected transport and `baseline_comparable: false`. Keep grades and timings separate until the parent harness verifies runtime parity. Omitting `transport` keeps the previous `buffered-responses-to-sse` profile, which reconstructs events from a complete response. Omitting `evaluation` preserves the original gym behavior and manifest digest.

For a new comparison that preserves each task's resources, select
`"mode": "terminal-bench-task-native-2026-12-16"`. It keeps the same package,
transport, model and budget requirements. Only the resource policy differs:
Harbor uses the task's declared agent resources and its separate verifier's
declared resources, with CPU and memory limits enforced independently. A shared
verifier stays in the agent environment. This mode has a different manifest
digest; keep its results separate from the historical fixed-resource profile.

Incremental evaluation requires a streaming Responses request and a `text/event-stream` gateway reply. The host keeps the credential and relays whole SSE events byte for byte, including reasoning and tool deltas. Harbor 0.27.0 carries these bytes on the bridge's stdin. Only one block of up to 64 KiB can await a Node HTTP write acknowledgement. Each turn has its own sequence numbers. The host limits each event and the combined completion and trailer to 8 MiB each.

The reference gateway owns billing. It settles its ledger after upstream EOF and before forwarding `response.completed` and its trailer. The gym then checks gateway EOF, response identity, usage, model and budget before delivering completion to Node. It keeps its local reservation open until Node acknowledges the final write. A disconnect at that point can leave the gym holding the full reservation even when the gateway has settled. Stop on uncertainty and reconcile the external ledger before continuing.

| Setting | Required value |
| --- | --- |
| OpenClaw | `2026.12.12` at `a424da71de98ccc4e0fc38523c971a1160fbce9a`, SHA-256 `6b219dc203757409aba79207d602c237685b747d59c1fc429d4402eb72f1ab50` |
| Family exporter | `@openclaw/openclaw-atif` `0.1.6` at `52f0726a3ae8a4e1ef35f622f7de7f1dbb6713bd`, SHA-256 `3e08269865e21d8e77e897196893457b25217a0e40f2dba9e3c26a50eb4fe776` |
| Environment | Harbor `0.27.0`, Node `24.22.3`, no GPU, `safe-directory-modes-v1`; fixed mode uses 2 CPUs and 4,096 MiB per phase, task-native mode uses each phase's declared resources |
| Policy | `openai`, medium thinking, priority requested. Check for Fast service on every response. |
| Timeouts | 1,200 seconds for setup, 900 for the agent, 2,700 for the episode |
| Limits | 80 requests, 1,050,000 input tokens reserved per request, 16,384 output tokens per request, 4,032,768 total tokens |

For either transport, the historical `terminal-bench-2026-12-16` mode applies the
trial's fixed CPU and memory limits to both phases and keeps each phase's
declared storage. A verifier that declares one CPU still gets a two-CPU limit in
that mode. The task-native mode leaves that verifier at one CPU. In
`validate --resolve-tasks`, compare the original `agent_resources` and
`verifier_resources` with `effective_agent_resources` and
`effective_verifier_resources`. A shared verifier uses the agent environment, so
both verifier fields are null. The runner checks resources against the original
task declarations before environment startup. Validation describes
configuration; verify enforcement on the worker independently.

Set `EXPORTER` to the original exporter tarball. The profile checks both package digests and build records. Use these commands in place of the default commands below. Require both `package_checked` and `exporter_checked` and an empty `pending_registry_tasks` before admitting a run.

```sh
openclaw-gym validate "$PLAN" --package "$PACKAGE" --exporter-package "$EXPORTER" --resolve-tasks
openclaw-gym run "$PLAN" --package "$PACKAGE" --exporter-package "$EXPORTER" \
  --gateway "$RESPONSES_URL" --output "$RUN"
openclaw-gym replay "$RUN/0001.json"
```

The gateway still owns the separate 4,000,000 input and 32,768 output limits and dollar caps. Keep attempts serial with no retries. Check npm against `11.19.1`, the effective workspace access, actual tool schemas, prompt identity and `fast_served`. The adapter runs `setup --baseline --workspace .` and only adds `--skip-bootstrap` and `skipBootstrap` on a read-only workspace root. Harbor's `disable_web_search` adds `group:web` to the deny list. The provider model entry keeps its native ID and name. The request cap does not set `contextWindow` or `maxTokens`.

Gym adds `ask_user` to Harbor's headless tool deny list. These runs have no user
question channel, so exposing it produces an unavailable Gateway call. Existing
denials, including Harbor's `message` denial and evaluation's `group:web`, are
preserved. Pin the Gym commit when comparing tool inventories; historical builds
may have offered `ask_user`. Progress cards keep their existing behavior.

Both frozen transports set `OPENAI_API_KEY=local-gym` for setup, the agent and the family exporter. OpenClaw checks the environment when selecting skills such as `openai-whisper-api` for the system prompt. The marker lets OpenClaw make that decision without a provider credential. The bridge discards inherited `OPENAI_*` and `OPENCLAW_GYM_TOKEN_*` variables from the child environment and sets `OPENAI_BASE_URL` to the same loopback `/v1` URL as the provider config. The bridge serves Responses only. Training and plans without this profile keep their existing environment behavior.

The pinned exporter writes the family trajectory and receipt under Harbor's `agent/atif/` and retained bundles under `agent/atif-source/`. The gym checks the receipt and uses the root session's events for timing. Inspect child sessions in the family artifacts. A partial or unavailable export leaves the grade intact and cannot establish parity. There is no fallback to the bundled exporter.

## Run the native evaluation fixture

Run this separately on an authorized Docker Compose v2 worker with the gym wheel installed. Set `PACKAGE` and `EXPORTER` to the original tarballs above and `RUN` to a new private path. Start with no provider credentials or `OPENCLAW_GYM_TOKEN_*` variables. The worker needs the Node image and Harbor's normal nvm and npm setup access. Both Responses endpoints are on loopback. The fixture accepts no alternate gateway, CLI, task or acknowledgement source.

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True python -I -m openclaw_gym.native_parity \
  --package "$PACKAGE" --exporter-package "$EXPORTER" --output "$RUN"
```

The runner checks both package hashes and embedded build records. It generates a fresh local challenge and uses the frozen incremental evaluation profile for two serial trials. The separate verifier declares one CPU to exercise the override. The fixture inspects the running agent and verifier containers for limits of 2 CPUs and 4,096 MiB each.

To qualify the task-native profile, run the same command with
`--mode terminal-bench-task-native-2026-12-16` and a new output directory. It
requires the same roundtrip, truncation and cleanup evidence, but checks the
verifier at its declared 1 CPU and 4,096 MiB. The agent remains at its declared
2 CPUs and 4,096 MiB. The receipt records the selected mode; neither invocation
establishes a benchmark score or provider billing.

1. OpenClaw reads the challenge and writes it back with its own tools. The verifier must award 1. The pinned family exporter must produce a complete receipt, matching response IDs and successful `read` and `write` events. The runner checks project cleanup before starting the next trial.
2. A fresh agent receives a split text delta. The server then ends the HTTP body partway through `response.completed`. The gym must report `policy_failed` with `UncertainResponse`, no terminal acknowledgement or episode reward, and one held reservation of 1,066,384 tokens. There is no retry. Both projects must be gone.

On every turn the server splits an argument or text delta across HTTP chunks, including a split inside the UTF-8 check mark. It withholds the rest for up to 30 seconds. A passive observer records the validated `gym-ack` on the Compose exec pipe after Node's HTTP write callback. The turn, block and SHA-256 of the entire delta must match. This proves a Node write before upstream completion. It cannot measure when OpenClaw parsed the bytes.

Require exit 0 and `$RUN/receipt.json` with `fixture_passed: true`. For each delivery check `split_ns < delta_ack.observed_ns < release_ns` on the host monotonic clock. Expect three final acknowledgements in `roundtrip` and zero in `truncated`. The two private traces are `$RUN/roundtrip/0001.json` and `$RUN/truncated/0001.json`. On any unexpected failure, stop and inspect those traces, the matching Harbor logs and exact project labels before another attempt.

This fixture simulates the model, Fast tier and usage. The routing label `gpt-5.4` has no live provider behind it. A pass leaves `baseline_comparable=false`. It supplies no benchmark grade, billing proof or training data. Offline protocol tests and stand-in CLIs cannot establish native runtime parity.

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
4. Inspect native event coverage, failed tools, missing results and pending background commands. The default gym skips bootstrap and uses the package's own session export. Check the selected profile, actual tool list and transport before comparing runs.

Evaluation traces support replay only. Do not put benchmark data into training plans, transition exports or public reports. Keep verifier contract disputes separate from model correctness findings.
