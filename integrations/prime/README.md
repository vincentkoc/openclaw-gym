# Prime Intellect Verifiers

This plugin exposes one OpenClaw training plan as a [Verifiers v1](https://docs.primeintellect.ai/verifiers/overview) taskset and harness. Verifiers intercepts each model call. Native OpenClaw runs the tools, and Harbor grades the final workspace. The task ID is the normalized manifest digest. The prompt shown in the task list is a label. The model sees the actual native requests.

## Start a worker

Use the [OpenEnv worker](https://github.com/vincentkoc/openclaw-gym/blob/main/docs/training.md#hugging-face-openenv) and the plugin on the same trusted, isolated host. Keep them in separate Python environments. Verifiers 0.5.1 and Harbor 0.27.0 need conflicting versions of MCP.

Run these commands from the root of an [OpenClaw Gym checkout](https://github.com/vincentkoc/openclaw-gym). Set `PLAN` to a one-trial training manifest, `PACKAGE` to the corresponding OpenClaw tarball and `RUN` to a fresh directory. Use the verified model ID, provider and output cap in the manifest. Keep benchmarks in evaluation plans.

```sh
umask 077
python -m pip install '.[openenv]'
openclaw-gym validate "$PLAN" --package "$PACKAGE"
python -m openclaw_gym.openenv "$PLAN" --package "$PACKAGE" --output "$RUN" --port 8000
```

Use `--tasks-dir` with both commands for local tasks. The worker accepts unauthenticated connections on loopback. Keep it private. Copy the full `sha256:…` value from validation into `MANIFEST`.

## Run a single rollout

In a second shell choose a new absolute path for `CLIENT` outside the checkout. Use Python 3.12. Set `MODEL` to `model.requested`, `MAX_OUTPUT` to `limits.output_tokens_per_request` and `OUTPUT` to a new private directory. Set `BASE_URL` to the model API root ending in `/v1`. Set `KEY_NAME` to the **name** of the client environment variable for that endpoint. Leave that variable unset only for an unauthenticated local test service.

```sh
umask 077
python3.12 -m venv "$CLIENT"
. "$CLIENT/bin/activate"
python -m pip install ./integrations/prime
python -m pip check
PORT=8000
vf-run openclaw-gym-prime \
  --env.taskset.manifest "$MANIFEST" --env.taskset.port "$PORT" \
  --env.agent.runtime.type subprocess --client.type eval \
  --client.base-url "$BASE_URL" --client.api-key-var "$KEY_NAME" \
  --sampling.max-tokens "$MAX_OUTPUT" -m "$MODEL" -n 1 -r 1 -c 1 -o "$OUTPUT"
```

Use the subprocess runtime explicitly. Only the loopback client runs in the harness. This example uses the Verifiers eval client to send native Responses requests from a **training** task. The plugin checks the model, effort, tier, inputs, tools and token cap against effective Verifiers overrides before each call. A missing or conflicting cap fails the rollout. The default worker message timeout is 1,500 seconds. Set `--env.taskset.timeout-s` high enough for setup, grading and cleanup.

## Train with the Prime renderer

For sampled token IDs, loss masks and log probabilities, select Verifiers' train client. Use a trusted vLLM-compatible endpoint implementing `/inference/v1/generate`. The renderer runs on the client host. Pin `TOKENIZER` to the approved base tokenizer directory with its chat template, even when `MODEL` names a served adapter. Set `BASE_URL` to the inference root ending in `/v1`. Use a fresh output directory for every invocation.

This example uses the tokenizer's own template and the `qwen3` parser for JSON calls inside `<tool_call>` tags. Use a renderer and tool parser matching your actual model. Configure a non-thinking template, set `model.thinking` to `off` and leave `model.service_tier` null in the training plan.

```sh
vf-run openclaw-gym-prime \
  --env.taskset.manifest "$MANIFEST" --env.taskset.port "$PORT" \
  --env.agent.runtime.type subprocess --client.type train \
  --client.renderer-model-name "$TOKENIZER" \
  --client.renderer '{"name":"default","tool_parser":"qwen3"}' \
  --client.base-url "$BASE_URL" --client.api-key-var "$KEY_NAME" \
  --sampling.max-tokens "$MAX_OUTPUT" -m "$MODEL" -n 1 -r 1 -c 1 -o "$OUTPUT"
```

The renderer accepts Chat Completions. The adapter translates text, inline function schemas, function calls and their outputs. It rejects opaque reasoning, media, hosted tools, requested service tiers and incomplete responses. Use the native Responses path for those request features. For a Chat Completions eval endpoint, explicitly set the harness ID to `openclaw-gym-prime` with dialect `chat_completions` in the Verifiers agent configuration.

In the saved Verifiers trace, use each call's `node` to find the sampled assistant node. The node's `mask` selects the sampled positions from `token_ids`. Its `logprobs` already covers just those positions. A renderer can rebuild the history and create multiple branches. Walk the calls in order so each sampled node contributes once. Use these original arrays for learning. The gym records the action and original Harbor grade. Its local JSONL and Hugging Face exports contain decision-level data. They do not reconstruct token IDs or log probabilities from text.

The offline train test uses a tiny tokenizer and a simulated sampler. It runs Verifiers' real renderer, interceptor, two-turn tool exchange and scorer. It requires no GPU or model download.

## Check both records

- The harness stops before sending a duplicate response ID or inconsistent usage to the worker. Cached tokens must fit within input tokens and reasoning tokens within output tokens. The unanswered request keeps its full reservation. Verifiers excludes ungraded attempts from training and reward averages.
- Inspect the saved Verifiers trace. Require a successful, undropped trace with a `harbor` score. A grade of zero is valid. A failed reset, missing usage, changed attempt or ungraded termination must have no Harbor reward. The command exit status alone does not establish success.
- Join `trace.info["gym_attempt"]` to `$RUN/<attempt>/trace.json`. Use `openclaw-gym replay` in the worker environment. Check response IDs, per-call usage, original grade and cleanup. For input totals, sum `prompt_tokens` and `cached_input_tokens` per call when available. Verifiers counts new context separately in `num_input_tokens`. Keep both sets of files private.
- Stop after any failure or unresolved reservation. Reconcile the worker, provider ledger and exact owned projects before another attempt. Use one client, one rollout, concurrency one and no retries. Stop the worker after disconnecting.

For plugin development, use a separate client environment with pip 25.1+ and run `python -m pip install --group dev .` and `python -m pytest -q` from this directory. From the repository root, use the gym development environment for `ty check --python "$CLIENT" integrations/prime`. The tests use loopback peers and no model credentials.
