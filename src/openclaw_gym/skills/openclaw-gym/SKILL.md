---
name: openclaw-gym
description: Run OpenClaw Gym episodes, compare tool policies, or connect a trainer through Gymnasium, Hugging Face Datasets, OpenEnv or Prime Intellect Verifiers. Use for Gym training, trace replay and separate benchmark evaluation.
metadata: {"openclaw":{"requires":{"bins":["openclaw-gym"]}}}
---

# OpenClaw Gym

Work from the trainer's environment. Keep this skill out of the agent workspace being scored. Pick the route the user requested. For a first experiment, run `openclaw-gym demo sqlite` offline. Report the chosen index, the before and after SQLite steps and whether the same rows came back. The demo simulates tools and measures real SQLite work.

## Try a policy

Use `import openclaw_gym as gym` and `await gym.demo().rollout(gym.practice)` for an in-memory fruit task. Replace `gym.practice` with a callable that takes a Responses request and returns a completed response. The demo saves no trace.

For a Gymnasium loop, use the `gymnasium` extra. This example runs without Docker or a model.

```python
import gymnasium
import openclaw_gym as gym

with gymnasium.make("openclaw_gym.gymnasium:OpenClaw-v0", episode=gym.demo()) as env:
    request, _ = env.reset()
    while True:
        request, reward, terminated, truncated, info = env.step(gym.practice(request))
        if terminated or truncated:
            print(info["outcome"]["status"], reward if info["reward_known"] else None)
            break
```

For real training, create `episode = gym.make(plan, package=package, output=output)` with a training manifest and its pinned OpenClaw tarball. Pass `episode=episode` above. Reset starts Harbor. Call `gym.Trace.capture(episode).save(path)` before resetting. Count a graded zero. Exclude truncated or unknown rewards.

## Choose a training integration

Install only the needed extras from the same Gym build. Use fresh private output paths. Keep raw requests, responses, traces and credentials private.

- **Hugging Face Datasets** (`huggingface` extra). Run `openclaw-gym hf bundle --output runs/hf` to stage practice tasks, synthetic transitions and a Space locally. For your own training trace, run `openclaw-gym export "$TRACE" --format huggingface --output runs/decisions`. These are decisions. Token IDs and log probabilities require a sampler.
- **OpenEnv** (`openenv` extra). For the practice Space, run `openclaw-gym hf space --output runs/space` then `openclaw-gym hf validate runs/space`. For full Responses actions use the loopback worker below on a trusted host. Reset with the manifest digest, then answer each request with `{"response": reply}`. Close the client and worker after use.
- **Prime Intellect Verifiers**. Use the same worker. Install `openclaw-gym-prime` in a separate client environment on the same host. Harbor and Verifiers require different MCP versions. Join `gym_attempt` to the worker trace. Use the [train client](https://github.com/vincentkoc/openclaw-gym/blob/main/integrations/prime/README.md#train-with-the-prime-renderer) when you need token IDs and loss masks.

For the worker, set `PLAN` to a single-trial training plan, `PACKAGE` to its tarball and `RUN` to a new directory. Add `--tasks-dir` to both commands for local tasks. Use Docker and model endpoints only within the user's approved scope.

```sh
openclaw-gym validate "$PLAN" --package "$PACKAGE"
python -m openclaw_gym.openenv "$PLAN" --package "$PACKAGE" --output "$RUN" --port 8000
```

To try one Verifiers rollout on that training plan, use the validated digest, requested model and output cap. Set `BASE_URL` to the approved API root ending in `/v1`, `KEY_NAME` to the environment variable **name** and `OUTPUT` to a new private directory.

```sh
vf-run openclaw-gym-prime \
  --env.taskset.manifest "$MANIFEST" --env.taskset.port 8000 \
  --env.agent.runtime.type subprocess --client.type eval \
  --client.base-url "$BASE_URL" --client.api-key-var "$KEY_NAME" \
  --sampling.max-tokens "$MAX_OUTPUT" -m "$MODEL" -n 1 -r 1 -c 1 -o "$OUTPUT"
```

## Compare changes

Choose one change and a decision rule on training tasks first. For example, compare `plan.with_workspace_tools("read", "write", "edit", "exec", "process", "apply_patch")` with the same set plus `"ls"`. Hold the task, grader, model, decoding, resources and limits fixed. Compare final rewards per task, then charged tokens including cached input once. Report the number of trials and any regressions.

Keep ShellBench and Terminal-Bench in evaluation plans. Freeze the candidate before evaluation. Never train, select policies or export training rows from benchmark traces. Stage one public task with `openclaw-gym hf shellbench --task "$TASK" --plan "$EVAL_PLAN" --output runs/eval` using a general evaluation plan. Check the pinned task, resources and judge requirements before running. See the [evaluation guide](https://github.com/vincentkoc/openclaw-gym/blob/main/docs/evaluation.md) for gateway and frozen profile requirements.

Inspect saved runs with `openclaw-gym replay "$TRACE"`. Stop on held requests or uncertain cleanup. Reconcile the provider receipts and exact owned projects before continuing. Missing final process polls leave command timing unknown. Report that separately from grade and cleanup.
