# Develop OpenClaw Gym

## Run the offline checks

Use Python 3.12+, pip 25.1+ and Node 24 or 26. Start at the repository root in a fresh virtual environment.

```sh
python -m pip install --group dev '.[gymnasium,huggingface,openenv]'
python -m pip check
ruff format --check .
ruff check .
ty check src tests examples
LITELLM_LOCAL_MODEL_COST_MAP=True HF_HUB_OFFLINE=1 python -m pytest -q
```

The tests use local fixtures, Node and loopback peers. They need no Docker daemon, provider credentials or benchmark tasks. Use `python -m pytest -q tests/evaluation` for the evaluation subset. Test the [Prime client](integrations/prime/README.md#check-both-records) in a separate environment.

| Change | Source and proof |
| --- | --- |
| Plan, run or CLI behavior | [Manifest](src/openclaw_gym/manifest.py), [runner](src/openclaw_gym/runner.py), [public API tests](tests/test_api.py) and [CLI tests](tests/test_cli.py) |
| Decisions, accounting or replay | [Episode](src/openclaw_gym/episode.py), [accounting](src/openclaw_gym/accounting.py) and [trace](src/openclaw_gym/trace.py) |
| Container or agent lifecycle | [Harbor driver](src/openclaw_gym/harbor.py), [agent](src/openclaw_gym/agent.py) and [runtime evidence](src/openclaw_gym/runtime.py) |
| Policy transport and evaluation | [Gateway](src/openclaw_gym/gateway.py), [Node bridge](src/openclaw_gym/bridge.mjs) and [evaluation tests](tests/evaluation) |
| Training integrations | [Training session](src/openclaw_gym/training.py), [examples](examples) and [example tests](tests/test_examples.py) |

Keep the [bundled practice plan](src/openclaw_gym/practice.json) as the single source for the installed package and the checkout example. Keep benchmark inputs separate from training. Preserve task and grader bytes when diagnosing a run.

## Check the native bridge

These optional checks need the [checked practice tarball](README.md#run-the-secretless-example). Use an isolated worker. Package installation can access the network. Set `GYM_PREFIX` to a fresh directory outside the checkout.

```sh
npm install --prefix "$GYM_PREFIX" --ignore-scripts --no-audit --no-fund ./openclaw-2026.11.5.tgz
python tests/native_smoke.py "$GYM_PREFIX/node_modules/openclaw"
```

The script runs `openclaw agent --local` with a fresh home and state, a read-only workspace root and a scripted loopback policy. It checks medium effort on three requests, replay of opaque reasoning items, native read and write events and a different fruit count. The policy receives the full body, including `additional_tools`. OpenClaw exports its session into the private agent directory.

## Check a Docker worker

Use Docker Compose v2 and the [worker prerequisites](docs/runtime.md#check-the-worker). The first run needs the task image and npm dependencies. Run the checks serially.

```sh
python tests/harbor_smoke.py openclaw-2026.11.5.tgz --controls
(umask 077 && python tests/gateway_smoke.py openclaw-2026.11.5.tgz)
python tests/timeout_smoke.py openclaw-2026.11.5.tgz
python tests/timeout_smoke.py openclaw-2026.11.5.tgz --interrupt
```

- The Harbor controls submit the correct answer, a wrong answer to the same grader and a cancellation at the first decision. Each needs real image and container IDs and a clean project. Omit `--controls` for only the positive case.
- The loopback gateway uses simulated usage and a separate non-root verifier. Expect a grade of 1 and two clean projects under `umask 077`.
- The timeout checks leave the first request unanswered until the deadline or SIGTERM. Expect a disconnected client, the full reservation held, the exact project removed and no second trial.

For the frozen profile, use the [native evaluation fixture](docs/evaluation.md#run-the-native-evaluation-fixture) with the original packages. The offline checks cannot establish native parity.
