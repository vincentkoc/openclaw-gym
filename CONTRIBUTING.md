# Develop OpenClaw Gym

## Run the offline checks

Use Python 3.12+, pip 25.1+ and Node 24 or 26. Start at the repository root in a fresh virtual environment.

```sh
python -m pip install --group dev '.[gymnasium,huggingface,openenv]'
python -m pip check
ruff format --check .
ruff check .
ty check src tests examples scripts
LITELLM_LOCAL_MODEL_COST_MAP=True HF_HUB_OFFLINE=1 python -m pytest -q
```

The tests use local fixtures, Node and loopback peers. They need no Docker daemon, provider credentials or benchmark tasks. Use `python -m pytest -q tests/evaluation` for the evaluation subset. Test the [Prime client](integrations/prime/README.md#check-both-records) in a separate environment.

For the [computer use example](docs/training.md#drive-a-browser-from-a-screenshot), install Google Chrome and run `python -m pytest -q tests/browser_smoke.py`. CI runs this separately. The check uses an offline tab and a fresh profile. It exercises both policies, resets the page and checks a wrong answer. The source distribution includes the example scripts and local page. The wheel keeps the browser dependencies optional.

| Change | Source and proof |
| --- | --- |
| Plan, run or CLI behavior | [Manifest](src/openclaw_gym/manifest.py), [runner](src/openclaw_gym/runner.py), [public API tests](tests/test_api.py) and [CLI tests](tests/test_cli.py) |
| Decisions, accounting or replay | [Episode](src/openclaw_gym/episode.py), [accounting](src/openclaw_gym/accounting.py) and [trace](src/openclaw_gym/trace.py) |
| Container or agent lifecycle | [Harbor driver](src/openclaw_gym/harbor.py), [agent](src/openclaw_gym/agent.py) and [runtime evidence](src/openclaw_gym/runtime.py) |
| Policy transport and evaluation | [Gateway](src/openclaw_gym/gateway.py), [Node bridge](src/openclaw_gym/bridge.mjs) and [evaluation tests](tests/evaluation) |
| Training integrations | [Training session](src/openclaw_gym/training.py), [examples](examples) and [example tests](tests/test_examples.py) |

Keep the [bundled practice plan](src/openclaw_gym/practice.json) as the single source for the installed package and the checkout example. Keep benchmark inputs separate from training. Preserve task and grader bytes when diagnosing a run.

## Check the native bridge

Download the [practice tarball](README.md#run-it-with-openclaw) with npm. Check it before these optional tests. Use an isolated worker. Package installation can access the network. Set `GYM_PREFIX` to a fresh directory outside the checkout.

```sh
openclaw-gym validate examples/practice.json --package openclaw-2026.11.5.tgz
npm install --prefix "$GYM_PREFIX" --ignore-scripts --no-audit --no-fund ./openclaw-2026.11.5.tgz
python tests/native_smoke.py "$GYM_PREFIX/node_modules/openclaw"
```

The script runs `openclaw agent --local` with a fresh home and state, a read-only workspace root and a scripted loopback policy. It checks medium effort on three requests, replay of opaque reasoning items, native read and write events and a different fruit count. The policy receives the full body, including `additional_tools`. OpenClaw exports its session into the private agent directory.

## Check a Docker worker

Use Docker Compose v2 and the [worker prerequisites](docs/evaluation.md#check-the-worker). The first run needs the task image and npm dependencies. Run the checks serially.

```sh
python tests/harbor_smoke.py openclaw-2026.11.5.tgz --inbox --controls
(umask 077 && python tests/gateway_smoke.py openclaw-2026.11.5.tgz)
python tests/timeout_smoke.py openclaw-2026.11.5.tgz
python tests/timeout_smoke.py openclaw-2026.11.5.tgz --interrupt
```

- The Harbor check starts with the practice task. Use `--inbox` with the Hugging Face extra for the [SQLite tutorial](README.md#run-it-with-openclaw). It checks the matching rows, query work, native tool calls and rewards in a local Dataset. Use `--controls` to add a wrong answer and a cancellation on the practice task. Each run needs real image and container IDs and a clean project.
- The loopback gateway uses simulated usage and a separate non-root verifier. Expect a grade of 1 and two clean projects under `umask 077`.
- The timeout checks leave the first request unanswered until the deadline or SIGTERM. Expect a disconnected client, the full reservation held, the exact project removed and no second trial.

For the frozen profile, use the [native evaluation fixture](docs/evaluation.md#run-the-native-evaluation-fixture) with the original packages. The offline checks cannot establish native parity.

## Check the OpenEnv Space

Install the OpenEnv extra and stage a fresh Space. The first two commands run offline. Run the remaining checks serially on an isolated Docker worker.

```sh
openclaw-gym hf space --output runs/space
openclaw-gym hf validate runs/space
docker build -t openclaw-practice runs/space
python tests/space_smoke.py openclaw-practice runs/space
openenv validate runs/space --level runtime --local
```

The [native check](tests/space_smoke.py) uses read-only containers with 2 CPUs and 4 GiB of memory. It verifies the installed Python pins, OpenClaw version and runtime files against the staged Space. It checks the wrong answer, a fresh reset, disconnect cleanup, both clients and both runtime users. Expect rewards of 0 and 1. It removes each container by ID.

Pull requests test both wheels on Linux, stage the release and grade its Docker Space. The image skips optional npm packages and compiles Python bytecode only for the server import path and the installed Gym package. If you change the tool set, check that the graded actions still work with this dependency set.

The SDK can report successful startup even if OpenClaw cannot make its first request. Keep the graded check alongside the SDK report. OpenEnv 1.0.0 and 1.1.0 skip nine static checks. `hf validate` preserves that warning and separately checks the source digest against this installation's export.

If the runtime report skips `runtime.resource_bounds`, read its evidence. A worker can enforce CPU and memory limits while the SDK cannot verify its disk limit.

To refresh the Space's Python pins, stage a fresh Space after editing [project.toml](src/openclaw_gym/space_assets/project.toml). Resolve both Linux targets and compare them before replacing [requirements.txt](src/openclaw_gym/space_assets/requirements.txt).

```sh
for arch in x86_64 aarch64; do
  uv pip compile --python-version 3.12 --python-platform "$arch-unknown-linux-gnu" \
    --only-binary :all: --no-annotate --no-header --no-emit-index-url --no-emit-find-links \
    -o "runs/$arch.txt" runs/space/pyproject.toml
done
cmp runs/x86_64.txt runs/aarch64.txt
```

## Release on GitHub, Hugging Face and PyPI

Pull requests build both wheels and source distributions. CI runs `twine check --strict` on all four files, so each package needs a readable project description. The [Gym package description](pyproject.toml) has a short example that runs outside the checkout. The [Prime README](integrations/prime/README.md) supplies the client description. Use absolute links in both.

In **Actions → Gym release → Run workflow**, select `main` and leave both publishing inputs off. This [preview](.github/workflows/publish.yml) builds both Python packages, [stages three Hub folders](docs/training.md#hugging-face-datasets) from the installed wheel, and grades the Docker Space. It creates a GitHub Actions artifact. Nothing goes to the Hub or PyPI.

### One-time setup

Create two datasets and a blank Docker Space. Start private for the first hosted check. Each repo needs an initial commit. A README and `.gitattributes` are fine. The sync stops before writing if a repo contains unrelated files. All three exports include the [MIT license](LICENSE).

Create the GitHub environment `huggingface`, restrict deployments to `main` and add these variables.

| Variable | Hub repo | Example ID |
| --- | --- | --- |
| `HF_ENVIRONMENT_ID` | Dataset with Harbor and OpenEnv tasks | `OWNER/openclaw-gym` |
| `HF_TRANSITIONS_ID` | Dataset with SQLite decisions | `OWNER/openclaw-gym-sqlite` |
| `HF_SPACE_ID` | Docker Space | `OWNER/openclaw-practice` |

In each Hub repo’s settings, add a GitHub Actions [trusted publisher](https://huggingface.co/docs/hub/trusted-publishers) with write access for that repo. Match `repository=vincentkoc/openclaw-gym`, `branch=main` and `workflow=publish.yml`. No stored Hub token is needed.

For PyPI, create the GitHub environment `pypi` and restrict deployments to `main`. Configure a [trusted publisher](https://docs.pypi.org/trusted-publishers/) for each package, `openclaw-gym` and `openclaw-gym-prime`, with owner `vincentkoc`, repository `openclaw-gym`, workflow `publish.yml` and environment `pypi`. The publishing jobs use OIDC. Do not add a PyPI token secret.

Register new projects one at a time. PyPI allows only one pending publisher with that exact configuration. Register Gym's pending publisher and run with `publish_pypi` on and `pypi_projects=gym`. Once Gym exists, register Prime's pending publisher and run with `pypi_projects=prime`. Existing projects can share the trusted publisher configuration. Use `both` after both projects exist.

### Publish a version

1. Download the preview artifact. Check `REVISION`, run `sha256sum -c SHA256SUMS` (`shasum -a 256 -c SHA256SUMS` on macOS) and inspect `openclaw-gym-hub.zip`.
2. When approved, tag that commit with the Gym version (for example `v1.0.0`). Attach **all seven files inside** the artifact to the GitHub release and publish it.
3. Run the workflow on the same `main` commit with `publish` on for Hugging Face, `publish_pypi` on for PyPI, or both. Each publisher checks the exact tag, commit, seven-file inventory and rebuilt asset hashes against the release. The two inputs are independent and default to off.

Hugging Face updates each repo and reads back the exact files. For a public Space, try `openclaw-gym hf play --space OWNER/openclaw-practice`. PyPI requires a stable GitHub release. It checks both projects before any upload and again immediately before each package's upload. Only exact existing filenames, hashes and sizes are omitted. Yanked, unexpected or conflicting files stop publication. Each package uses its own publishing job. Prime runs first when both need files. A complete release is a clean no-op. The Hub ZIP, revision and checksums are never sent to PyPI. Verify both package versions and all four file hashes on PyPI after publishing.

### Recover a partial PyPI upload

Keep the original release and its assets unchanged. After reviewing a workflow repair on `main`, select that branch in **Gym release**. Turn `publish_pypi` on and leave `publish` off. Choose `gym`, `prime` or `both` for `pypi_projects`. Set `pypi_recovery` to a JSON object containing the stable release `tag`, its original 40-character `revision`, and the approved SHA256 of its `SHA256SUMS` file in `sha256`.

Recovery downloads the seven original GitHub release assets. It runs the verification code from the selected `main` commit without rebuilding or executing release code. The tag, revision, manifest hash, every manifest entry and every GitHub asset digest must agree. Recovery cannot publish to Hugging Face. Only a 404 means a PyPI version is absent. Other registry errors stop the run. Existing exact files are preserved and only missing distributions are uploaded. No `skip-existing` override is used.

If a pending publisher created only one project, confirm that project's files before registering the other pending publisher. Select the individual project until its bootstrap is complete. Do not rerun a failed upload without reconciling the registry state.

Use the preview from Actions for the release. The SQLite version affects the scores and the archive hash.

The three writes are separate. Check the printed commit URLs before retrying a partial sync. The workflow never deletes files or changes visibility.
