# OpenClaw Gym

Run reproducible OpenClaw training and evaluation episodes on [Harbor](https://github.com/harbor-framework/harbor) tasks. Python 3.12 or later is required.

## Validate a plan

From the repository root, in a fresh Python environment, run

```sh
python -m pip install .
openclaw-gym validate examples/practice.json
```

The example selects a synthetic counting task with a non-root agent, a read-only workspace root, and a writable output directory. Harbor's packager hashes the instruction, environment and verifier. To verify the OpenClaw tarball as well, run

```sh
npm pack --ignore-scripts openclaw@2026.11.5
openclaw-gym validate examples/practice.json --package openclaw-2026.11.5.tgz
```

The manifest fixes a serial trial order, unique IDs, per-trial budgets, Harbor version, OpenClaw build and model selection. Set `model.resolved` to `null` when the provider snapshot is unknown. Keep credentials out of plans. The reported manifest digest covers normalized inputs, including trial order.

- Use `bundled` for the included practice task. For `local` tasks, pass `--tasks-dir DIR` containing `ORG/NAME/task.toml` and the rest of each task. Use the Harbor package digest and match the task's declared resources. This version targets CPU tasks with one instruction.
- Keep held-out benchmarks in separate `evaluation` plans. Registry tasks use an immutable Harbor package digest. Validation lists their IDs as pending until Harbor resolves them. Validation alone does not run a task or establish the image, provider snapshot, or billing.
- Never adjust a grader to improve a score. Use fresh output directories and keep raw logs private.

For development, install with `python -m pip install --group dev .` using pip 25.1 or newer. Run `ruff format --check .`, `ruff check .`, `ty check`, and `python -m pytest -q`.
