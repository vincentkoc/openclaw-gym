---
pretty_name: OpenClaw Gym fruit count
license: mit
tags:
- rl-environment
- harbor
- openenv
---

# OpenClaw Gym fruit count

This training environment contains one [Harbor](https://github.com/harbor-framework/harbor) task. The agent reads a fruit list and writes the count of pear lines. The verifier awards 1 for the exact count with a single newline and 0 otherwise.

The files under `tasks/fruit-count/` include the original instruction, task definition, container setup and verifier. There are no recorded actions, model traces or evaluation tasks.

## Load a local snapshot

From the dataset root, use an installation of OpenClaw Gym with the HF commands. Choose a fresh output directory.

```sh
openclaw-gym hf load . --output ../fruit-run
openclaw-gym validate ../fruit-run/practice.json --tasks-dir ../fruit-run/tasks
```

For OpenEnv, pass the dataset root to `openenv.harbor.tasks.resolve_task_dirs`. For Harbor, use `tasks/` as the local dataset path. Running the task requires a suitable isolated worker. Discovery does not start an agent.
