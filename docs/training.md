# Train with OpenClaw

Start with the [inbox example](../README.md#try-it-without-docker). A policy tells the agent what to do next. A trainer uses the final score to improve that policy.

Try [computer use](#drive-a-browser-from-a-screenshot), [learn from a Dataset](#learn-from-hugging-face-rows) or [make preference pairs](#build-preference-pairs). All three examples run locally without a model or Docker.

## Drive a browser from a screenshot

Can a policy submit the right count without reading the page markup? The [computer use example](../examples/computer_use.py) renders Gym’s practice inventory on a [local page](../examples/fruit.html) in an offline Chrome tab. The policy looks for gold pixels in a screenshot. It can click the pears one by one or type the total.

![The local inventory form shows three pears, a lime and a kiwi, with a count field and a Save count button.](computer-use.png)

Use an installed copy of Google Chrome and pip 25.1 or later. From the checkout, run either policy.

```sh
python -m pip install --group browser .
python examples/computer_use.py --mode click --screenshot runs/shelf.png
python examples/computer_use.py --mode type --seed 42
```

Add `--show` to watch. Chrome handles the mouse and keyboard events in a fresh profile with an 840 × 412 viewport. Gym’s simulated write tool submits the saved number to the grader. Both commands should report `submitted 3 · reward 1.0`. Replace `pears(png)` with your own detector or change `--seed` to shuffle the cards.

## Learn from Hugging Face rows

Is one index good enough for both searches? [Learn two policies](../examples/learn_index.py) from 60 synthetic decisions in a local Hugging Face Dataset. The script joins each index choice to its final reward by episode ID. One policy picks the best index overall. The other chooses an index for each kind of query. Gymnasium tests both on a fresh inbox.

```sh
python -m pip install '.[gymnasium,huggingface]'
python examples/learn_index.py
```

In one run the shared index favored sender searches. The mailbox reward rose from 0 to 0.9977 when the policy could pick a different index. The sender reward stayed at 0.9964. SQLite versions can affect scores.

## Build preference pairs

The [preference example](../examples/preferences.py) uses only synthetic training rewards. For each query, it pairs the best index with every strictly lower-scoring choice. Ties stay out. Each JSON line contains a `prompt`, a `chosen` statement and a `rejected` statement in [TRL’s preference format](https://huggingface.co/docs/trl/dataset_formats#preference).

```sh
python examples/preferences.py --output runs/index-pairs.jsonl
```

Inspect the pairs with the Hugging Face extra. This is a small format example with two distinct prompts. No training job starts.

```python
from datasets import load_dataset

pairs = load_dataset("json", data_files="runs/index-pairs.jsonl", split="train")
print(pairs[0])
```

## Learn from a grade

The [inbox trainer](../src/openclaw_gym/examples/sqlite.py) keeps a table of rewards. It tries each index on two synthetic inboxes of 8,000 messages per query type. Only the last step earns a reward. A failed run has no grade, so training stops. A valid zero counts toward the average.

Try a smaller action set. What would the policy pick if every index had to fit in one column?

```python
import asyncio
from openclaw_gym.examples import sqlite

scores = asyncio.run(sqlite.train())
single = {
    search: {key: score for key, score in row.items() if "," not in key}
    for search, row in scores.items()
}
choices = sqlite.winners(single)
print(choices)
agent = sqlite.policy(choices)
for search in choices:
    end = asyncio.run(sqlite.episode(search).rollout(agent))
    print(search, end.reward)
```

Expect `mailbox_id` for mailbox searches and `sender_id` for sender searches. The agent reads `query.sql` to choose between them. The new inbox has 50,000 messages. The [grader](../src/openclaw_gym/examples/inbox/environment/workload.py) accepts only the five listed migrations. It never runs arbitrary SQL from the agent.

To try your choices [with OpenClaw](../README.md#run-it-with-openclaw), keep the same Python session and tarball.

```python
import openclaw_gym as gym

result = asyncio.run(
    gym.run(
        sqlite.plan(),
        policy=agent,
        tasks_dir=sqlite.TASKS,
        package="openclaw-2026.11.5.tgz",
        output="runs/single",
    )
)
for trace in result.traces():
    print(trace.final.reward, trace.outcome.status)
```

## Tune how much OpenClaw reads

How many lines of a build log should the agent read to find the first failing test? A short read keeps the next request small. If it misses the failure, the agent needs another turn.

[Install the pinned OpenClaw package](../CONTRIBUTING.md#check-the-native-bridge) on an isolated worker, then run the [experiment](../tests/native_read_limit.py).

```sh
python tests/native_read_limit.py "$GYM_PREFIX/node_modules/openclaw"
```

The script runs 14 local episodes without a model or Docker. It tries 4, 16 and 64 lines and the default read on two synthetic logs. It picks the setting with the fewest total request bytes, then compares it with the default on three new logs. Every run must write the correct test name.

In one run, 16 lines won. Across the three new logs, OpenClaw sent 251,846 bytes instead of 281,173. The failure 39 lines into the last search needed a second read, so that case alone grew by 25%. These totals include repeated history. Measuring billed tokens would require actual provider usage.

## Supply a policy

For a minimal tool example, `openclaw-gym demo` counts pears in a file. Try `openclaw-gym demo --count 0` to write the wrong answer. Here's how to change the write action in Python.

```python
import asyncio
import openclaw_gym as gym


def write_zero(request):
    reply = gym.practice(request)
    if reply["output"][0].get("name") == "write":
        return gym.practice_action("write", count=0)
    return reply


for policy in (write_zero, gym.practice):
    frame = asyncio.run(gym.demo().rollout(policy))
    print(frame.reward)
```

Expect `0.0` and then `1.0`. Each call to `gym.demo()` gives you a fresh [in-memory episode](../examples/offline.py). The simulation saves no trace.

A policy takes one request in the OpenAI Responses format and returns a completed response as a Python dictionary. Use an async function for model calls so Gym can cancel them at the deadline. The built-in `gym.practice` only handles fruit counting.

For a [gateway](evaluation.md#connect-a-gateway), pass `gym.ResponsesPolicy(endpoint, token)` directly. Wrapping it in a function disables receipt checks. Give each trial its own gateway policy in a dictionary keyed by trial ID. Only the CLI reads numbered tokens from the environment.

## Step through an episode

Use `gym.make` when your trainer needs to inspect each request before choosing an action. The first `reset` starts Harbor.

```python
import asyncio
import openclaw_gym as gym


async def play():
    env = gym.make(
        gym.Manifest.practice(),
        package="openclaw-2026.11.5.tgz",
        output="runs/steps",
    )
    async with env:
        frame = await env.reset()
        while frame.observation is not None:
            frame = await env.step(gym.practice(frame.observation))
    gym.Trace.capture(env).save("runs/steps/trace.json")
    assert frame.info is not None
    print(frame.reward, frame.info.status)


asyncio.run(play())
```

While the agent works, `frame.observation` holds the next request. At the end it becomes `None`. Check the flags before using a reward.

| State | Reward | Flag |
| --- | --- | --- |
| Waiting for an action | `0.0` | Neither |
| Graded | The selected score, including zero | `terminated` |
| Interrupted or failed | `None` | `truncated` |

`frame.done` means either flag is true. The final `frame.info` holds the outcome and raw rewards. The context manager waits for shutdown. Save the trace before the next reset. If cleanup is uncertain, [check the worker](evaluation.md#check-shutdown) before continuing.

Use one consumer per episode. For multiple trials, pass `trial_id=` to `gym.make`. To cancel a policy during sampling, use `await env.rollout(policy)`. In a notebook, replace `asyncio.run(play())` with `await play()`.

## Bring your own task and model

A plan records the tasks, model, OpenClaw package and limits for a run. Build one in Python or use `openclaw-gym init --output training.json` to edit a copy of the practice plan.

```python
import openclaw_gym as gym

sample = gym.Manifest.practice()
plan = gym.Manifest.training(
    trials=sample.trials,
    openclaw=sample.openclaw,
    limits=sample.limits,
    model=gym.Model(
        provider="local",
        requested="my-model",
        resolved=None,
        thinking="off",
        service_tier=None,
    ),
)
plan.save("training.json", indent=2)
```

Replace the example model and limits before you connect a provider. Use `resolved=None` for an unknown snapshot. Use `gym.Package` for a different build, `gym.Limits` for budgets and `gym.Prices` for `usd_per_million`. Omit prices if you lack any of the three rates. Keep credentials out of the plan.

Put each trusted, single-instruction CPU task under `tasks/ORG/NAME`. Match `ORG/NAME` in its `task.toml`. The [plan example](../examples/local_plan.py) pins each task's contents and resources in the order you give.

```sh
python examples/local_plan.py --template training.json --output pinned.json \
  tasks/my-org/first tasks/my-org/second
openclaw-gym validate pinned.json --tasks-dir tasks --package openclaw-2026.11.5.tgz
```

Use the same `tasks_dir="tasks"` with `gym.validate`, `gym.make` and `gym.run`. Supply your own policy for these tasks. Keep registry tasks and held-out benchmarks in [evaluation plans](evaluation.md).

<details>
<summary>Build and check the plan in Python</summary>

```python
import asyncio
import openclaw_gym as gym

plan = gym.Manifest.load("training.json")
task = gym.TaskRef.from_local("tasks/my-org/first", reward_key="reward")
plan = plan.with_trials(gym.TrialSpec(id="first", task=task))
print(asyncio.run(gym.validate(plan, tasks_dir="tasks")))
```

Choose an existing grader metric for `reward_key`. `plan.with_trials` checks the new IDs, split and resources. Use `plan.trial("first")` to select one trial. You can omit the ID for a single trial.

Validation checks the local tasks and installed Harbor version. Pass `package=` to check the OpenClaw tarball too. Validation starts no containers. It cannot establish runtime limits, the served model or the bill.

</details>

## Collect and replay runs

After the [OpenClaw inbox run](../README.md#run-it-with-openclaw), inspect each tool decision and the terminal reward.

```python
from openclaw_gym import Trace

trace = Trace.load("runs/inbox/0001.json")
for step in trace.transitions():
    action = step["action"]["output"][0]
    print(action.get("name", "finish"), step["reward"])
```

The read and write each score zero. The final message ends the episode and carries the grade.

[Collect two episodes](../examples/collect.py) with the built-in policy. Replay the first trace to check the result.

```sh
python examples/collect.py --package openclaw-2026.11.5.tgz --output runs/pair
openclaw-gym replay runs/pair/0001.json
```

Replay reports four frames. The script saves `0001.json` and `0002.json` plus three training rows per trial in `practice-1.jsonl` and `practice-2.jsonl`. Keep these files private.

To export an existing trace without another run, use `openclaw-gym export TRACE --output rows.jsonl`.

Gym checks each graded episode for duplicate response IDs and inconsistent token counts before exporting any rows. You can replay an older Prime trace with conflicting receipts to investigate it. Both JSONL and Hugging Face exports reject it. Local policies can still omit provider accounting.

- `gym.run` runs trials in order. `result.trace_paths` lists the saved files. `result.traces()` loads one at a time.
- Check `result.ok`. A truncation or uncertain cleanup makes it false. Gym stops on policy failure, uncertain cleanup or a truncated custom policy. The practice policy can continue after other truncations.
- Cancellation waits for the driver and saves the available outcome. The Python caller owns logs and signals. The CLI writes `runner.log` and [reports an exit code](evaluation.md#read-the-result).

<details>
<summary>What is in each training row?</summary>

`trace.transitions()` yields independent `openclaw-gym/transition-v1` rows. Each contains the request, action, next request, reward, end flags, timing, usage and attempt ID. The final row adds the episode, tool timings and outcome.

An unanswered request has no row. An interrupted action can have both a next request and `truncated=True`. Check the outcome and the action before you train on a row. `trace.export(path)` writes to a new private JSONL file. Both methods reject evaluation traces.

`trace.replay()` yields the original requests and final frame offline. `trace.final` gives the result directly. `trace.summary()` omits prompts, actions, model names, raw tool output and error details. Use non-sensitive trial IDs.

</details>

## Gymnasium

After `import gymnasium` and `import openclaw_gym as gym`, try `gymnasium.make("openclaw_gym.gymnasium:OpenClaw-v0", episode=gym.demo())` offline. The [example](../examples/gymnasium_loop.py) uses a Harbor episode to save a trace.

```sh
python -m pip install '.[gymnasium]'
python examples/gymnasium_loop.py --package openclaw-2026.11.5.tgz --output runs/gym
```

Expect `1.0 graded` and `runs/gym/trace.json`. Give each environment its own episode.

- One step submits one response. The spaces hold variable-length dictionaries. They support neither numeric flattening nor vector batching. A sampled action is a synthetic final message.
- The seed controls Gymnasium randomness only. Agent deadlines continue while your policy samples. Reset and close wait for the previous driver.
- An empty observation marks the end. If `info["reward_known"]` is false, ignore the `0.0` placeholder. The trace retains `None`. Check `episode.outcome` if reset fails before the first step.

## Hugging Face Datasets

To **try the SQLite trainer's decisions**, stage the examples in a new directory.
This runs locally. It needs no model, Docker daemon, Hub account or saved trace.

```sh
python -m pip install '.[huggingface]'
openclaw-gym hf bundle --output runs/hf
```

| Directory | Hub type | Contents |
| --- | --- | --- |
| `runs/hf/environment` | RL environment dataset | [Harbor tasks](#share-a-harbor-task) for fruit counting and SQLite indexing, with a registry for both |
| `runs/hf/transitions` | Parquet dataset | 60 decisions from 20 synthetic training episodes, including the choices that scored poorly |
| `runs/hf/space` | Docker Space | [Playable fruit count](#build-an-openenv-space) with the OpenEnv server and client |

Each directory stands alone. The [release workflow](../CONTRIBUTING.md#release-on-github-hugging-face-and-pypi)
syncs them to three Hub repos. Keep the parent directory and your private runs off the Hub.
For [Gymnasium](#gymnasium), install the Gym wheel with its `gymnasium` extra.
The [Prime client](../integrations/prime/README.md) has its own wheel and needs a separate Python environment.

```python
from datasets import load_dataset

rows = load_dataset("runs/hf/transitions", split="train")
for start in range(0, len(rows), 3):
    write, finish = rows[start + 1], rows[start + 2]
    print(write["query_family"], write["content"].strip(), round(finish["reward"], 3))
```

Use `await inbox_dataset()` from `openclaw_gym.huggingface` for the same rows in memory.
The teaching policy tries every index on two 8,000-row inboxes. The 50,000-row
inbox used to test the learned policy is separate.

### Export your own training runs

To train on **decisions**, export a trace from the README. The [inspection script](../examples/dataset.py) prints only trial IDs, steps, rewards and end flags.

```sh
python -m pip install '.[huggingface]'
python examples/dataset.py runs/inbox/0001.json
openclaw-gym export runs/inbox/0001.json --format huggingface --output runs/inbox/dataset
```

```python
from datasets import load_from_disk

rows = load_from_disk("runs/inbox/dataset")
assert list(rows["reward"])[:2] == [0.0, 0.0]
assert 0 < rows[2]["reward"] < 1
assert rows[2]["terminated"] and rows[2]["episode"]["outcome"]["reward_valid"]
```

For several traces, use `as_dataset(traces)` or `save_dataset(traces, path)` from `openclaw_gym.huggingface`. Both build the batch in memory and reject empty or evaluation data. The writer creates a new private directory. It uploads nothing.

JSON columns preserve tool and response formats. Rewards and usage can be null. Only the final row carries the episode. For token IDs, loss masks and log probabilities, use the [Prime renderer](../integrations/prime/README.md#train-with-the-prime-renderer).

## Build an OpenEnv Space

To share a **playable exercise**, build a Docker Space. The client can read the list, submit a count and finish. The server chooses the paths and runs one session at a time.

```sh
python -m pip install '.[openenv]'
openclaw-gym hf space --output runs/space
openclaw-gym hf validate runs/space
docker build -t openclaw-practice runs/space
docker run --rm --init --cpus 2 --memory 4g -p 127.0.0.1:8000:8000 openclaw-practice
```

`hf validate` runs OpenEnv's static checks and compares its source digest with a fresh export from the installed Gym package. Run it before customizing the Space. It exits with an error on a failed check or changed source. A clean export can still show `"sdk_verdict": "warn"`. See `sdk_skipped` for the checks OpenEnv left out. This step never builds or runs the image.

In another terminal with the same virtual environment, run `openclaw-gym hf play`. Expect `{"status": "graded", "reward": 1.0}`. Use `--port PORT` for a different local port. For an existing public deployment, use `openclaw-gym hf play --space OWNER/NAME`.

The build downloads pinned Python packages and verifies the OpenClaw tarball. Each episode has 150 seconds including grading. See the [client](../src/openclaw_gym/space_assets/client.py) for the three actions. For full model requests and saved traces, use the [Harbor worker](#hugging-face-openenv).

## Share a Harbor task

To share the **task and grader**, create a Hugging Face Hub dataset. These commands work offline with the base install. They stage the fruit-count task and load a private copy.

```sh
openclaw-gym hf dataset --output runs/hub
openclaw-gym hf load runs/hub --output runs/local
openclaw-gym validate runs/local/practice.json --tasks-dir runs/local/tasks
```

Only `runs/hub` contains the dataset card and five task files intended for publication. Review that directory before uploading anything. Keep run directories, traces and evaluation tasks private. Harbor reads `runs/hub/tasks`. OpenEnv discovers the task with `openenv.harbor.tasks.resolve_task_dirs("runs/hub")`.

For an existing Hub dataset, install `.[huggingface]`. Set `REPO` to the dataset ID and `REVISION` to the full 40-character commit SHA. Use a fresh destination.

```sh
openclaw-gym hf load "$REPO" --revision "$REVISION" --output runs/from-hub
```

To run the SQLite example from the bundle, select `--task inbox`. This also works
with a pinned Hub repository. The CLI learns the index choices locally, then
uses OpenClaw and Harbor to test the winning policy on a fresh inbox.

```sh
openclaw-gym hf load runs/hf/environment --task inbox --output runs/sql
openclaw-gym run runs/sql/practice.json --tasks-dir runs/sql/tasks \
  --package openclaw-2026.11.5.tgz --output runs/sql-episode
```

The loader accepts only the exact installed practice files. It checks their bytes before reading task configuration and ignores remote plans. To run your local copy with Harbor, use the new plan and its task directory.

```sh
openclaw-gym run runs/local/practice.json \
  --tasks-dir runs/local/tasks --package openclaw-2026.11.5.tgz \
  --output runs/hub-episode
```

In Python, import `export_space`, `export_practice` or `load_practice` from `openclaw_gym.hub`. Give the loader a local `Path` or a Hub ID and `revision=`. It returns a `Manifest`.

## Hugging Face OpenEnv

To send **full model responses**, start the Harbor worker on a trusted, isolated host. Keep its loopback port private. Any process with access can see requests and control the episode.

```sh
python -m pip install '.[openenv]'
python -m openclaw_gym.openenv examples/practice.json \
  --package openclaw-2026.11.5.tgz --output runs/openenv --port 8000
```

In another terminal on the same host, run `python examples/openenv_client.py --port 8000`. The [client](../examples/openenv_client.py) checks the plan digest on reset. Expect `1.0 graded` and `runs/openenv/<attempt>/trace.json`. Stop the worker with Ctrl-C after the client closes.

The worker accepts one session at a time. Each reset starts a fresh attempt. Seeds and episode IDs cannot change the task or seed the model. The client sends a completed Responses object for each request. Check `terminated`, `truncated` and `outcome`. A failure can leave a null reward even on reset.

Reset and disconnect close the prior attempt. If the connection drops, check the trace and [project cleanup](evaluation.md#check-shutdown). A missing trace leaves the result unknown.

For Python, wrap the episode in `OpenClawEnvironment` from `openclaw_gym.openenv`. Call `reset()`, then `step(OpenClawAction(response=reply))` and always `close()`.

Run [Prime Intellect Verifiers](../integrations/prime/README.md) in a separate environment on the same host. Its MCP dependency conflicts with Harbor.
