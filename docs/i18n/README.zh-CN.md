![俯瞰一只龙虾穿过木制迷宫，向一颗梨爬去](../../docs/openclaw-gym.jpg)

# OpenClaw Gym

用 Python 训练 [OpenClaw](https://github.com/openclaw/openclaw) 智能体，根据它实际做出的更改评分。

[![Python 3.12+](../../docs/badges/python.svg)](../../pyproject.toml) [![Harbor 0.27.0](../../docs/badges/harbor.svg)](../../pyproject.toml) [![在 GitHub 上赞助 Vincent](../../docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

OpenClaw Gym 是一个强化学习环境。你的策略决定下一步调用哪个工具，评分器则检查执行结果。

**5 万封邮件，只能建一个索引。** 要找出某个邮箱里最新的 20 封未读邮件，你会建什么索引？按发件人查询时表现最好的索引，在这里可能得零分。

## 不用 Docker，先试一试

在仓库根目录下用 Python 3.12 或更高版本运行以下命令。无需模型或 API 密钥。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

[训练程序](../../src/openclaw_gym/examples/sqlite.py)分别针对按邮箱和按发件人查询的场景测试五种索引。经过 20 轮训练后，它为每种查询保留平均奖励最高的索引。随后，智能体读取 [SQL 查询](../../src/openclaw_gym/examples/inbox/environment/query.sql)，为新的收件箱编写数据库迁移脚本。

```text
read query.sql
  SELECT id, subject
  FROM messages
  WHERE mailbox_id = ? AND unread = 1
  ORDER BY received_at DESC
  LIMIT 20;
write out/index.sql
  CREATE INDEX lookup ON messages(mailbox_id, received_at);
157,139 -> 361 SQLite VM steps
20 rows unchanged, reward 0.9977
```

Gym 模拟文件读写，但建立索引前后，[SQLite 都会实际执行查询](../../src/openclaw_gym/examples/inbox/environment/workload.py)。只有返回的 20 行数据及其顺序都不变，才能按节省的查询步数占原步数的比例获得奖励。步数因 SQLite 版本而异，不计入创建索引的开销。

## 试试选错索引会怎样

对同一个按邮箱查询的任务，先用发件人索引，再用仅包含日期的索引，最后用策略学会选择的索引。

```python
import asyncio
from openclaw_gym.examples import sqlite

best = sqlite.winners(asyncio.run(sqlite.train()))
for index in (best["sender"], "received_at", best["mailbox"]):
    env = sqlite.episode("mailbox")
    agent = sqlite.policy({"mailbox": index})
    result = asyncio.run(env.rollout(agent))
    print(f"{index:<25} {result.reward:.4f}")
```

```text
sender_id, received_at    0.0000
received_at               0.9419
mailbox_id, received_at   0.9977
```

最后一个索引让 SQLite 只需按时间从新到旧扫描一个邮箱，找到 20 条匹配记录即可停止。

## 使用 OpenClaw 运行

在 Linux 或 macOS 上安装 npm 和 Docker Compose v2。首次运行会下载软件包和任务镜像。OpenClaw 读取查询并写入迁移脚本，[Harbor](https://github.com/harbor-framework/harbor) 在容器中对该文件评分。每次运行请使用新的输出目录。

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**请勿公开运行轨迹。** 你可以[逐步查看决策](../../docs/training.md#collect-and-replay-runs)，也可以[编写自己的策略](../../docs/training.md#supply-a-policy)。[基准测试的运行记录](../../docs/evaluation.md)仅用于评估，切勿用于训练。

[Gymnasium](../../docs/training.md#gymnasium) · [Hugging Face](../../docs/training.md#hugging-face-datasets) · [Prime Intellect](../../integrations/prime/README.md) · [示例](../../examples) · [贡献指南](../../CONTRIBUTING.md)
