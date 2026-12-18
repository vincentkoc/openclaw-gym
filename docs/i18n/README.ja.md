![木の迷路を進んで洋梨を目指すロブスターを真上から見た図](../../docs/openclaw-gym.jpg)

# OpenClaw Gym

Python で [OpenClaw](https://github.com/openclaw/openclaw) エージェントを訓練し、実際に加えた変更を採点します。

[![Python 3.12+](../../docs/badges/python.svg)](../../pyproject.toml) [![Harbor 0.27.0](../../docs/badges/harbor.svg)](../../pyproject.toml) [![GitHub で Vincent を支援する](../../docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · **日本語** · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

OpenClaw Gym は強化学習環境です。次にどのツールを呼び出すかは方策が決め、採点プログラムが実行結果を検証します。

**メールは 5 万件。作れるインデックスは 1 つだけ。** あるメールボックスの未読メールを新しい順に 20 件取得するには、どんなインデックスを作りますか？ 送信者別の検索で最適なインデックスでも、ここでは 0 点になることがあります。

## Docker なしで試す

Python 3.12 以降を使い、リポジトリのルートで次のコマンドを実行します。モデルも API キーも不要です。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

[訓練プログラム](../../src/openclaw_gym/examples/sqlite.py)は、メールボックス別と送信者別の 2 種類の検索で 5 つのインデックスを試します。20 エピソードを終えたら、検索の種類ごとに平均報酬が最も高いものを選びます。次に、エージェントが [SQL クエリ](../../src/openclaw_gym/examples/inbox/environment/query.sql)を読み、新しい受信トレイ用のマイグレーションを作成します。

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

Gym はファイル操作を模擬しますが、インデックス作成の前後に [SQLite が実際にクエリを実行します](../../src/openclaw_gym/examples/inbox/environment/workload.py)。同じ 20 行が同じ順序で返った場合に限り、クエリの実行ステップ数を削減できた割合が報酬になります。ステップ数は SQLite のバージョンによって異なり、インデックスの作成処理は含みません。

## 不適切なインデックスを試す

メールボックス別の検索で、送信者用のインデックス、日付だけのインデックス、学習した方策が選んだインデックスの順に試します。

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

最後のインデックスを使うと、SQLite は対象のメールボックスだけを新しい順に走査し、20 件見つかった時点で処理を終えられます。

## OpenClaw で実行する

Linux または macOS に npm と Docker Compose v2 をインストールします。初回はパッケージとタスク用イメージをダウンロードします。OpenClaw がクエリを読み、マイグレーションを書き出します。[Harbor](https://github.com/harbor-framework/harbor) がコンテナ内でそのファイルを採点します。実行ごとに新しい出力ディレクトリを使ってください。

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**実行トレースは非公開にしてください。** [各ステップの判断を確認する](../../docs/training.md#collect-and-replay-runs)ことも、[独自の方策を書く](../../docs/training.md#supply-a-policy)こともできます。[ベンチマークの実行記録](../../docs/evaluation.md)は評価専用です。訓練には使わないでください。

[Gymnasium](../../docs/training.md#gymnasium) · [Hugging Face](../../docs/training.md#hugging-face-datasets) · [Prime Intellect](../../integrations/prime/README.md) · [サンプル](../../examples) · [貢献ガイド](../../CONTRIBUTING.md)
