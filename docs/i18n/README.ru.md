![Вид сверху на омара, который пробирается по деревянному лабиринту к груше](../../docs/openclaw-gym.jpg)

# OpenClaw Gym

Обучайте агентов [OpenClaw](https://github.com/openclaw/openclaw) на Python и оценивайте изменения, которые они вносят.

[![Python 3.12+](../../docs/badges/python.svg)](../../pyproject.toml) [![Harbor 0.27.0](../../docs/badges/harbor.svg)](../../pyproject.toml) [![Поддержать Винсента на GitHub](../../docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · **Русский**

OpenClaw Gym — среда для обучения с подкреплением. Ваша стратегия выбирает, какой инструмент вызвать следующим, а программа проверки оценивает результат.

**50 000 писем и всего один индекс.** Какой индекс вы создадите, чтобы найти в почтовом ящике 20 самых свежих непрочитанных писем? Лучший индекс для поиска по отправителю здесь может получить ноль баллов.

## Попробуйте без Docker

Выполните эти команды в корневом каталоге репозитория с Python 3.12 или новее. Модель и ключ API не нужны.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

[Программа обучения](../../src/openclaw_gym/examples/sqlite.py) проверяет пять индексов для двух видов поиска: по почтовому ящику и по отправителю. После 20 эпизодов она выбирает для каждого вида поиска индекс с наибольшим средним вознаграждением. Затем агент читает [запрос](../../src/openclaw_gym/examples/inbox/environment/query.sql) и пишет скрипт миграции для нового набора писем.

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

Gym имитирует работу с файлами, но [SQLite выполняет запрос](../../src/openclaw_gym/examples/inbox/environment/workload.py) до и после создания индекса. Вознаграждение равно доле сэкономленных шагов выполнения запроса, только если он возвращает те же 20 строк в том же порядке. Число шагов зависит от версии SQLite и не учитывает создание индекса.

## Попробуйте неподходящий индекс

Для поиска по почтовому ящику сначала используйте индекс по отправителю, затем индекс только по дате и наконец тот, который стратегия научилась выбирать.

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

С последним индексом SQLite просматривает только один ящик, начиная с самых новых писем, и останавливается после 20 совпадений.

## Запуск с OpenClaw

Установите npm и Docker Compose v2 в Linux или macOS. При первом запуске загружаются пакет и образ задачи. OpenClaw читает запрос и записывает скрипт миграции. [Harbor](https://github.com/harbor-framework/harbor) оценивает файл в контейнере. Для каждого запуска выбирайте новый каталог вывода.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**Не публикуйте трассировки.** [Разберите каждое решение](../../docs/training.md#collect-and-replay-runs) или [напишите свою стратегию](../../docs/training.md#supply-a-policy). Используйте [запуски бенчмарков](../../docs/evaluation.md) только для оценки, а не для обучения.

[Gymnasium](../../docs/training.md#gymnasium) · [Hugging Face](../../docs/training.md#hugging-face-datasets) · [Prime Intellect](../../integrations/prime/README.md) · [Примеры](../../examples) · [Как внести вклад](../../CONTRIBUTING.md)
