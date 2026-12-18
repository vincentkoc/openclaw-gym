![Vista cenital de una langosta que recorre un laberinto de madera en busca de una pera](../../docs/openclaw-gym.jpg)

# OpenClaw Gym

Entrena agentes de [OpenClaw](https://github.com/openclaw/openclaw) en Python y evalúa los cambios que hacen.

[![Python 3.12+](../../docs/badges/python.svg)](../../pyproject.toml) [![Harbor 0.27.0](../../docs/badges/harbor.svg)](../../pyproject.toml) [![Patrocina a Vincent en GitHub](../../docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Español** · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

OpenClaw Gym es un entorno de aprendizaje por refuerzo. Tu política elige qué herramienta invocar a continuación y un evaluador comprueba el resultado.

**50 000 mensajes y un solo índice.** ¿Qué índice crearías para obtener los 20 mensajes sin leer más recientes de un buzón? El mejor índice para buscar por remitente puede sacar un cero en esta consulta.

## Pruébalo sin Docker

Ejecuta estos comandos desde la raíz del repositorio con Python 3.12 o posterior. No necesitas un modelo ni una clave de API.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

El [programa de entrenamiento](../../src/openclaw_gym/examples/sqlite.py) prueba cinco índices para dos tipos de búsqueda: por buzón y por remitente. Tras 20 episodios, conserva el índice con la mayor recompensa media para cada tipo. A continuación, el agente lee [la consulta](../../src/openclaw_gym/examples/inbox/environment/query.sql) y escribe una migración para una bandeja de entrada nueva.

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

Gym simula el acceso a los archivos, pero [SQLite ejecuta la consulta](../../src/openclaw_gym/examples/inbox/environment/workload.py) antes y después de crear el índice. La recompensa es la proporción de pasos de la consulta que se ahorran, siempre que se obtengan las mismas 20 filas en el mismo orden. El número de pasos depende de la versión de SQLite y no incluye la creación del índice.

## Prueba el índice equivocado

Haz la búsqueda por buzón con el índice de remitente, luego con un índice solo de fecha y, por último, con el que la política aprendió a elegir.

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

Con el último índice, SQLite recorre un único buzón desde los mensajes más recientes y se detiene al encontrar 20 coincidencias.

## Ejecútalo con OpenClaw

Instala npm y Docker Compose v2 en Linux o macOS. La primera ejecución descarga el paquete y la imagen de la tarea. OpenClaw lee la consulta y escribe la migración. [Harbor](https://github.com/harbor-framework/harbor) evalúa el archivo en un contenedor. Usa un directorio de salida nuevo para cada ejecución.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**Mantén las trazas en privado.** [Revisa cada decisión](../../docs/training.md#collect-and-replay-runs) o [escribe tu propia política](../../docs/training.md#supply-a-policy). Usa las [ejecuciones de referencia](../../docs/evaluation.md) solo para evaluar, nunca para entrenar.

[Gymnasium](../../docs/training.md#gymnasium) · [Hugging Face](../../docs/training.md#hugging-face-datasets) · [Prime Intellect](../../integrations/prime/README.md) · [Ejemplos](../../examples) · [Cómo contribuir](../../CONTRIBUTING.md)
