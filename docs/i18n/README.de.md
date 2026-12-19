![Ein Hummer auf dem Weg zu einer Birne in einem hölzernen Labyrinth, von oben gesehen](../../docs/openclaw-gym.jpg)

# OpenClaw Gym

Trainiere [OpenClaw](https://github.com/openclaw/openclaw)-Agenten in Python und bewerte, was sie tatsächlich ändern.

[![Python 3.12+](../../docs/badges/python.svg)](../../pyproject.toml) [![Harbor 0.27.0](../../docs/badges/harbor.svg)](../../pyproject.toml) [![Vincent auf GitHub unterstützen](../../docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · **Deutsch** · [Русский](README.ru.md)

## Braucht der Agent `ls`, um ein Webformular zu reparieren?

Im [ShellBench-Beispiel](../evaluation.md#compare-two-tool-sets) löste `qwen3-coder:30b` dieselbe Aufgabe zweimal. Mit `ls` brauchte der Agent 14 Modellanfragen, ohne `ls` nur 7. Das ist ein einzelnes Versuchspaar. Über `exec` konnte er weiterhin Dateien auflisten.

Mit der [Terminal-Bench-Anleitung](../../README.md#check-a-terminal-bench-task) prüfst du eine feste Aufgabenversion in Harbor. Verwende Benchmarks und ihre Aufzeichnungen nur für die Auswertung.

[Browser per Screenshot steuern](../training.md#drive-a-browser-from-a-screenshot) · [Aus Abfragen lernen](../training.md#learn-from-hugging-face-rows) · [Präferenzpaare erstellen](../training.md#build-preference-pairs)

## Ohne Docker ausprobieren

Führe diese Befehle mit Python 3.12 oder neuer im Stammverzeichnis des Repositorys aus. Du brauchst weder ein Modell noch einen API-Schlüssel.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

## Beispiel: Einen SQLite-Index auswählen

**50.000 Nachrichten, ein einziger Index.** Welchen Index würdest du anlegen, um die 20 neuesten ungelesenen Nachrichten eines Postfachs abzurufen? Der beste Index für die Suche nach Absender kann hier null Punkte bringen.

Das [Trainingsprogramm](../../src/openclaw_gym/examples/sqlite.py) testet fünf Indizes für zwei Arten von Suchanfragen: nach Postfach und nach Absender. Nach 20 Episoden behält es für jede Suchart den Index mit der höchsten durchschnittlichen Belohnung. Der Agent liest dann [die Abfrage](../../src/openclaw_gym/examples/inbox/environment/query.sql) und schreibt ein Migrationsskript für einen neuen Posteingang.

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

Gym simuliert die Dateizugriffe, aber [SQLite führt die Abfrage aus](../../src/openclaw_gym/examples/inbox/environment/workload.py), einmal vor und einmal nach dem Anlegen des Index. Die Belohnung entspricht dem Anteil der eingesparten Abfrageschritte, sofern dieselben 20 Zeilen in derselben Reihenfolge zurückkommen. Die Schrittzahl hängt von der SQLite-Version ab. Das Anlegen des Index zählt nicht mit.

## Mit OpenClaw ausführen

Installiere unter Linux oder macOS npm und Docker Compose v2. Beim ersten Durchlauf werden das Paket und das Container-Image für die Aufgabe heruntergeladen. OpenClaw liest die Abfrage und schreibt das Migrationsskript. [Harbor](https://github.com/harbor-framework/harbor) bewertet die Datei in einem Container. Verwende für jeden Durchlauf ein neues Ausgabeverzeichnis.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**Halte die Ablaufprotokolle privat.** [Prüfe jede Entscheidung](../../docs/training.md#collect-and-replay-runs) oder [schreibe deine eigene Policy](../../docs/training.md#supply-a-policy). Nutze [Benchmark-Läufe](../../docs/evaluation.md) nur zur Bewertung, nie zum Training.

[Gymnasium](../../docs/training.md#gymnasium) · [Hugging Face](../../docs/training.md#hugging-face-datasets) · [Prime Intellect](../../integrations/prime/README.md) · [Beispiele](../../examples) · [Mitwirken](../../CONTRIBUTING.md)
