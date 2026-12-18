![Vue de dessus d’un homard qui traverse un labyrinthe en bois pour atteindre une poire](../../docs/openclaw-gym.jpg)

# OpenClaw Gym

Entraînez des agents [OpenClaw](https://github.com/openclaw/openclaw) en Python et évaluez les changements qu’ils apportent.

[![Python 3.12+](../../docs/badges/python.svg)](../../pyproject.toml) [![Harbor 0.27.0](../../docs/badges/harbor.svg)](../../pyproject.toml) [![Soutenir Vincent sur GitHub](../../docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · **Français** · [Deutsch](README.de.md) · [Русский](README.ru.md)

OpenClaw Gym est un environnement d’apprentissage par renforcement pour les agents qui utilisent des outils. Chaque tentative pour accomplir une tâche constitue un épisode. À chaque étape, votre politique choisit l’action suivante en fonction de la tâche et des résultats des appels précédents aux outils. Quand l’agent a terminé, un évaluateur vérifie les changements apportés à l’espace de travail et renvoie une récompense.

Vous pouvez commencer avec une fonction Python et des outils simulés, puis exécuter la même politique avec OpenClaw dans un conteneur. Consultez la trace enregistrée pour voir quels fichiers l’agent a lus, ce qu’il a écrit et quelle note il a obtenue.

## Essayer sans Docker

Exécutez ces commandes à la racine du dépôt avec Python 3.12 ou une version ultérieure. Vous n’avez besoin ni de modèle ni de clé d’API.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

## Exemple : choisir un index SQLite

**50 000 messages et un seul index.** Quel index créer pour retrouver les 20 messages non lus les plus récents d’une boîte mail ? Le meilleur index pour une recherche par expéditeur peut ici obtenir un zéro.

Le [programme d’entraînement](../../src/openclaw_gym/examples/sqlite.py) teste cinq index pour deux types de recherche : par boîte mail et par expéditeur. Après 20 épisodes, il retient pour chaque type l’index qui a obtenu la meilleure récompense moyenne. L’agent lit ensuite [la requête](../../src/openclaw_gym/examples/inbox/environment/query.sql) et écrit un script de migration pour une nouvelle boîte de réception.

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

Gym simule l’accès aux fichiers, mais [SQLite exécute la requête](../../src/openclaw_gym/examples/inbox/environment/workload.py) avant et après la création de l’index. La récompense correspond à la proportion d’étapes d’exécution économisées, à condition que la requête renvoie les mêmes 20 lignes dans le même ordre. Le nombre d’étapes varie selon la version de SQLite et exclut la création de l’index.

## Exécuter avec OpenClaw

Sous Linux ou macOS, installez npm et Docker Compose v2. La première exécution télécharge le paquet et l’image de la tâche. OpenClaw lit la requête et écrit le script de migration. [Harbor](https://github.com/harbor-framework/harbor) évalue ce fichier dans un conteneur. Utilisez un nouveau répertoire de sortie à chaque exécution.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**Gardez les traces d’exécution privées.** [Examinez chaque décision](../../docs/training.md#collect-and-replay-runs) ou [écrivez votre propre politique](../../docs/training.md#supply-a-policy). Réservez les [exécutions de référence](../../docs/evaluation.md) à l’évaluation. Ne les utilisez jamais pour l’entraînement.

[Gymnasium](../../docs/training.md#gymnasium) · [Hugging Face](../../docs/training.md#hugging-face-datasets) · [Prime Intellect](../../integrations/prime/README.md) · [Exemples](../../examples) · [Contribuer](../../CONTRIBUTING.md)
