![나무 미로를 따라 배를 향해 가는 바닷가재를 위에서 본 모습](../../docs/openclaw-gym.jpg)

# OpenClaw Gym

Python으로 [OpenClaw](https://github.com/openclaw/openclaw) 에이전트를 훈련하고 에이전트가 실제로 바꾼 내용을 평가하세요.

[![Python 3.12+](../../docs/badges/python.svg)](../../pyproject.toml) [![Harbor 0.27.0](../../docs/badges/harbor.svg)](../../pyproject.toml) [![GitHub에서 Vincent 후원하기](../../docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · **한국어** · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

OpenClaw Gym은 강화 학습 환경입니다. 정책이 다음에 호출할 도구를 선택하면 채점기가 실행 결과를 확인합니다.

**메일 5만 통에 인덱스는 단 하나.** 특정 메일함에서 읽지 않은 최신 메일 20통을 가져오려면 어떤 인덱스를 만들까요? 보낸 사람별 검색에서 가장 좋은 인덱스도 여기서는 0점을 받을 수 있습니다.

## Docker 없이 시작하기

Python 3.12 이상을 사용해 저장소 루트에서 다음 명령을 실행하세요. 모델이나 API 키는 필요하지 않습니다.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openclaw-gym demo sqlite
```

[훈련 프로그램](../../src/openclaw_gym/examples/sqlite.py)은 메일함별 검색과 보낸 사람별 검색에 각각 인덱스 다섯 가지를 적용해 봅니다. 에피소드 20회가 끝나면 검색 유형별로 평균 보상이 가장 높은 인덱스를 선택합니다. 이어서 에이전트가 [쿼리](../../src/openclaw_gym/examples/inbox/environment/query.sql)를 읽고 새 받은편지함에 적용할 마이그레이션 파일을 작성합니다.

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

Gym은 파일 작업을 모의 실행하지만 인덱스 생성 전후에 [SQLite가 실제로 쿼리를 실행합니다](../../src/openclaw_gym/examples/inbox/environment/workload.py). 동일한 20개 행이 같은 순서로 반환될 때만 쿼리 실행 단계가 줄어든 비율만큼 보상을 받습니다. 단계 수는 SQLite 버전에 따라 다르며 인덱스를 만드는 단계는 제외합니다.

## 맞지 않는 인덱스 써 보기

메일함별 검색에 보낸 사람용 인덱스, 날짜만 포함한 인덱스, 학습한 정책이 선택한 인덱스를 차례로 적용해 보세요.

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

마지막 인덱스를 사용하면 SQLite는 해당 메일함만 최신순으로 훑다가 조건에 맞는 메일 20통을 찾는 즉시 멈춥니다.

## OpenClaw로 실행하기

Linux 또는 macOS에 npm과 Docker Compose v2를 설치하세요. 처음 실행하면 패키지와 작업 이미지를 다운로드합니다. OpenClaw가 쿼리를 읽고 마이그레이션 파일을 작성하면 [Harbor](https://github.com/harbor-framework/harbor)가 컨테이너에서 파일을 채점합니다. 실행할 때마다 새 출력 디렉터리를 사용하세요.

```sh
npm pack --ignore-scripts --silent openclaw@2026.11.5
openclaw-gym demo sqlite --package openclaw-2026.11.5.tgz --output runs/inbox
openclaw-gym replay runs/inbox/0001.json
```

**실행 기록은 비공개로 유지하세요.** [각 결정을 살펴보거나](../../docs/training.md#collect-and-replay-runs) [직접 정책을 작성해 보세요](../../docs/training.md#supply-a-policy). [벤치마크 실행 기록](../../docs/evaluation.md)은 평가에만 사용하고 훈련에는 절대 사용하지 마세요.

[Gymnasium](../../docs/training.md#gymnasium) · [Hugging Face](../../docs/training.md#hugging-face-datasets) · [Prime Intellect](../../integrations/prime/README.md) · [예제](../../examples) · [기여 가이드](../../CONTRIBUTING.md)
