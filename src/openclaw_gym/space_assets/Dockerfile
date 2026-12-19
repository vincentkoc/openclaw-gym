FROM node:24-bookworm-slim AS native
WORKDIR /opt/native
COPY openclaw_gym/practice.json .
RUN set -eu; \
    version="$(node -p "require('./practice.json').openclaw.version")"; \
    sha="$(node -p "require('./practice.json').openclaw.digest.slice(7)")"; \
    package="$(npm pack --ignore-scripts --silent "openclaw@$version")"; \
    echo "$sha  $package" | sha256sum -c -; \
    npm install --prefix /opt/native --omit=optional --ignore-scripts --no-audit --no-fund "./$package"

# The CLI completes a skipped package lifecycle on first use. Run only the
# verified OpenClaw hook while the package is still writable.
RUN --network=none cd node_modules/openclaw && node scripts/postinstall-bundled-plugins.mjs

FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.title="OpenClaw fruit count" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.description="OpenClaw Gym practice environment for OpenEnv" \
      org.opencontainers.image.source="https://github.com/vincentkoc/openclaw-gym" \
      org.opencontainers.image.version="1.0.0"
RUN apt-get update && apt-get install -y --no-install-recommends diffutils libatomic1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/gym
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --no-compile --only-binary=:all: --no-deps -r requirements.txt
COPY __init__.py client.py pyproject.toml LICENSE ./
COPY server server
COPY openclaw_gym openclaw_gym
RUN python -m pip install --no-cache-dir --no-deps . \
    && python -m pip check \
    && useradd --no-create-home --uid 1000 worker \
    && useradd --no-create-home --no-log-init --uid 65532 validator \
    && ln -s /tmp/openclaw-practice/app /app \
    && ln -s /tmp/openclaw-practice/logs /logs
ENV HOME=/tmp HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False LITELLM_LOCAL_MODEL_COST_MAP=True
WORKDIR /opt
# Cache bytecode for the actual server import path on the read-only worker.
RUN --network=none --mount=type=tmpfs,target=/tmp python -c 'import openclaw_practice.server.app'
ENV PYTHONDONTWRITEBYTECODE=1
COPY --from=native /usr/local/bin/node /usr/local/bin/node
COPY --from=native /opt/native/node_modules /opt/native/node_modules
USER 1000:1000
RUN --network=none --mount=type=tmpfs,target=/tmp node /opt/native/node_modules/openclaw/openclaw.mjs --version
EXPOSE 8000
CMD ["server", "--host", "0.0.0.0", "--port", "8000"]
