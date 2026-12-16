FROM node:24-bookworm AS native
WORKDIR /opt/native
COPY openclaw_gym/practice.json .
RUN set -eu; \
    version="$(node -p "require('./practice.json').openclaw.version")"; \
    sha="$(node -p "require('./practice.json').openclaw.digest.slice(7)")"; \
    package="$(npm pack --ignore-scripts --silent "openclaw@$version")"; \
    echo "$sha  $package" | sha256sum -c -; \
    npm install --prefix /opt/native --ignore-scripts --no-audit --no-fund "./$package"

# The CLI completes a skipped package lifecycle on first use. Run only the
# verified OpenClaw hook while the package is still writable.
RUN --network=none cd node_modules/openclaw && node scripts/postinstall-bundled-plugins.mjs

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends diffutils libatomic1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=native /usr/local/bin/node /usr/local/bin/node
COPY --from=native /opt/native/node_modules /opt/native/node_modules
WORKDIR /opt/gym
COPY __init__.py client.py pyproject.toml ./
COPY server server
COPY openclaw_gym openclaw_gym
RUN python -m pip install --no-cache-dir . \
    && useradd --no-create-home --uid 1000 worker \
    && useradd --no-create-home --no-log-init --uid 65532 validator \
    && ln -s /tmp/openclaw-practice/app /app \
    && ln -s /tmp/openclaw-practice/logs /logs
ENV HOME=/tmp HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False \
    LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt
USER 1000:1000
RUN --network=none --mount=type=tmpfs,target=/tmp node /opt/native/node_modules/openclaw/openclaw.mjs --version
EXPOSE 8000
CMD ["server", "--host", "0.0.0.0", "--port", "8000"]
