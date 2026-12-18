FROM node:24-bookworm
WORKDIR /app
COPY --chmod=0444 query.sql workload.py /app/
RUN python3 -c 'import sqlite3' && mkdir out && chown node:node out && chmod 0555 /app
USER node
