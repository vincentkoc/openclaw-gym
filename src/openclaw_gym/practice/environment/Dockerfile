FROM node:24-bookworm
WORKDIR /app
COPY --chmod=0444 fruit.txt /app/fruit.txt
RUN mkdir /app/out && chown node:node /app/out && chmod 0555 /app
USER node
