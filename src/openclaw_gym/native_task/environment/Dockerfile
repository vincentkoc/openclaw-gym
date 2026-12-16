FROM node:24.22.3-bookworm
WORKDIR /app
COPY --chmod=0444 challenge.txt /app/challenge.txt
RUN mkdir /app/out && chown node:node /app /app/out
USER node
