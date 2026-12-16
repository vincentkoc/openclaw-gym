#!/bin/sh
set -eu
score=0
if cmp -s /app/challenge.txt /app/out/proof.txt; then
    score=1
fi
printf '%s\n' "$score" > /logs/verifier/reward.txt
