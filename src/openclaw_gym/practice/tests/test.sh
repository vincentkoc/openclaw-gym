#!/bin/sh
set -eu
score=0
if printf '3\n' | cmp -s - /app/out/count.txt; then
    score=1
fi
printf '%s\n' "$score" > /logs/verifier/reward.txt
