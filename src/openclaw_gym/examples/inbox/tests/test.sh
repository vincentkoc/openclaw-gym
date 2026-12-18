#!/bin/sh
set -eu
python3 -I /app/workload.py > /logs/verifier/reward.json
