#!/bin/sh
# Run from anywhere: sh run.sh
cd "$(dirname "$0")" && mkdir -p outputs
python3 task09_configurations.py | tee outputs/run_log.txt
