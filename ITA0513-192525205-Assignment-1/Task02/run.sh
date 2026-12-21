#!/bin/sh
# Run from anywhere: sh run.sh
cd "$(dirname "$0")" && mkdir -p outputs
python3 task02_pipeline_depths.py | tee outputs/run_log.txt
