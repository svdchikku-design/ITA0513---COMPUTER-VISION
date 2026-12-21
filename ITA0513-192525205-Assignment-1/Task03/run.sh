#!/bin/sh
# Run from anywhere: sh run.sh
cd "$(dirname "$0")" && mkdir -p outputs
python3 task03_colour_spaces.py | tee outputs/run_log.txt
