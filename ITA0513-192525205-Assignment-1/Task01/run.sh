#!/bin/sh
# Run from anywhere: sh run.sh
cd "$(dirname "$0")" && mkdir -p outputs
python3 task01_inspection_approaches.py | tee outputs/run_log.txt
python3 grading.py
python3 kappa.py | tee outputs/kappa.txt
