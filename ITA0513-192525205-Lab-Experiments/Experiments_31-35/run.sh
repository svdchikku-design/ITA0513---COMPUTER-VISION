#!/bin/sh
cd "$(dirname "$0")"
for n in 31 32 33 34 35; do
  echo "Experiment $n"
  python3 experiment$n.py
done
