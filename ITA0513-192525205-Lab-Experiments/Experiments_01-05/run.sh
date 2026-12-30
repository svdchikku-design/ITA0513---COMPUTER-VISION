#!/bin/sh
cd "$(dirname "$0")"
for n in 1 2 3 4 5; do
  echo "Experiment $n"
  python3 experiment$n.py
done
