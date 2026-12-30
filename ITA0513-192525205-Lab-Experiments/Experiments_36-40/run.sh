#!/bin/sh
cd "$(dirname "$0")"
for n in 36 37 38 39 40; do
  echo "Experiment $n"
  python3 experiment$n.py
done
