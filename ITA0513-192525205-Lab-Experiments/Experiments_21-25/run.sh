#!/bin/sh
cd "$(dirname "$0")"
for n in 21 22 23 24 25; do
  echo "Experiment $n"
  python3 experiment$n.py
done
