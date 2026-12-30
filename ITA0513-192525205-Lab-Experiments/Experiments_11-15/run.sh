#!/bin/sh
cd "$(dirname "$0")"
for n in 11 12 13 14 15; do
  echo "Experiment $n"
  python3 experiment$n.py
done
