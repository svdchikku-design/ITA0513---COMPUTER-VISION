#!/bin/sh
cd "$(dirname "$0")"
for n in 26 27 28 29 30; do
  echo "Experiment $n"
  python3 experiment$n.py
done
