#!/bin/sh
cd "$(dirname "$0")"
for n in 16 17 18 19 20; do
  echo "Experiment $n"
  python3 experiment$n.py
done
