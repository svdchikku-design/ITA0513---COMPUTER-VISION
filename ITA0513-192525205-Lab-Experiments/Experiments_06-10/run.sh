#!/bin/sh
cd "$(dirname "$0")"
for n in 6 7 8 9 10; do
  echo "Experiment $n"
  python3 experiment$n.py
done
