#!/bin/bash
# Runs the collection; if it crashes (e.g. GPU error), waits and starts again.
# Finished episodes are skipped, so nothing is collected twice.
cd ~/wam-foresight
for i in $(seq 1 20); do
  python scripts/collect_episodes.py --start_seed 2000 --n_episodes 100 && break
  echo "=== crashed, restarting (attempt $i) ==="
  sleep 15
done
echo "=== collection finished ==="
