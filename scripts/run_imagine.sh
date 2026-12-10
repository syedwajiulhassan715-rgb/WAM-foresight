#!/bin/bash
# Imagination for all episodes; restarts after a crash, finished episodes are skipped.
cd ~/nano-world-model
for i in $(seq 1 20); do
  ./nanowm python ~/wam-foresight/scripts/imagine_episodes.py && break
  echo "=== crashed, restarting (attempt $i) ==="
  sleep 15
done
echo "=== imagination finished ==="
