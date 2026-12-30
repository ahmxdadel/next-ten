#!/usr/bin/env bash
# Rebuild every number in the README from scratch. About 4 hours on 2 CPU cores, no GPU.
# Finished steps are skipped; delete a file to redo its step.
set -euo pipefail
export PYTHONPATH=src
mkdir -p models results logs
[ -f data/actions.parquet ] || python -m nextten.data
[ -f models/baselines.parquet ] || python -u -m nextten.baselines | tee logs/baselines.log
[ -f models/nextten.pt ] || python -u -m nextten.train | tee logs/train.log
python -m nextten.evaluate | tee logs/evaluate.log
python -m nextten.ratings | tee logs/ratings.log
for name in leak transfer labels history; do
  [ -f results/$name.json ] || python -u -m nextten.experiments $name | tee logs/$name.log
done
python -m nextten.export
python -m nextten.figures
