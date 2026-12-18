#!/bin/bash
# Approach A: existing moppet pipeline (landmark + Marigold normal + silhouette differentiable refine), unchanged.
cd "$(dirname "$0")/.."; export PYTHONPATH=src
for s in 2001 2002 2003 2004 2005; do
  rm -rf out/A_gt_$s
  .venv/Scripts/python.exe -m moppet.cli init out/A_gt_$s eval/synthetic_gt/gt_$s/refs --name gt$s --source-blend ../spikes/humanoid-a/body.blend >/dev/null
  .venv/Scripts/python.exe -m moppet.cli build out/A_gt_$s --from ingest --to fit_face > out/A_gt_$s.log 2>&1
  echo "done $s exit $?"
done
