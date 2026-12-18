#!/bin/bash
# usage: run_variant_a.sh <tag> <view-files-to-KEEP comma list>   (approach A on a subset of views; same code path as run_approach_a.sh)
cd "$(dirname "$0")/.."; export PYTHONPATH=src; tag=$1; keep=$2
for s in 2001 2002 2003 2004 2005; do
  d=out/${tag}_refs_$s; rm -rf $d out/${tag}_$s; mkdir -p $d
  for f in ${keep//,/ }; do cp eval/synthetic_gt/gt_$s/refs/$f.png $d/; done
  .venv/Scripts/python.exe -m moppet.cli init out/${tag}_$s $d --name ${tag}$s --source-blend ../spikes/humanoid-a/body.blend >/dev/null
  .venv/Scripts/python.exe -m moppet.cli build out/${tag}_$s --from ingest --to fit_face > out/${tag}_$s.log 2>&1
  echo "done $s exit $?"
done
