#!/bin/bash
# usage: run_synth_cli.sh <tag> <view stems to KEEP, comma list> <known|solved|none>
# Runs the real `moppet` CLI (ingest -> base -> fit_face) on the synthetic GT subjects with a subset of the views.
#   known  : face.known_cameras = the render rig (cameras_gt.json), multi-view plane-sweep fit (the brief's "rendered at known cameras")
#   none   : image-only default path (landmarks + Marigold + silhouette), used for the single-view rows
cd "$(dirname "$0")/.."; export PYTHONPATH=src; tag=$1; keep=$2; mode=$3
for s in 2001 2002 2003 2004 2005; do
  d=out/${tag}_refs_$s; rm -rf $d out/${tag}_$s; mkdir -p $d
  for f in ${keep//,/ }; do cp eval/synthetic_gt/gt_$s/refs/$f.png $d/; done
  .venv/Scripts/python.exe -m moppet.cli init out/${tag}_$s $d --name ${tag}$s --source-blend ../spikes/humanoid-a/body.blend >/dev/null
  if [ "$mode" = "known" ]; then python - <<PY
import json,os
p='out/${tag}_$s/recipe.json';r=json.load(open(p));r['face']['known_cameras']=os.path.abspath('eval/synthetic_gt/gt_$s/cameras_gt.json');json.dump(r,open(p,'w'),indent=2)
PY
  fi
  .venv/Scripts/python.exe -m moppet.cli build out/${tag}_$s --from ingest --to fit_face > out/${tag}_$s.log 2>&1
  echo "done $s exit $?"
done
