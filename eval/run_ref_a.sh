#!/bin/bash
# approach A on the reference subjects' head views (03-01..03-05); mode full = all 5 views, loo45 = 45-degree view held out
cd "$(dirname "$0")/.."; export PYTHONPATH=src; mode=$1
for s in 1001 1002 1003; do
  d=out/REF_${mode}_refs_$s; rm -rf $d out/REF_${mode}_$s; mkdir -p $d
  for f in eval/synthetic/subj_$s/refs/03-0[1-5]-*.png; do
    b=$(basename "$f"); if [ "$mode" = loo45 ] && [[ "$b" == 03-02-* ]]; then continue; fi; cp "$f" $d/
  done
  .venv/Scripts/python.exe -m moppet.cli init out/REF_${mode}_$s $d --name ref${mode}$s --source-blend ../spikes/humanoid-a/body.blend >/dev/null
  .venv/Scripts/python.exe -m moppet.cli build out/REF_${mode}_$s --from ingest --to fit_face > out/REF_${mode}_$s.log 2>&1
  echo "done $s exit $?"
done
