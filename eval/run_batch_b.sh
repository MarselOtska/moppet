#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONPATH=src
for tag in B_gt_ S_B_gt_; do .venv/Scripts/python.exe eval/run_approach_b.py $tag 2001 2002 2003 2004 2005 > out/batch_$tag.log 2>&1; echo "done $tag"; done
