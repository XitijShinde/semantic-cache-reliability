#!/bin/sh
# Everything from raw downloads to the paper's figures. About two hours on two CPU cores.
set -e
cd "$(dirname "$0")"
python3 scripts/download.py
python3 -m pytest -q
for f in 1_stream 2_calibration 3_verifiers 4_testsuite 5_hinglish 6_latency 7_extra 8_metrics 9_figures; do echo "== $f"; python3 "experiments/$f.py"; done
