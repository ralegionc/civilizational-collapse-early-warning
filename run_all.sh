#!/usr/bin/env bash
# End-to-end run. Each step writes its own outputs, so you can restart part-way.
#
#   bash run_all.sh            full run
#   bash run_all.sh --skip-fetch    reuse whatever is already in data/raw
set -euo pipefail

cd "$(dirname "$0")"

PY=${PY:-python3}

echo "=== dependencies ==="
$PY -m pip install -q --break-system-packages -r requirements.txt 2>/dev/null \
  || $PY -m pip install -q -r requirements.txt

if [[ "${1:-}" != "--skip-fetch" ]]; then
  echo; echo "=== 00 fetch ==="
  $PY pipeline/00_fetch_data.py
fi

echo; echo "=== 01 panel ==="
$PY pipeline/01_build_panel.py

echo; echo "=== 02 collapse labels ==="
$PY pipeline/02_labels.py

echo; echo "=== 02b slim V-Dem (non-fatal if it OOMs) ==="
$PY pipeline/02b_slim_vdem.py || echo "  continuing without V-Dem"

echo; echo "=== 03 features ==="
$PY pipeline/03_features.py

echo; echo "=== 04 model ==="
$PY pipeline/04_model.py

echo; echo "=== 05 contemporary ranking ==="
$PY pipeline/05_contemporary.py

echo; echo "=== 06 deliverable workbook ==="
$PY pipeline/06_workbook.py

echo; echo "=== 07 synthetic null (the decisive test) ==="
for N in iid bootstrap level_cond; do $PY pipeline/07_synthetic_null.py --null $N --draws 25; done
$PY pipeline/07_synthetic_null.py --summary

echo; echo "=== 08 independent outcome (CrisisDB consequences) ==="
$PY pipeline/08_crisis_outcome.py

echo; echo "=== 09 confound test on the surviving result ==="
$PY pipeline/09_confound_test.py

echo
echo "Done. Key outputs:"
ls -1 outputs/*.csv outputs/*.json 2>/dev/null | sed 's/^/  /'
