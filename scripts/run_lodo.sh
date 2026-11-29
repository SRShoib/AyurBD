#!/usr/bin/env bash
# Leave-one-dataset-out: train on all sources except one, test on the unseen one.
# Usage: bash scripts/run_lodo.sh data/processed/manifest.csv
set -euo pipefail
MANIFEST=${1:-data/processed/manifest.csv}

python - "$MANIFEST" <<'PY' > /tmp/ayurleaf_sources.txt
import sys, pandas as pd
print("\n".join(sorted(pd.read_csv(sys.argv[1])["source"].astype(str).str.strip().unique())))
PY

while read -r SRC; do
  for SEED in 1 2 3; do
    python -m ayurleaf.train --manifest "$MANIFEST" --holdout-source "$SRC" \
      --seed "$SEED" --out-dir "runs/lodo/${SRC// /_}/seed${SEED}"
  done
done < /tmp/ayurleaf_sources.txt
