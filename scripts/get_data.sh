#!/usr/bin/env bash
# Download a slice of the PMC Open Access Subset.
#   usage: scripts/get_data.sh [work_dir] [n_articles]
set -euo pipefail
HOME_DIR="${1:-work}"
N="${2:-2000}"

echo "Fetching $N articles from the PMC Open Access Subset (s3://pmc-oa-opendata)"
echo "No AWS account is required; the bucket is world-readable."
python -m claimcheck --home "$HOME_DIR" fetch --limit "$N"
python -m claimcheck --home "$HOME_DIR" build
python -m claimcheck --home "$HOME_DIR" claims --n 120
python -m claimcheck --home "$HOME_DIR" train
python -m claimcheck --home "$HOME_DIR" eval --backends rules,torch
