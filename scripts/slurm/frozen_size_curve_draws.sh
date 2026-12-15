#!/bin/bash
#SBATCH --account=wangsu-tennis-ai
#SBATCH --qos=bbdefault
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --job-name=amdsd_frozen_draws
#SBATCH --array=0-19
#SBATCH --output=logs/%x_%A_%a.out

# Post-fix frozen arm of the sample-size curve, one array task per (size, draw).
#
# frozen_size_curve.sh splits by size only; at 10 draws a size that is ~8-10 h, past
# the wall. One (size, draw) per task is ~45-60 min (the 3-draw n=15 task took 2h30m,
# 53060359_0), so 3 h leaves room for the post-fix SRF schedule (70 epochs, was 55).
#
# Defaults cover n=15 and n=30 at draws 0-9 (20 tasks). For n=60:
#   SIZES=60 SEEDS="0 1 2" sbatch --array=0-2 scripts/slurm/frozen_size_curve_draws.sh
# Array width must be ${#SIZES[@]} x ${#SEEDS[@]}; the task refuses an index past it.

set -euo pipefail
REPO="${RETFOUND_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
[ -f "$REPO/scripts/features/frozen_size_curve.py" ] || {
  echo "cannot locate the repo from $REPO — submit from the repo root, or set RETFOUND_REPO" >&2
  exit 1; }
source /rds/projects/w/wangsu-tennis-ai/retfound/env.sh

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS

SPLITS=${SPLITS:-$PROJECT/retfound/data/amdsd_splits}
FEAT=${FEAT:-$PROJECT/retfound/data/amdsd_features}
TAG=${TAG:-RETFound_mae_natureOCT_224}
BUDGET=${BUDGET:-steps}
SEL=$REPO/results/attn_tuned.csv          # the post-fix selection (== attn_tuned_postfix.csv)

SIZES=(${SIZES:-15 30})
SEEDS=(${SEEDS:-0 1 2 3 4 5 6 7 8 9})
i=${SLURM_ARRAY_TASK_ID:-0}
NSEED=${#SEEDS[@]}
if (( i >= ${#SIZES[@]} * NSEED )); then
  echo "task $i is past ${#SIZES[@]} sizes x $NSEED seeds — nothing to do" >&2; exit 0
fi
N=${SIZES[$(( i / NSEED ))]}
S=${SEEDS[$(( i % NSEED ))]}
echo "task $i -> n=$N seed=$S budget=$BUDGET"

[ -f "$SPLITS/size_subsets.csv" ] || {
  echo "missing $SPLITS/size_subsets.csv — run size_curve_rerun_submit.sh, which regenerates it" >&2
  exit 1; }
python - "$SPLITS/size_subsets.csv" "$N" "$S" <<'PY'
import sys, pandas as pd
S = pd.read_csv(sys.argv[1]); n, s = int(sys.argv[2]), int(sys.argv[3])
if S[(S.n_patients == n) & (S.seed == s)].empty:
    sys.exit(f'no subset for n={n} seed={s} — regenerate size_subsets.csv with --seeds 0-9')
PY
# refuse to run on a pre-fix probe_pooling.py
python -c "
import sys; sys.path.insert(0, '$REPO/scripts/features')
from probe_pooling import bias_sanity
r = bias_sanity(); assert r['data_dependent'], r; print('bias_sanity ok', r)"

python $REPO/scripts/features/frozen_size_curve.py \
  --tokens    $FEAT/tokens_$TAG.npy \
  --manifest  $SPLITS/manifest.csv \
  --subsets   $SPLITS/size_subsets.csv \
  --selected  $SEL \
  --preds-dir $PROJECT/retfound/data/amdsd_preds \
  --out       $REPO/results/size_curve_frozen_n${N}_s${S}.csv \
  --sizes $N --seeds $S \
  --epoch-budget $BUDGET
