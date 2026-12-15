#!/bin/bash
# Run on the login node, from the repo root:  bash scripts/slurm/size_curve_rerun_submit.sh
#
# Reruns the sample-size curve (RESULTS.md "Sample efficiency") on the post-fix AttnPool
# code, with 10 patient draws at n=15, 30 and 60:
#
#   frozen arm   n=15,30,60 draws 0-9, all rerun (every existing row is pre-fix)
#   last-4 arm   n=15,30,60 draws 3-9 only; draws 0-2 exist and never used AttnPool
#   n=118        reused: frozen_arms.csv (post-fix) and last4_224_f*_s{0,1,2}
#
# n=60 gets 10 draws because both Holm-surviving cells of the pre-fix curve (IRF for
# attention, PED for fine-tuning) sit there. EXTEND60=0 keeps n=60 at draws 0-2
# (frozen rerun only), saving 7 CPU tasks and 35 GPU tasks.
#
# DRY=1 prints what would be submitted and changes nothing.

set -euo pipefail
REPO=$(pwd)
[ -f scripts/slurm/size_curve.sh ] || { echo "run from the repo root" >&2; exit 1; }
source /rds/projects/w/wangsu-tennis-ai/retfound/env.sh
SPLITS=${SPLITS:-$PROJECT/retfound/data/amdsd_splits}
PREDS=$PROJECT/retfound/data/amdsd_preds
DRY=${DRY:-0}
EXTEND60=${EXTEND60:-1}
run () { if [ "$DRY" = 1 ]; then echo "DRY: $*"; else "$@"; fi; }
mkdir -p logs

# 1. Subsets for draws 0-9. make_size_subsets seeds each draw's RNG by [seed, fold],
#    so draws 0-2 must come out identical to the ones already trained on. Checked,
#    not assumed: a mismatch would silently re-pair the last-4 draws 0-2 against
#    different patients.
NEW=$SPLITS/size_subsets_s0-9.csv
python scripts/prep/make_size_subsets.py --manifest $SPLITS/manifest.csv \
  --seeds 0,1,2,3,4,5,6,7,8,9 --out $NEW
python - "$SPLITS/size_subsets.csv" "$NEW" <<'PY'
import sys, pandas as pd
old, new = (pd.read_csv(p) for p in sys.argv[1:])
k = ['n_patients', 'seed', 'fold', 'group']
a = old[old.seed.isin([0, 1, 2])].sort_values(k).reset_index(drop=True)[k]
b = new[new.seed.isin([0, 1, 2])].sort_values(k).reset_index(drop=True)[k]
if not a.equals(b):
    sys.exit('draws 0-2 differ from the existing size_subsets.csv — stop, do not submit')
print(f'draws 0-2 identical ({len(a)} rows); {new.seed.nunique()} draws in the new file')
PY
run cp -n $SPLITS/size_subsets.csv $SPLITS/size_subsets_s0-2.csv
run cp $NEW $SPLITS/size_subsets.csv

# 2. Move every pre-fix frozen size-curve output out of the analysis glob. Nothing is
#    deleted. analysis/size_curve.py (patched) also refuses pre-fix rows.
for f in results/size_curve_frozen.csv results/size_curve_frozen_n*.csv; do
  [ -f "$f" ] || continue
  run mv "$f" "${f%.csv}_prefix.csv"
done
run mkdir -p $PREDS/prefix_sizecurve
for f in $PREDS/sizecurve_frozen_*.npz; do
  if [ -f "$f" ]; then run mv "$f" $PREDS/prefix_sizecurve/; fi
done

# 3. Frozen arm (CPU, bbdefault)
SEEDS10="0 1 2 3 4 5 6 7 8 9"
J1=$(run env SIZES="15 30" SEEDS="$SEEDS10" sbatch --parsable --array=0-19 \
       scripts/slurm/frozen_size_curve_draws.sh)
if [ "$EXTEND60" = 1 ]; then
  J2=$(run env SIZES="60" SEEDS="$SEEDS10" sbatch --parsable --array=0-9 \
         scripts/slurm/frozen_size_curve_draws.sh)
else
  J2=$(run env SIZES="60" SEEDS="0 1 2" sbatch --parsable --array=0-2 \
         scripts/slurm/frozen_size_curve_draws.sh)
fi

# 4. Last-4 arm (GPU, bbgpu): only the draws that do not exist yet.
#    size_curve.sh maps task -> (size, seed, fold), 5 folds per (size, seed).
NEW7="3 4 5 6 7 8 9"
J3=$(run env SIZES="15 30" SEEDS="$NEW7" sbatch --parsable --array=0-69 \
       scripts/slurm/size_curve.sh)
J4=""
if [ "$EXTEND60" = 1 ]; then
  J4=$(run env SIZES="60" SEEDS="$NEW7" sbatch --parsable --array=0-34 \
         scripts/slurm/size_curve.sh)
fi

echo
echo "frozen n=15,30: $J1   frozen n=60: $J2   last-4 n=15,30: $J3   ${J4:+last-4 n=60: $J4}"
echo "When all have finished:"
echo "  sacct -j ${J1},${J2},${J3}${J4:+,$J4} -X --format=JobID,State,Elapsed | grep -v COMPLETED"
echo "  python analysis/size_curve.py      # needs the seeds-per-size patch"
