#!/usr/bin/env bash
# Same as run_all.sh, but trains on all 1617 photos (--holdout-every 0). Outputs go to work/*_full.
#   priors -> train to 15k -> Difix round 1 -> train to 22k -> Difix round 2 -> train to 30k -> comparison.
# Each stage is skipped if its output already exists.
# (Training from scratch was tried first and failed: see README.md.)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
E=~/miniforge3/envs/gsplat
export PATH=$E/bin:$PATH CUDA_HOME=$E
PY=venv/bin/python
DFX=../difix_offpath
COLMAP="../Main Stuff/COLMAP_ALL/clean"
OLD=../clean_20261207-163024/step-000050000.ckpt/splat.ply
RUN=work/run_full
mkdir -p $RUN
COMMON="--steps 30000 --sh-start 3 --lr-scale 0.5 --means-lr-scale 0.1 --normal-start 1000 --refine-stop 20000 --save-every 100000 --holdout-every 0"

if [ ! -f data/depth_fit.json ]; then
  HF_HOME=$PWD/hf_cache $PY scripts/prep_priors.py "$COLMAP" data --plane data/plane.npy
fi

[ -f $RUN/ckpt_015000.pt ] || $PY scripts/train.py "$COLMAP" data $RUN $COMMON --init-ply $OLD --stop-at 15000

difix_round () {  # $1 = round dir, $2 = step, $3 = seed
  R=$1
  if [ ! -f $R/keep.json ]; then
    $PY scripts/render_offpath.py $RUN/splat_$(printf %06d $2).ply data/plane.npy $R/renders \
        --positions 16 --seed $3 --layout $OLD --sky $RUN/sky_$(printf %06d $2).pt
    HF_HOME=$PWD/../difix_offpath/hf_cache HF_HUB_OFFLINE=1 $DFX/venv/bin/python scripts/run_difix.py \
        $R/renders $R --difix-src $DFX/Difix3D/src
    $PY scripts/filter_pseudo.py $R --min-coverage 0.5
  fi
}

difix_round work/pseudo1_full 15000 0
[ -f $RUN/ckpt_022000.pt ] || $PY scripts/train.py "$COLMAP" data $RUN $COMMON --stop-at 22000 \
    --resume $RUN/ckpt_015000.pt --pseudo work/pseudo1_full

difix_round work/pseudo2_full 22000 1
[ -f $RUN/ckpt_030000.pt ] || $PY scripts/train.py "$COLMAP" data $RUN $COMMON --stop-at 30000 \
    --resume $RUN/ckpt_022000.pt --pseudo work/pseudo1_full work/pseudo2_full

$PY scripts/compare.py "$COLMAP" data $OLD $RUN 30000 work/compare_full --cams $DFX/work/renders/cameras.json --n-views 8
echo STAGES_DONE
