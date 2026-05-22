#!/bin/bash
#SBATCH --account=nssac_students
#SBATCH --partition=bii-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --mem=128G
#SBATCH --job-name=fbnd
#SBATCH --output=slurm_outputs/%x_%A_%a.out
#SBATCH --error=slurm_outputs/%x_%A_%a.err
#SBATCH --array=0-19%4
#SBATCH --chdir=/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg

set -euo pipefail

module purge
module load miniforge/24.3.0-py3.11
source /sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh
conda activate /home/auj7tx/.conda/envs/kiim-env
export PATH="/home/auj7tx/.conda/envs/kiim-env/bin:$PATH"
export LD_LIBRARY_PATH="/home/auj7tx/.conda/envs/kiim-env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg:${PYTHONPATH:-}"

# 10 configs x 2 directions = 20 tasks. Index = D*10 + C.
DATAS=(utah_to_co co_to_utah)

# Per-config: input, seg_w, cons_w, mask_w, short tag for run_id
INPUTS=( rgb_vi_time   rgb_fb   rgb_fi   rgb            rgb_fb           rgb_fi           rgb_vi_time_fi   rgb_vi_time_fi    rgb_vi_time_fb    rgb_fi          )
SEG_WS=( 1.0           1.0      1.0      0.8            0.8              0.8              1.0              0.8               0.8               0.8             )
CONS_WS=(0.0           0.0      0.0      0.2            0.2              0.2              0.0              0.2               0.2               0.0             )
MASK_WS=(0.0           0.0      0.0      0.0            0.0              0.0              0.0              0.0               0.0               0.2             )
TAGS=(   vit           fb       fi       rgb_cons02     fb_cons02        fi_cons02        vit_fi           vit_fi_cons02     vit_fb_cons02     fi_mask02       )

i=${SLURM_ARRAY_TASK_ID:?must be run as array job}
D=$(( i / 10 ))
C=$(( i %  10 ))

DATA=${DATAS[$D]}
INPUT=${INPUTS[$C]}
SEG=${SEG_WS[$C]}
CONS=${CONS_WS[$C]}
MASK=${MASK_WS[$C]}
TAG=${TAGS[$C]}
RUN_ID="boundary__${DATA}__deeplabv3plus__${TAG}"

echo "[$i] $RUN_ID  input=$INPUT  seg=$SEG  cons=$CONS  mask=$MASK"
if [ -f "results/${RUN_ID}.json" ]; then echo "result exists, skipping"; exit 0; fi

python train.py \
  --run-id "$RUN_ID" --data "$DATA" --model deeplabv3plus \
  --input "$INPUT" --loss dice_ce \
  --seg-weight "$SEG" --cons-weight "$CONS" --mask-weight "$MASK"
