#!/bin/bash
#SBATCH --account=nssac_students
#SBATCH --partition=bii-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --mem=128G
#SBATCH --job-name=fmsk
#SBATCH --output=slurm_outputs/%x_%A_%a.out
#SBATCH --error=slurm_outputs/%x_%A_%a.err
#SBATCH --array=0-15%4
#SBATCH --chdir=/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg

set -euo pipefail

module purge
module load miniforge/24.3.0-py3.11
source /sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh
conda activate /home/auj7tx/.conda/envs/kiim-env
export PATH="/home/auj7tx/.conda/envs/kiim-env/bin:$PATH"
export LD_LIBRARY_PATH="/home/auj7tx/.conda/envs/kiim-env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg:${PYTHONPATH:-}"

# Mask-loss weight sweep. 8 configs x 2 directions = 16 tasks. Index = D*8 + C.
# seg_weight = 1 - mask_weight (existing convention).
# The two rgb+fi mask=0.2 tasks (indices 4 and 12) already exist as fi_mask02;
# the launcher's existence-check will skip them, so effectively 14 new runs.
DATAS=(utah_to_co co_to_utah)

INPUTS=( rgb        rgb        rgb        rgb        rgb_fi     rgb_fi     rgb_fi     rgb_fi    )
SEG_WS=( 0.8        0.6        0.5        0.2        0.8        0.6        0.5        0.2       )
MASK_WS=(0.2        0.4        0.5        0.8        0.2        0.4        0.5        0.8       )
TAGS=(   rgb_mask02 rgb_mask04 rgb_mask05 rgb_mask08 fi_mask02  fi_mask04  fi_mask05  fi_mask08 )

i=${SLURM_ARRAY_TASK_ID:?must be run as array job}
D=$(( i / 8 ))
C=$(( i %  8 ))

DATA=${DATAS[$D]}
INPUT=${INPUTS[$C]}
SEG=${SEG_WS[$C]}
MASK=${MASK_WS[$C]}
TAG=${TAGS[$C]}
RUN_ID="boundary__${DATA}__deeplabv3plus__${TAG}"

echo "[$i] $RUN_ID  input=$INPUT  seg=$SEG  mask=$MASK"
if [ -f "results/${RUN_ID}.json" ]; then echo "result exists, skipping"; exit 0; fi

python train.py \
  --run-id "$RUN_ID" --data "$DATA" --model deeplabv3plus \
  --input "$INPUT" --loss dice_ce \
  --seg-weight "$SEG" --cons-weight 0.0 --mask-weight "$MASK"
