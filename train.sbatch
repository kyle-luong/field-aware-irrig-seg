#!/bin/bash
#SBATCH --account=nssac_students
#SBATCH --partition=bii-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --mem=128G
#SBATCH --job-name=fseg
#SBATCH --output=slurm_outputs/%x_%A_%a.out
#SBATCH --error=slurm_outputs/%x_%A_%a.err
#SBATCH --array=0-53%4
#SBATCH --chdir=/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg

set -euo pipefail

module purge
module load miniforge/24.3.0-py3.11
source /sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh
conda activate /home/auj7tx/.conda/envs/kiim-env
export PATH="/home/auj7tx/.conda/envs/kiim-env/bin:$PATH"
export LD_LIBRARY_PATH="/home/auj7tx/.conda/envs/kiim-env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg:${PYTHONPATH:-}"

# 2 splits x 3 models x 3 inputs x 3 losses = 54
DATAS=(utah_to_co co_to_utah)
MODELS=(deeplabv3plus segformer swinv2)
INPUTS=(rgb rgb_vi rgb_time)
LOSSES=(ce dice dice_ce)

i=${SLURM_ARRAY_TASK_ID:?must be run as array job}
D=$(( i / 27 ));   r=$(( i % 27 ))
M=$(( r / 9 ));    r=$(( r % 9 ))
N=$(( r / 3 ));    L=$(( r % 3 ))

DATA=${DATAS[$D]}; MODEL=${MODELS[$M]}; INPUT=${INPUTS[$N]}; LOSS=${LOSSES[$L]}
RUN_ID="${DATA}__${MODEL}__${INPUT}__${LOSS}"
echo "[$i] $RUN_ID"

if [ -f "results/${RUN_ID}.json" ]; then
  echo "result exists, skipping"; exit 0
fi

python train.py \
  --run-id "$RUN_ID" --data "$DATA" --model "$MODEL" --input "$INPUT" --loss "$LOSS"
