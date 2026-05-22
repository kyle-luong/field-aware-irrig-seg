#!/bin/bash
#SBATCH --account=nssac_students
#SBATCH --partition=bii-gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --mem=128G
#SBATCH --job-name=fcmb
#SBATCH --output=slurm_outputs/%x_%j.out
#SBATCH --error=slurm_outputs/%x_%j.err
#SBATCH --chdir=/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg

set -euo pipefail

module purge
module load miniforge/24.3.0-py3.11
source /sfs/weka/applications/202506_build/software/standard/core/miniforge/24.3.0-py3.11/etc/profile.d/conda.sh
conda activate /home/auj7tx/.conda/envs/kiim-env
export PATH="/home/auj7tx/.conda/envs/kiim-env/bin:$PATH"
export LD_LIBRARY_PATH="/home/auj7tx/.conda/envs/kiim-env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg:${PYTHONPATH:-}"

RUN_ID="combined__deeplabv3plus__fi_mask02"
DATA_ROOT="/project/biocomplexity/gza5dr/irrigation_dataset"
CKPT="/scratch/auj7tx/field-aware-irrig-seg-checkpoints/${RUN_ID}/best.ckpt"
INFER_ROOT="/sfs/gpfs/tardis/home/auj7tx/agaid/field-aware-irrig-seg/results/inference/${RUN_ID}"

if [ ! -f "results/${RUN_ID}.json" ]; then
  echo "===== train $RUN_ID ====="
  python train.py \
    --run-id "$RUN_ID" --data combined --model deeplabv3plus \
    --input rgb_fi --loss dice_ce \
    --seg-weight 0.8 --cons-weight 0.0 --mask-weight 0.2
else
  echo "skip train: results/${RUN_ID}.json exists"
fi

[ -f "$CKPT" ] || { echo "ERROR: $CKPT missing"; exit 1; }

# --with-labels turns on metric computation; only tf2_validation has labels.
TARGETS=(
  "tf2_validation       tf2_validation       --with-labels"
  "tf_rgb_patches/2019  tf_rgb_patches_2019"
  "tf_rgb_patches/2024  tf_rgb_patches_2024"
)
for row in "${TARGETS[@]}"; do
  read -r SRC OUT EXTRA <<< "$row"
  echo "===== infer $SRC ====="
  python infer.py --ckpt "$CKPT" \
    --src "$DATA_ROOT/$SRC" --out "$INFER_ROOT/$OUT" \
    --input rgb_fi $EXTRA
done

echo "===== done; predictions at $INFER_ROOT ====="
