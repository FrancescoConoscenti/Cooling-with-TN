#!/bin/bash
#SBATCH --job-name=cooling
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
cd "$SLURM_SUBMIT_DIR"
pixi run jobs --config code/results/configs/$1.yml --workers $SLURM_CPUS_PER_TASK
EOF