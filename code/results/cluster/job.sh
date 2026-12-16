#!/bin/bash
# Body of every Slurm job of the project; submitted by submit.sh with the resources of the configuration.
# Argument: the path of a configuration in code/results/configs/. A configuration with a 'job' key is a run of
# run_jobs.py (resumed automatically if its run folder already exists); one with a 'notebook' key executes that notebook.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# ~/.cache is a dangling symlink on the compute nodes, where pixi then fails; give it a cache folder in /tmp
export PIXI_CACHE_DIR="/tmp/pixi-cache-$USER-$SLURM_JOB_ID"
config="$1"
kind=$(pixi run python -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print('job' if 'job' in c else 'notebook')" "$config")
name=$(pixi run python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['run_name'])" "$config")
echo "job $SLURM_JOB_ID on $(hostname): $kind $name, $SLURM_CPUS_PER_TASK cores"
if [ "$kind" = job ]; then
    resume=""
    if [ -f "data/$name/params.json" ]; then resume="--resume"; fi
    pixi run jobs --config "$config" --workers "$SLURM_CPUS_PER_TASK" $resume
else
    notebook=$(pixi run python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['notebook'])" "$config")
    COOLING_WORKERS="$SLURM_CPUS_PER_TASK" pixi run jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 "$notebook"
fi
