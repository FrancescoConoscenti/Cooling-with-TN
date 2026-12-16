#!/bin/bash
# Submit cluster runs, each with the resources in the 'slurm' section of its configuration.
#   bash code/results/cluster/submit.sh 04a_dense_R1_N6 03c_bridge   # the named runs
#   bash code/results/cluster/submit.sh all                          # every configuration with a 'slurm' section
#   bash code/results/cluster/submit.sh --dry-run all                # only print the sbatch commands
# Run from the project root. Slurm logs go to logs/slurm/<run>-<jobid>.out; results to data/<run>/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
dry=0
if [ "${1:-}" = "--dry-run" ]; then dry=1; shift; fi
if [ $# -eq 0 ]; then echo "usage: $0 [--dry-run] all | <run> [<run> ...]" >&2; exit 1; fi
if [ "$1" = all ]; then
    set -- $(grep -l '^slurm:' code/results/configs/*.yml | xargs -n1 basename | sed 's/\.yml$//')
fi
mkdir -p logs/slurm
for run in "$@"; do
    config="code/results/configs/$run.yml"
    [ -f "$config" ] || { echo "no configuration $config" >&2; exit 1; }
    read -r cpus mem time partition < <(pixi run python -c "
import sys, yaml
s = yaml.safe_load(open(sys.argv[1]))['slurm']  # required: cpus, mem_per_cpu, time
print(s['cpus'], s['mem_per_cpu'], s['time'], s.get('partition', '-'))" "$config")
    args=(--job-name="$run" --cpus-per-task="$cpus" --mem-per-cpu="$mem" --time="$time" --output="logs/slurm/$run-%j.out")
    if [ "$partition" != "-" ]; then args+=(--partition="$partition"); fi
    if [ $dry -eq 1 ]; then echo sbatch "${args[@]}" code/results/cluster/job.sh "$config"
    else sbatch "${args[@]}" code/results/cluster/job.sh "$config"; fi
done
