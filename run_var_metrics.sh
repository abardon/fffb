#!/bin/bash
# Figure 3 metrics from the run_var.sh fits, one array task per session:  sbatch run_var_metrics.sh
# then:  python run_var_metrics.py collect   (-> data/f3_*.csv)
#SBATCH --job-name=run_var_metrics
#SBATCH --time=0-02:00:00
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32GB
#SBATCH --array=0-13
#SBATCH --output=logs/run_var_metrics_%A_%a.out

source ~/.bashrc
conda activate ${CONDA_ENV:-fffb}                 # env from environment.yml
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per worker process

cd "$SLURM_SUBMIT_DIR"                         # submit from this folder
python run_var_metrics.py $SLURM_ARRAY_TASK_ID
