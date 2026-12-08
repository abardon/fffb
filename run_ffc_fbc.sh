#!/bin/bash
# Held-out FFC/FBC for Figure 2, one array task per session:  sbatch run_ffc_fbc.sh
# (output in logs/run_ffc_fbc_<jobid>_<task>.out; results in run_ffc_fbc.py's OUT_DIR)
#SBATCH --job-name=run_ffc_fbc
#SBATCH --time=0-02:00:00
#SBATCH --partition=ou_bcs_low
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --array=0-13
#SBATCH --output=logs/run_ffc_fbc_%A_%a.out

source ~/.bashrc
conda activate ${CONDA_ENV:-fffb}                 # env from environment.yml
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per worker process

cd "$SLURM_SUBMIT_DIR"                         # submit from this folder
python run_ffc_fbc.py $SLURM_ARRAY_TASK_ID
