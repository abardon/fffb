#!/bin/bash
# UoI VAR fits for Figure 3, one array task per session x period (14 x 3 = 42):  sbatch run_var.sh
# (output in logs/run_var_<jobid>_<task>.out; fits in run_var.py's VAR_DIR)
# Finished areas are saved and skipped, so resubmitting (or a retry below) only fits what is missing.
#SBATCH --job-name=run_var
#SBATCH --time=0-02:00:00
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=16              # MPI ranks; must be a multiple of num_admm (8)
#SBATCH --cpus-per-task=2
#SBATCH --mem=32GB
#SBATCH --array=0-41
#SBATCH --output=logs/run_var_%A_%a.out

source ~/.bashrc
conda activate ${CONDA_ENV:-fffb}                 # env from environment.yml
unset XDG_RUNTIME_DIR
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=2

module load openmpi/5.0.8
export OMPI_MCA_psec=^munge
export OMPI_MCA_rmaps_base_mapping_policy=slot
export OMPI_MCA_hwloc_base_binding_policy=core
# pyuoi's ADMM ranks each test convergence on their own copy of an Allreduce result. Open MPI's default allreduce
# can sum in a different order on different ranks, so a residual right at the tolerance lets the leader stop while
# its workers iterate on -> deadlock. The basic linear allreduce gives bit-identical results on every rank.
export OMPI_MCA_coll=^han,sm,adapt
export OMPI_MCA_coll_tuned_use_dynamic_rules=1
export OMPI_MCA_coll_tuned_allreduce_algorithm=1

cd "$SLURM_SUBMIT_DIR"                         # submit from this folder
# rare MPI hangs remain possible: each attempt gets 10 min (a healthy task takes a few), up to 10 attempts
for attempt in $(seq 1 10); do
    echo "attempt $attempt"
    timeout --kill-after=30 600 mpirun -n $SLURM_NTASKS python run_var.py $SLURM_ARRAY_TASK_ID && break
done
