#!/bin/bash
# Run run_uoi.py:  sbatch run_uoi.sh   (output in logs/run_uoi_<jobid>.out)
#SBATCH --job-name=run_uoi
#SBATCH --time=0-00:30:00
#SBATCH --partition=ou_bcs_low
#SBATCH --nodes=1
#SBATCH --ntasks=16              # MPI ranks; must be a multiple of num_admm (8)
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
#SBATCH --output=logs/run_uoi_%j.out

source ~/.bashrc
conda activate ${CONDA_ENV:-fffb}                 # env from environment.yml
unset XDG_RUNTIME_DIR
export OMP_NUM_THREADS=2

module load openmpi/5.0.8
export OMPI_MCA_psec=^munge
export OMPI_MCA_rmaps_base_mapping_policy=slot
export OMPI_MCA_hwloc_base_binding_policy=core
export OMPI_MCA_coll=^han,sm,adapt                # identical allreduce on every rank (see run_var.sh)
export OMPI_MCA_coll_tuned_use_dynamic_rules=1
export OMPI_MCA_coll_tuned_allreduce_algorithm=1

cd "$SLURM_SUBMIT_DIR"                         # submit from this folder
mpirun -n $SLURM_NTASKS python run_uoi.py
