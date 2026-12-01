#!/bin/bash
#BSUB -q hpc
#BSUB -J cyp_conformers10
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 04:00
#BSUB -o outputs/cyp_conformers10.%J.out
#BSUB -e outputs/cyp_conformers10.%J.err
set -euo pipefail

# Starter directory submission. (venv setup before submitting)
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Ten conformers per molecule into data/conformers10 through reusing exisiting splits
# Rerunning reuses existing conformer files 
python -u prepare_conformers_multi.py --data data --folder conformers10 \
    --num-conformers 10 --workers 8 --seed 42

    
