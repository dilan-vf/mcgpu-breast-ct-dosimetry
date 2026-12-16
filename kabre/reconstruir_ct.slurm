#!/bin/bash
# Reconstrucción FDK del CT simulado en un nodo de CPU.
# Python prepara las proyecciones (logaritmo, ponderación, filtro rampa) y la
# retroproyección corre en C con OpenMP (kabre/fdk_retro.c), que se compila aquí.
# Con --barrido-hilos se repite la retroproyección con 1, 2, 4, 8, 16 y 20 hilos
# para medir el escalado fuerte (ley de Amdahl, como en la sesión de CPU).
#
# Enviar desde ~/hackaton cuando estén las 300 proyecciones y el escaneo en aire:
#   sbatch kabre/reconstruir_ct.slurm

#SBATCH --job-name=ct-recon
#SBATCH --partition=kura-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log

module purge
module load gcc/12.4.0
module load intelpython/3.7
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20}
export OMP_PROC_BIND=close OMP_PLACES=cores
echo "== Nodo: $(hostname)  CPUs: $OMP_NUM_THREADS  $(lscpu | grep 'Model name' | sed 's/  */ /g')"
time python3 09_reconstruir_ct.py phantom4 --barrido-hilos
