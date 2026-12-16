#!/bin/bash
# Corrida de prueba de MC-GPU: 300 proyecciones con 1e6 historias cada una.
# Sirve para comprobar que todo funciona y para medir la velocidad de la GPU.
#
# Enviar desde ~/hackaton, una vez por tipo de GPU:
#   sbatch -p nukwa-v100 kabre/prueba.slurm
#   sbatch -p nukwa-l40s kabre/prueba.slurm
#
# En Kabré las GPU no están declaradas como recurso de Slurm (GRES = null),
# así que no se usa --gres. Cada nodo nukwa tiene una sola GPU: pedimos el
# nodo completo (--exclusive) para que nadie más la use mientras medimos.

#SBATCH --job-name=mcgpu-prueba
#SBATCH --partition=nukwa-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log

module purge
module load gcc/12.4.0
module load cuda/12.4.0
cd "$SLURM_SUBMIT_DIR"

echo "== Nodo: $(hostname)  Partición: $SLURM_JOB_PARTITION  Trabajo: $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
date
time ./kabre/MCGPU_v1.3/MC-GPU_v1.3.x phantom4_esc3_prueba.in
date
