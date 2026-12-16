#!/bin/bash
# Lotes de MC-GPU como arreglo de trabajos (job array). Cada tarea del
# arreglo simula el mismo examen con otra semilla: S = 1000 + número de tarea.
#
# Antes de enviar:
#   1. Generar las entradas phantom4_esc3_<HIST>_s1001.in ... _s1010.in
#      con 04_generar_input.py (--historias y --semilla).
#   2. Poner abajo en HIST el mismo texto que llevan esos nombres.
#   3. Ajustar --time a la duración medida en la prueba, con margen
#      (las particiones nukwa-v100 y nukwa-l40s permiten 4 h como máximo).
#
# Enviar desde ~/hackaton, repartiendo los lotes entre los dos tipos de GPU:
#   sbatch -p nukwa-v100 --array=1-4  kabre/lotes.slurm
#   sbatch -p nukwa-l40s --array=5-10 kabre/lotes.slurm

#SBATCH --job-name=mcgpu-lote
#SBATCH --partition=nukwa-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=%x_%A_%a.log

HIST="2p0e09"     # 2e9 historias por proyección (6e11 por lote)

module purge
module load gcc/12.4.0
module load cuda/12.4.0
cd "$SLURM_SUBMIT_DIR"

S=$((1000 + SLURM_ARRAY_TASK_ID))
ENTRADA="phantom4_esc3_${HIST}_s${S}.in"
echo "== Nodo: $(hostname)  Partición: $SLURM_JOB_PARTITION  Tarea: $SLURM_ARRAY_TASK_ID  Entrada: $ENTRADA"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
if [ ! -f "$ENTRADA" ]; then
    echo "ERROR: no existe $ENTRADA"; exit 1
fi
date
time ./kabre/MCGPU_v1.3/MC-GPU_v1.3.x "$ENTRADA"
date
