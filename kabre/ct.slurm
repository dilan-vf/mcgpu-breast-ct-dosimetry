#!/bin/bash
# CT de mama simulado: cada tarea del arreglo corre UNA entrada de MC-GPU
# (la línea N de tareas_ct.txt): 30 de las 300 proyecciones, o el escaneo en aire.
# Las tareas son independientes (cada una con su rango de ángulos y su semilla).
#
# Antes de enviar: python 08_ct_entradas.py phantom4  (escribe las entradas y tareas_ct.txt)
#
# Enviar desde ~/hackaton, repartiendo entre los dos tipos de GPU
# (líneas 1-10: proyecciones; línea 11: escaneo en aire):
#   sbatch -p nukwa-l40s --array=1-6,11 kabre/ct.slurm
#   sbatch -p nukwa-v100 --array=7-10   kabre/ct.slurm

#SBATCH --job-name=mcgpu-ct
#SBATCH --partition=nukwa-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=%x_%A_%a.log

module purge
module load gcc/12.4.0
module load cuda/12.4.0
cd "$SLURM_SUBMIT_DIR"

ENTRADA=$(sed -n "${SLURM_ARRAY_TASK_ID}p" tareas_ct.txt)
echo "== Nodo: $(hostname)  Partición: $SLURM_JOB_PARTITION  Tarea: $SLURM_ARRAY_TASK_ID  Entrada: $ENTRADA"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
if [ -z "$ENTRADA" ] || [ ! -f "$ENTRADA" ]; then
    echo "ERROR: no existe la entrada de la línea $SLURM_ARRAY_TASK_ID de tareas_ct.txt"; exit 1
fi
date
time ./kabre/MCGPU_v1.3/MC-GPU_v1.3.x "$ENTRADA"
date
# MC-GPU escribe cada proyección dos veces: en texto (.dat, ~6 MB) y en binario (.raw).
# Solo usamos el binario: borrar los de texto para no llenar el home.
find . -maxdepth 1 -name 'phantom4_ct*_imagen.dat*' ! -name '*.raw' -delete
echo "Proyecciones .raw en la carpeta: $(ls phantom4_ct_imagen.dat_*.raw 2>/dev/null | wc -l) de 300"
