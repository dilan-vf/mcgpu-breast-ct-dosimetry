#!/bin/bash
# Análisis de los lotes: promedio, incertidumbre, normalización a MGD = 5 mGy,
# figura de cortes y volumen para la vista 3D (script 05).
#
# Lee 10 mapas de 276 MB y usa unos 2 GB de memoria: por eso va por la cola
# y no en el nodo de acceso. No necesita GPU, así que va a una partición de CPU.
#
# Antes de enviar: poner en MODULO_PYTHON el módulo que tenga numpy y
# matplotlib (ver la comprobación en la guía).
#
# Enviar desde ~/hackaton:
#   sbatch kabre/analisis.slurm
# Si la partición kura-debug no está permitida para la cuenta de taller:
#   sbatch -p nukwa-debug kabre/analisis.slurm

#SBATCH --job-name=mcgpu-analisis
#SBATCH --partition=kura-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log

MODULO_PYTHON="intelpython/3.7"   # tiene numpy 1.17 y matplotlib 3.1 (python/3.9.23 no trae numpy)
HIST="2p0e09"

module purge
module load "$MODULO_PYTHON"
cd "$SLURM_SUBMIT_DIR"
echo "== Nodo: $(hostname)  Python: $(python3 --version 2>&1)"
python3 -c "import numpy, matplotlib; print('numpy', numpy.__version__, 'matplotlib', matplotlib.__version__)" || exit 1

time python3 05_figura_dosis.py phantom4 phantom4_esc3_${HIST}_s10*_corrida.json
