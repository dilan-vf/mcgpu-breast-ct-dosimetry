#!/bin/bash
# Compilar MC-GPU v1.3 en Kabré.
#
# Uso, en el nodo de acceso y desde la carpeta del proyecto:
#   cd ~/hackaton
#   bash kabre/compilar_mcgpu.sh
#
# La documentación de Kabré permite compilar en el nodo de acceso; lo que no
# se debe hacer ahí es ejecutar las simulaciones (eso va por la cola).
#
# Decisiones:
#  - cuda/12.4.0: CUDA 13 ya no compila para Volta (V100, sm_70) y además
#    eliminó funciones antiguas que MC-GPU usa (cudaThreadExit, clockRate).
#  - gcc/12.4.0: compilador de C/C++ compatible con CUDA 12.4.
#  - Sin MPI: una GPU por trabajo; el paralelismo lo dan los lotes.
#  - Un solo ejecutable con código para sm_70 (V100) y sm_89 (L40S).
#  - Los encabezados helper_*.h son los de cuda-samples v12.4 (ya no vienen
#    con el toolkit de CUDA); están en kabre/cuda_samples_common/.
#  - zlib (-lz) para leer phantom4.vox.gz: instalada en el sistema de Kabré.

set -e
module purge
module load gcc/12.4.0
module load cuda/12.4.0
echo "== Compiladores"
gcc --version | head -1
nvcc --version | tail -2

cd "$(dirname "$0")/MCGPU_v1.3"
nvcc MC-GPU_v1.3.cu -o MC-GPU_v1.3.x \
    -O3 -use_fast_math -m64 -DUSING_CUDA \
    -I. -I../cuda_samples_common \
    -lz \
    -gencode arch=compute_70,code=sm_70 \
    -gencode arch=compute_89,code=sm_89 \
    -Wno-deprecated-declarations

echo "== Listo"
ls -la MC-GPU_v1.3.x
