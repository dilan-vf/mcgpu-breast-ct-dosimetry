#!/bin/bash
# Regenera las figuras de dosis y del CT simulado a partir de resultados ya calculados
# (no vuelve a correr MC-GPU). Útil después de cambiar rótulos o estilos de las figuras.
#
#   phantom4_dosis_cortes.png      05_figura_dosis.py (necesita los 10 mapas de dosis de los lotes)
#                                  o, si ya no están, 06_redibujar_cortes.py (phantom4_dosis_mGy.npy)
#   phantom4_vista3d.png           06_vista3d.py
#   phantom4_vista3d_articulo.png  06_vista3d.py --estilo articulo
#   phantom4_ct_cortes.png         09_reconstruir_ct.py (necesita las 300 proyecciones y el escaneo en aire)
#
# Enviar desde ~/hackaton:
#   sbatch kabre/figuras.slurm
# Si los scripts actualizados están en otra carpeta (p. ej. figuras_en/):
#   sbatch --export=ALL,SCRIPTS=figuras_en kabre/figuras.slurm

#SBATCH --job-name=figuras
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
S="${SCRIPTS:-.}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-20}
export OMP_PROC_BIND=close OMP_PLACES=cores
echo "== Nodo: $(hostname)  Scripts: $S  Python: $(python3 --version 2>&1)"

# 1. Cortes de dosis
if [ "$(ls phantom4_esc3_2p0e09_s10*_dosis.dat.raw 2>/dev/null | wc -l)" -eq 10 ]; then
    time python3 "$S/05_figura_dosis.py" phantom4 phantom4_esc3_2p0e09_s10*_corrida.json
elif [ -f phantom4_dosis_mGy.npy ]; then
    echo "Los mapas de los lotes ya no están: se redibuja desde phantom4_dosis_mGy.npy"
    time python3 "$S/06_redibujar_cortes.py" --vmin 4 --vmax 11 --zfrac 0.33 --salida phantom4_dosis_cortes.png
else
    echo "AVISO: no hay mapas de dosis; se omite phantom4_dosis_cortes.png"
fi

# 2. Vistas 3D
if [ -f phantom4_dosis_mGy.npy ]; then
    time python3 "$S/06_vista3d.py" phantom4
    time python3 "$S/06_vista3d.py" phantom4 --estilo articulo
else
    echo "AVISO: no está phantom4_dosis_mGy.npy; se omiten las vistas 3D"
fi

# 3. CT simulado (reconstrucción FDK completa, unos 2 minutos)
if [ "$(ls phantom4_ct_imagen.dat_*.raw 2>/dev/null | wc -l)" -ge 300 ]; then
    time python3 "$S/09_reconstruir_ct.py" phantom4
else
    echo "AVISO: faltan proyecciones del CT; se omite phantom4_ct_cortes.png"
fi

ls -la phantom4_dosis_cortes.png phantom4_vista3d.png phantom4_vista3d_articulo.png phantom4_ct_cortes.png 2>/dev/null
tar czf figuras_en.tgz $(ls phantom4_dosis_cortes.png phantom4_vista3d.png phantom4_vista3d_articulo.png phantom4_ct_cortes.png 2>/dev/null)
echo "Listo: figuras_en.tgz"
