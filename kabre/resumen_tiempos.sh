#!/bin/bash
# Tabla de tiempos a partir de los .log de MC-GPU (prueba o lotes).
#
# Uso, desde ~/hackaton:
#   bash kabre/resumen_tiempos.sh mcgpu-prueba_*.log
#   bash kabre/resumen_tiempos.sh mcgpu-lote_*.log
#
# Columnas:
#   GPU                  nombre que reporta nvidia-smi
#   historias            total simulado (MC-GPU redondea hacia arriba)
#   hist/s               velocidad media de las proyecciones, sin las 5 primeras
#                        (la GPU tarda un poco en alcanzar su ritmo)
#   transporte_s         tiempo de Monte Carlo puro
#   inicio_fin_s         lectura del fantoma, escritura de resultados, etc.

printf "%-28s %-26s %12s %12s %13s %13s\n" "log" "GPU" "historias" "hist/s" "transporte_s" "inicio_fin_s"
for f in "$@"; do
    awk -v archivo="$(basename "$f")" '
        NR == 2 { split($0, a, ","); gpu = a[1] }
        /Speed \[x-rays\/s\]:/ { n++; if (n > 5) { s += $NF; m++ } }
        /Time spent in the Monte Carlo transport only:/ { t = $(NF-1) }
        /Time spent in initialization, reporting and clean up:/ { ti = $(NF-1) }
        /Total number of simulated x rays:/ { h = $NF }
        END {
            v = (m > 0) ? s / m : 0
            printf "%-28s %-26s %12.3e %12.3e %13s %13s\n", archivo, substr(gpu, 1, 26), h, v, t, ti
        }' "$f"
done
