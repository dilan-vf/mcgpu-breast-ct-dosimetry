/*
 * fdk_retro.c — Retroproyección FDK (Feldkamp-Davis-Kress) en CPU con OpenMP.
 *
 * Es el paso caro de la reconstrucción: para cada proyección (en serie) y cada
 * vóxel (en paralelo), se calcula dónde cae el vóxel en el detector, se
 * interpola el valor filtrado y se suma con el peso SID^2 / t^2.
 * Las proyecciones ya vienen ponderadas y filtradas desde Python (09_reconstruir_ct.py).
 *
 * El bucle exterior es sobre proyecciones para que cada hilo lea una sola
 * proyección (~0,5 MB, cabe en caché) en vez de saltar entre 300.
 *
 * Compilar:  gcc -O3 -march=native -fopenmp -shared -fPIC fdk_retro.c -o fdk_retro.so
 */
#include <math.h>
#include <omp.h>

/* geom: 7 valores por proyección: Sx, Sy, Sz (fuente), dx, dy (dirección
   central), ux, uy (eje u del detector); el eje v es +z. Unidades: cm. */
void retroproyectar(const float *q, int nproj, int npv, int npu, const double *geom,
                    double sid, double da, double db,
                    float *vol, int nx, int ny, int nz,
                    double x0, double y0, double z0, double vx, double vy, double vz,
                    double dbeta, int hilos)
{
    if (hilos > 0) omp_set_num_threads(hilos);
    const double ca = 0.5 * npu - 0.5, cb = 0.5 * npv - 0.5;
    for (int k = 0; k < nproj; k++) {
        const double *g = geom + 7 * k;
        const double Sx = g[0], Sy = g[1], Sz = g[2], dx = g[3], dy = g[4], ux = g[5], uy = g[6];
        const float *qk = q + (long)k * npv * npu;
        const double escala = 0.5 * dbeta * sid * sid;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int iz = 0; iz < nz; iz++) {
            for (int iy = 0; iy < ny; iy++) {
                const double pz = z0 + (iz + 0.5) * vz - Sz;
                const double py = y0 + (iy + 0.5) * vy - Sy;
                float *fila = vol + ((long)iz * ny + iy) * nx;
                for (int ix = 0; ix < nx; ix++) {
                    const double px = x0 + (ix + 0.5) * vx - Sx;
                    const double t = px * dx + py * dy;            /* distancia a lo largo del rayo central */
                    const double it = 1.0 / t;
                    const double a = sid * (px * ux + py * uy) * it; /* coordenadas en el detector virtual del eje */
                    const double b = sid * pz * it;
                    const double fa = a / da + ca, fb = b / db + cb;
                    const int ia = (int)floor(fa), ib = (int)floor(fb);
                    if (ia < 0 || ib < 0 || ia >= npu - 1 || ib >= npv - 1) continue;
                    const double wa = fa - ia, wb = fb - ib;
                    const float *r0 = qk + (long)ib * npu + ia, *r1 = r0 + npu;
                    const double val = (1 - wb) * ((1 - wa) * r0[0] + wa * r0[1]) + wb * ((1 - wa) * r1[0] + wa * r1[1]);
                    fila[ix] += (float)(escala * it * it * val);
                }
            }
        }
    }
}
