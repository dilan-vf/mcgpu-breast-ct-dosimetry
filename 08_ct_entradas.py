"""
08_ct_entradas.py — Entradas de MC-GPU para simular el EXAMEN de CT de mama
(las 300 proyecciones con un detector realista) y reconstruir una imagen.

La corrida de dosis (04_generar_input.py) usaba un detector de 20 x 30 píxeles
porque solo nos interesaba la dosis. Aquí es al revés: lo que se guarda son las
proyecciones, y la dosis no se registra (ya la tenemos).

Qué hace:
  1. Calcula la sombra de la mama en el detector para los 360 grados y elige un
     detector que la cubra con margen (píxel de 0,776 mm = 4 x 4 píxeles del
     panel real de 0,194 mm).
  2. Elige las historias por proyección para que la fluencia por unidad de
     ángulo sólido sea la clínica (la que da MGD = 5 mGy, de la corrida de
     dosis: 7,81e12 fotones del medio cono). Con un detector más chico, el cono
     simulado es más chico y hacen falta menos historias para el mismo ruido.
  3. Reparte las 300 proyecciones en --trabajos entradas (rangos de ángulo con
     "ANGLES OF INTEREST"), cada una con su semilla: son trabajos independientes
     para un arreglo de Slurm.
  4. Escribe el escaneo en aire (I0): una proyección sin mama y con más
     historias, para normalizar (como el "blank scan" de un CT real).

Uso (en la carpeta hackaton):
  python 08_ct_entradas.py phantom4
  python 08_ct_entradas.py phantom4 --fraccion-dosis 0.5   # media dosis: más ruido, la mitad de tiempo

Salida:
  phantom4_ct_t01.in ... phantom4_ct_t10.in, phantom4_ct_aire.in, aire.vox.gz
  phantom4_ct.json         geometría y parámetros que necesita 09_reconstruir_ct.py
  tareas_ct.txt            una entrada por línea (la lee kabre/ct.slurm)
"""
import argparse
import gzip
import json
import math

import numpy as np

from mcgpu_comun import ESCANER3

FOTONES_5mGy_MEDIO_CONO = 7.81e12   # de la corrida de dosis (análisis 652552)


def angulo_solido_rect(a, b, d):
    """Ángulo sólido de un rectángulo de semilados a, b centrado a distancia d."""
    return 4 * math.asin(a * b / math.sqrt((a * a + d * d) * (b * b + d * d)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefijo")
    ap.add_argument("--trabajos", type=int, default=10, help="en cuántos trabajos repartir las proyecciones")
    ap.add_argument("--pixel-cm", type=float, default=0.0776, help="tamaño de píxel del detector (cm)")
    ap.add_argument("--margen-cm", type=float, default=1.0, help="margen alrededor de la sombra de la mama")
    ap.add_argument("--fraccion-dosis", type=float, default=1.0, help="1 = dosis clínica (MGD 5 mGy)")
    ap.add_argument("--historias", type=float, help="historias por proyección (anula el cálculo clínico)")
    ap.add_argument("--proyecciones", type=int, default=ESCANER3["n_proyecciones"])
    ap.add_argument("--factor-aire", type=float, default=4.0, help="historias del escaneo en aire / por proyección")
    ap.add_argument("--espectro", default="W49kV_HVL1.41mmAl.spc")
    ap.add_argument("--materiales", default="materiales")
    ap.add_argument("--hilos-bloque", type=int, default=128)
    ap.add_argument("--semilla", type=int, default=2001)
    args = ap.parse_args()
    p = args.prefijo

    with open(f"{p}_geometria.json") as fh:
        g = json.load(fh)
    lab = np.load(f"{p}_etiquetas.npy")
    if g["pared_toracica"] == "fin":
        lab = lab[::-1]
    nx, ny, nz = g["dims_xyz"]
    dx, dy, dz = g["voxel_cm_xyz"]
    xc, yc = g["centro_giro_cm_xy"]
    zf = g["z_fuente_cm"]
    sid, sdd = ESCANER3["sid_cm"], ESCANER3["sdd_cm"]

    # --- 1. Sombra de la mama en el detector para todos los ángulos ---
    ocup = lab > 0
    kz = np.nonzero(ocup.any(axis=(1, 2)))[0]
    proy_xy = ocup.any(axis=0)
    jy, ix = np.nonzero(proy_xy)
    # radio máximo de la mama alrededor del eje de giro (esquinas de los vóxeles)
    r_max = 0.0
    for sx in (0, 1):
        for sy in (0, 1):
            r = np.hypot((ix + sx) * dx - xc, (jy + sy) * dy - yc)
            r_max = max(r_max, float(r.max()))
    z_lo, z_hi = kz.min() * dz - zf, (kz.max() + 1) * dz - zf
    mag_max = sdd / (sid - r_max)
    u_max = r_max * mag_max
    v_max = max(abs(z_lo), abs(z_hi)) * mag_max
    ancho = 2 * (u_max + args.margen_cm)
    alto = 2 * (v_max + args.margen_cm)
    npu = int(math.ceil(ancho / args.pixel_cm / 2)) * 2
    npv = int(math.ceil(alto / args.pixel_cm / 2)) * 2
    ancho, alto = npu * args.pixel_cm, npv * args.pixel_cm
    print(f"Mama: radio máximo alrededor del eje {r_max:.2f} cm, de z = {z_lo:.2f} a {z_hi:.2f} cm "
          f"respecto de la fuente; aumento máximo {mag_max:.3f}")
    print(f"Detector: {npu} x {npv} píxeles de {args.pixel_cm*10:.3f} mm = {ancho:.2f} x {alto:.2f} cm "
          f"(sombra de la mama: ±{u_max:.2f} x ±{v_max:.2f} cm)")

    # --- 2. Historias por proyección para la fluencia clínica ---
    omega_dosis = angulo_solido_rect(ESCANER3["det_ancho_cm"] / 2, ESCANER3["det_alto_cm"], sdd)  # cono emulado (alto x 2)
    omega_ct = angulo_solido_rect(ancho / 2, alto / 2, sdd)
    hist_emulado = 2 * FOTONES_5mGy_MEDIO_CONO / args.proyecciones      # historias por proyección en la corrida de dosis
    hist = args.historias or hist_emulado * omega_ct / omega_dosis * args.fraccion_dosis
    total = hist * args.proyecciones
    # bloques CUDA <= 65535: historias por hilo suficientes
    hist_hilo = int(math.ceil(hist / (args.hilos_bloque * 60000) / 50) * 50)
    hist_hilo = max(hist_hilo, 50)
    print(f"Ángulo sólido: cono del CT / cono de la corrida de dosis = {omega_ct/omega_dosis:.3f}")
    print(f"Historias por proyección: {hist:.3e} (dosis {'clínica' if not args.historias else 'a mano'} "
          f"x {args.fraccion_dosis:g}); total {total:.3e}; {hist_hilo} historias por hilo")
    for nombre, v in (("L40S", 2.064e9), ("V100", 1.134e9)):
        print(f"  Tiempo estimado en una {nombre}: {total / v / 60:.0f} min "
              f"({total / v / 60 / args.trabajos:.1f} min por trabajo de {args.proyecciones // args.trabajos} proyecciones)")

    # --- 3. Entradas por rango de proyecciones ---
    d_ang = 360.0 / args.proyecciones
    ang0 = 270.0      # MC-GPU: fuente inicial en -y => ángulo inicial 270 grados
    mats = "\n".join(f"{args.materiales}/{m['archivo']:<40s} # material {m['id']}: {m['tejido']}"
                     for m in g["materiales"])

    def entrada(nombre, historias, semilla, n_proj, roi, vox, comentario):
        return f"""# >>>> INPUT FILE FOR MC-GPU v1.3 >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#  Hackaton HPC School 2026 - CT de mama simulado (proyecciones para reconstruir)
#  {comentario}
#
#[SECTION SIMULATION CONFIG v.2009-05-12]
{historias:.6e}                    # TOTAL NUMBER OF HISTORIES, OR SIMULATION TIME IN SECONDS IF VALUE < 100000
{semilla}                       # RANDOM SEED (ranecu PRNG)
0                               # GPU NUMBER TO USE WHEN MPI IS NOT USED, OR TO BE AVOIDED IN MPI RUNS
{args.hilos_bloque}                             # GPU THREADS PER CUDA BLOCK (multiple of 32)
{hist_hilo}                             # SIMULATED HISTORIES PER GPU THREAD

#[SECTION SOURCE v.2011-07-12]
{args.espectro}           # X-RAY ENERGY SPECTRUM FILE
{xc:.5f} {yc - sid:.5f} {zf:.5f}         # SOURCE POSITION: X Y Z [cm]
0.0  1.0  0.0                   # SOURCE DIRECTION COSINES: U V W
-1.0 -1.0                       # POLAR AND AZIMUTHAL APERTURES FOR THE FAN BEAM [degrees] (input negative to cover the whole detector)

#[SECTION IMAGE DETECTOR v.2009-12-02]
{nombre}_imagen.dat          # OUTPUT IMAGE FILE NAME
{npu} {npv}                         # NUMBER OF PIXELS IN THE IMAGE: Nx Nz
{ancho:.4f} {alto:.4f}                   # IMAGE SIZE (width, height): Dx Dz [cm]
{sdd:.3f}                          # SOURCE-TO-DETECTOR DISTANCE (detector set in front of the source, perpendicular to the initial direction)

#[SECTION CT SCAN TRAJECTORY v.2011-10-25]
{n_proj}                             # NUMBER OF PROJECTIONS (beam must be perpendicular to Z axis, set to 1 for a single projection)
{d_ang:.6f}                        # ANGLE BETWEEN PROJECTIONS [degrees] (360/num_projections for full CT)
{roi[0]:.6f} {roi[1]:.6f}                      # ANGLES OF INTEREST (projections outside the input interval will be skipped)
{sid:.3f}                          # SOURCE-TO-ROTATION AXIS DISTANCE (rotation radius, axis parallel to Z)
0.0                             # VERTICAL TRANSLATION BETWEEN PROJECTIONS (HELICAL SCAN)

#[SECTION DOSE DEPOSITION v.2012-12-12]
YES                             # TALLY MATERIAL DOSE? [YES/NO] (electrons not transported, x-ray energy locally deposited at interaction)
NO                              # TALLY 3D VOXEL DOSE? [YES/NO] (dose measured separately for each voxel)
{nombre}_dosis.dat           # OUTPUT VOXEL DOSE FILE NAME
1 1                             # VOXEL DOSE ROI: X-index min max (first voxel has index 1)
1 1                             # VOXEL DOSE ROI: Y-index min max
1 1                             # VOXEL DOSE ROI: Z-index min max

#[SECTION VOXELIZED GEOMETRY FILE v.2009-11-30]
{vox}                 # VOXEL GEOMETRY FILE (penEasy 2008 format; .gz accepted)

#[SECTION MATERIAL FILE LIST v.2009-11-30]
{mats}

# >>>> END INPUT FILE >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
"""

    tareas = []
    cortes = np.linspace(0, args.proyecciones, args.trabajos + 1).round().astype(int)
    for t in range(args.trabajos):
        k0, k1 = cortes[t], cortes[t + 1] - 1
        roi = (ang0 + k0 * d_ang - d_ang / 2, ang0 + k1 * d_ang + d_ang / 2)
        nombre = f"{p}_ct"
        ruta = f"{p}_ct_t{t + 1:02d}.in"
        with open(ruta, "w") as fh:
            fh.write(entrada(nombre, hist, args.semilla + t, args.proyecciones, roi, g["archivo_vox"],
                             f"Trabajo {t + 1} de {args.trabajos}: proyecciones {k0} a {k1} "
                             f"({roi[0]:.2f} a {roi[1]:.2f} grados)"))
        tareas.append(ruta)

    # --- 4. Escaneo en aire: un solo vóxel de aire, una proyección ---
    with gzip.open("aire.vox.gz", "wb") as fh:
        fh.write(b"[SECTION VOXELS HEADER v.2008-04-13]\n1 1 1   No. OF VOXELS IN X,Y,Z\n"
                 b"0.100000 0.100000 0.100000   VOXEL SIZE (cm) ALONG X,Y,Z\n"
                 b" 1                  COLUMN NUMBER WHERE MATERIAL ID IS LOCATED\n"
                 b" 2                  COLUMN NUMBER WHERE THE MASS DENSITY IS LOCATED\n"
                 b" 0                  BLANK LINES AT END OF X,Y-CYCLES (1=YES,0=NO)\n"
                 b"[END OF VXH SECTION]\n1 0.001225\n")
    ruta = f"{p}_ct_aire.in"
    with open(ruta, "w") as fh:
        fh.write(entrada(f"{p}_ct_aire", hist * args.factor_aire, args.semilla + 999, 1, (0.0, 5000.0),
                         "aire.vox.gz", "Escaneo en aire (I0): sin mama, una proyeccion"))
    tareas.append(ruta)
    with open("tareas_ct.txt", "w") as fh:
        fh.write("\n".join(tareas) + "\n")

    info = dict(prefijo=p, proyecciones=args.proyecciones, d_ang_grados=d_ang, angulo_inicial_grados=ang0,
                sid_cm=sid, sdd_cm=sdd, npu=npu, npv=npv, pixel_cm=args.pixel_cm,
                centro_giro_cm_xy=[xc, yc], z_fuente_cm=zf, historias_por_proyeccion=hist,
                historias_totales=total, fraccion_dosis=args.fraccion_dosis, historias_a_mano=bool(args.historias),
                caja_cm_xyz=g["caja_cm_xyz"], trabajos=args.trabajos,
                imagen_patron=f"{p}_ct_imagen.dat_%04d.raw", aire=f"{p}_ct_aire_imagen.dat.raw")
    with open(f"{p}_ct.json", "w") as fh:
        json.dump(info, fh, indent=2)
    print(f"Escritas {len(tareas)} entradas (lista en tareas_ct.txt) y {p}_ct.json")
    mb = npu * npv * 4 * 5 / 1e6
    print(f"Disco: {mb:.1f} MB por proyección en .raw ({mb * args.proyecciones / 1e3:.2f} GB en total); "
          f"los .dat de texto se borran al terminar cada trabajo")


if __name__ == "__main__":
    main()
