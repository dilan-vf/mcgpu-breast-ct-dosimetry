"""
Paso 4. Archivo de entrada de MC-GPU v1.3 para el escáner 3 (Koning).

Uso:
  python 04_generar_input.py phantom4 --modo prueba    # corrida corta para validar
  python 04_generar_input.py phantom4 --modo larga     # corrida para la figura

Geometría (MC-GPU v1.3, verificada en el código fuente):
  - La fuente gira alrededor de un eje paralelo a Z que pasa por
    fuente + dirección * (distancia fuente-eje). Ponemos la fuente en
    (xc, yc - SID, z_pared) apuntando a +Y, así el eje de giro cae en el
    centro (xc, yc) del volumen y el plano de la órbita en la pared torácica.
  - MEDIO CONO: MC-GPU v1.3 solo emite un cono simétrico arriba y abajo del
    rayo central, y el detector queda centrado en ese rayo. Lo emulamos con
    un detector del doble de alto: la mitad del cono que apunta hacia la
    mama reproduce el haz clínico y la otra mitad sale de la caja de vóxeles
    (fuera de ella MC-GPU supone vacío) y no deposita dosis. Coste: la mitad
    de las historias se desperdician; por eso la dosis por fotón "clínica"
    es el doble de la que da MC-GPU por historia.
  - Las historias del archivo de entrada son POR PROYECCIÓN (MC-GPU v1.3
    repite el valor en cada proyección y luego normaliza la dosis por
    historias x proyecciones).
  - El detector no influye en la dosis; solo define la colimación (aperturas
    negativas = el haz cubre justo el detector). Usamos píxeles de 1,94 cm
    (100 veces el real): con 1,94 mm cada corrida escribía 1,1 GB de imágenes
    de proyección que no necesitamos; así son unos 20 x 30 píxeles.
"""

import argparse

from mcgpu_comun import ESCANER3, cargar_json, guardar_json

MODOS = {
    # historias por proyección. Con el medio cono emulado, los fotones
    # "clínicos" son la mitad de las historias simuladas.
    "prueba": 1.0e6,     # 3e8 en total: segundos en GPU, sirve para validar todo
    "larga": 6.7e8,      # 2e11 en total = 1e11 fotones en el medio cono clínico
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefijo")
    ap.add_argument("--modo", choices=MODOS, default="prueba")
    ap.add_argument("--historias", type=float, help="historias por proyección (anula --modo)")
    ap.add_argument("--proyecciones", type=int, default=ESCANER3["n_proyecciones"])
    ap.add_argument("--espectro", default="W49kV_HVL1.41mmAl.spc")
    ap.add_argument("--materiales", default="materiales", help="carpeta con los .mcgpu.gz de VICTRE")
    ap.add_argument("--semilla", type=int, default=271828182)
    ap.add_argument("--hilos-bloque", type=int, default=128, help="hilos CUDA por bloque (múltiplo de 32)")
    ap.add_argument("--hist-hilo", type=int, default=150, help="historias por hilo de GPU")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--pixel-det-cm", type=float, default=1.94,
                    help="píxel del detector (cm). No cambia la dosis; píxeles gruesos = imágenes pequeñas")
    args = ap.parse_args()

    g = cargar_json(f"{args.prefijo}_geometria.json")
    nx, ny, nz = g["dims_xyz"]
    xc, yc = g["centro_giro_cm_xy"]
    zf = g["z_fuente_cm"]
    sid, sdd = ESCANER3["sid_cm"], ESCANER3["sdd_cm"]

    hist = args.historias or MODOS[args.modo]
    sufijo = args.modo if not args.historias else f"{hist:.1e}".replace("+", "").replace(".", "p")
    if args.semilla != ap.get_default("semilla"):
        sufijo += f"_s{args.semilla}"          # lotes con semillas distintas no se pisan
    etiqueta = f"{args.prefijo}_esc3_{sufijo}"
    n_proj = args.proyecciones
    d_ang = 360.0 / n_proj

    # Detector: ancho real; alto real x 2 para emular el medio cono
    ancho = ESCANER3["det_ancho_cm"]
    alto = 2 * ESCANER3["det_alto_cm"]
    npx_u = round(ancho / args.pixel_det_cm)
    npx_v = round(alto / args.pixel_det_cm)

    mats = "\n".join(f"{args.materiales}/{m['archivo']:<40s} # material {m['id']}: {m['tejido']}"
                     for m in g["materiales"])

    texto = f"""# >>>> INPUT FILE FOR MC-GPU v1.3 >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#
#  Hackaton HPC School 2026 - dosimetria virtual en BCT (Mettivier et al. 2024, fig. 2)
#  Fantoma: {args.prefijo} ({nx} x {ny} x {nz} voxeles), fG = {100*g['fraccion_glandular_masa']:.2f} %
#  Escaner 3 (Koning): 49 kV, SID {sid} cm, SDD {sdd} cm, {n_proj} proyecciones en 360 grados
#  Medio cono emulado: detector de {ancho:.1f} x {alto:.1f} cm (alto real x 2) centrado
#  en la pared toracica (z = {zf:.4f} cm); la mitad del cono que no ve la mama sale al vacio.
#  Historias por proyeccion: {hist:.3e}; total simulado {hist*n_proj:.3e}
#  (equivalente a {hist*n_proj/2:.3e} fotones del medio cono clinico)
#

#[SECTION SIMULATION CONFIG v.2009-05-12]
{hist:.6e}                    # TOTAL NUMBER OF HISTORIES, OR SIMULATION TIME IN SECONDS IF VALUE < 100000
{args.semilla}                       # RANDOM SEED (ranecu PRNG)
{args.gpu}                               # GPU NUMBER TO USE WHEN MPI IS NOT USED, OR TO BE AVOIDED IN MPI RUNS
{args.hilos_bloque}                             # GPU THREADS PER CUDA BLOCK (multiple of 32)
{args.hist_hilo}                             # SIMULATED HISTORIES PER GPU THREAD

#[SECTION SOURCE v.2011-07-12]
{args.espectro}           # X-RAY ENERGY SPECTRUM FILE
{xc:.5f} {yc - sid:.5f} {zf:.5f}         # SOURCE POSITION: X Y Z [cm]
0.0  1.0  0.0                   # SOURCE DIRECTION COSINES: U V W
-1.0 -1.0                       # POLAR AND AZIMUTHAL APERTURES FOR THE FAN BEAM [degrees] (input negative to cover the whole detector)

#[SECTION IMAGE DETECTOR v.2009-12-02]
{etiqueta}_imagen.dat          # OUTPUT IMAGE FILE NAME
{npx_u} {npx_v}                         # NUMBER OF PIXELS IN THE IMAGE: Nx Nz
{ancho:.3f} {alto:.3f}                   # IMAGE SIZE (width, height): Dx Dz [cm]
{sdd:.3f}                          # SOURCE-TO-DETECTOR DISTANCE (detector set in front of the source, perpendicular to the initial direction)

#[SECTION CT SCAN TRAJECTORY v.2011-10-25]
{n_proj}                             # NUMBER OF PROJECTIONS (beam must be perpendicular to Z axis, set to 1 for a single projection)
{d_ang:.6f}                        # ANGLE BETWEEN PROJECTIONS [degrees] (360/num_projections for full CT)
0.0 5000.0                      # ANGLES OF INTEREST (projections outside the input interval will be skipped)
{sid:.3f}                          # SOURCE-TO-ROTATION AXIS DISTANCE (rotation radius, axis parallel to Z)
0.0                             # VERTICAL TRANSLATION BETWEEN PROJECTIONS (HELICAL SCAN)

#[SECTION DOSE DEPOSITION v.2012-12-12]
YES                             # TALLY MATERIAL DOSE? [YES/NO] (electrons not transported, x-ray energy locally deposited at interaction)
YES                             # TALLY 3D VOXEL DOSE? [YES/NO] (dose measured separately for each voxel)
{etiqueta}_dosis.dat           # OUTPUT VOXEL DOSE FILE NAME
1 {nx}                          # VOXEL DOSE ROI: X-index min max (first voxel has index 1)
1 {ny}                          # VOXEL DOSE ROI: Y-index min max
1 {nz}                          # VOXEL DOSE ROI: Z-index min max

#[SECTION VOXELIZED GEOMETRY FILE v.2009-11-30]
{g['archivo_vox']}                 # VOXEL GEOMETRY FILE (penEasy 2008 format; .gz accepted)

#[SECTION MATERIAL FILE LIST v.2009-11-30]
{mats}

# >>>> END INPUT FILE >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
"""
    ruta = f"{etiqueta}.in"
    with open(ruta, "w") as f:
        f.write(texto)

    # Memoria en la GPU (lo dominante): vóxeles float2 + tally de dosis ulonglong2
    nvox = nx * ny * nz
    mem_gb = (nvox * 8 + nvox * 16 + npx_u * npx_v * 4 * 8) / 1e9
    guardar_json(f"{etiqueta}_corrida.json", dict(
        input=ruta, historias_por_proyeccion=hist, proyecciones=n_proj,
        historias_totales=hist * n_proj, fotones_medio_cono=hist * n_proj / 2,
        dims_roi_xyz=[nx, ny, nz], dosis_raw=f"{etiqueta}_dosis.dat.raw",
        incertidumbre_raw=f"{etiqueta}_dosis.dat_PercentRelError2sigma.raw",
        memoria_gpu_gb_aprox=mem_gb,
    ))
    print(f"Escrito {ruta}")
    print(f"  {n_proj} proyecciones de {d_ang:.3f} grados; {hist:.2e} historias por proyección "
          f"({hist*n_proj:.2e} en total, {hist*n_proj/2:.2e} en el medio cono clínico)")
    print(f"  Fuente en ({xc:.3f}, {yc - sid:.3f}, {zf:.3f}) cm; eje de giro en ({xc:.3f}, {yc:.3f})")
    print(f"  Detector {npx_u} x {npx_v} píxeles, {ancho:.1f} x {alto:.1f} cm, SDD {sdd} cm")
    print(f"  Memoria de GPU estimada: {mem_gb:.2f} GB (V100: 16 o 32 GB; L40S: 48 GB)")
    print(f"  Salida de dosis: {etiqueta}_dosis.dat.raw (float32, eV/g por historia)")


if __name__ == "__main__":
    main()
