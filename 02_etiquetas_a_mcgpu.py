"""
Paso 2. Convertir el volumen de etiquetas al formato de vóxeles de MC-GPU.

Uso:
  python 02_etiquetas_a_mcgpu.py phantom4

Lee phantom4_etiquetas.npy y phantom4_meta.json (del paso 1) y escribe:
  phantom4.vox.gz         geometría en formato penEasy 2008 (lo lee MC-GPU)
  phantom4_geometria.json datos para el paso 4 (centro, pared torácica...)
  phantom4_cortes.png     cortes centrales para comprobar la orientación

Formato penEasy que espera load_voxels() de MC-GPU v1.3:
  [SECTION VOXELS HEADER v.2008-04-13]
  Nx Ny Nz
  dx dy dz           (cm)
  ...
  [END OF VXH SECTION]
  material densidad   <- una línea por vóxel; x varía más rápido, luego y, luego z
"""

import argparse
import gzip
import time

import numpy as np

from mcgpu_comun import TEJIDOS, fraccion_glandular_masa, guardar_json, cargar_json


def detectar_pared_toracica(vol):
    """
    La mama cuelga: el corte con más tejido está junto a la pared torácica y
    el área disminuye hacia el pezón. Comparamos el área (vóxeles no aire)
    en los extremos ocupados del eje z.
    """
    area = (vol > 0).reshape(vol.shape[0], -1).sum(axis=1)
    ocupados = np.nonzero(area)[0]
    k0, k1 = ocupados[0], ocupados[-1]
    n = max(3, len(ocupados) // 20)          # promedio en el 5 % de cada extremo
    a_ini = area[k0:k0 + n].mean()
    a_fin = area[k1 - n + 1:k1 + 1].mean()
    return ("inicio" if a_ini > a_fin else "fin"), area, (k0, k1)


def escribir_vox_gz(ruta, vol, vox_cm, nivel_gzip=6):
    """
    Cada vóxel es una línea de ancho fijo "m d.dddddd\\n" (11 bytes), así que
    podemos armar el texto de un corte entero con indexación de NumPy en vez
    de un bucle de Python sobre 69 millones de vóxeles.
    """
    lineas = [f"{mid:d} {rho:8.6f}\n".encode() for _, mid, _, rho, _ in TEJIDOS]
    ancho = len(lineas[0])
    assert all(len(l) == ancho for l in lineas), "las líneas deben tener el mismo ancho"
    tabla = np.frombuffer(b"".join(lineas), dtype=np.uint8).reshape(len(lineas), ancho)
    etiqueta_a_fila = np.zeros(256, dtype=np.uint8)
    for fila, (etq, _, _, _, _) in enumerate(TEJIDOS):
        etiqueta_a_fila[etq] = fila

    nz, ny, nx = vol.shape
    with gzip.open(ruta, "wb", compresslevel=nivel_gzip) as f:
        f.write(b"[SECTION VOXELS HEADER v.2008-04-13]\n")
        f.write(f"{nx} {ny} {nz}   No. OF VOXELS IN X,Y,Z\n".encode())
        f.write(f"{vox_cm[0]:.6f} {vox_cm[1]:.6f} {vox_cm[2]:.6f}   VOXEL SIZE (cm) ALONG X,Y,Z\n".encode())
        f.write(b" 1                  COLUMN NUMBER WHERE MATERIAL ID IS LOCATED\n")
        f.write(b" 2                  COLUMN NUMBER WHERE THE MASS DENSITY IS LOCATED\n")
        f.write(b" 0                  BLANK LINES AT END OF X,Y-CYCLES (1=YES,0=NO)\n")
        f.write(b"[END OF VXH SECTION]\n")
        for k in range(nz):                       # un corte z por iteración
            filas = etiqueta_a_fila[vol[k]]       # (ny, nx), x más rápido en C
            f.write(tabla[filas].tobytes())


def figura_cortes(vol, ruta, titulo, vox_cm, lado):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(["black", "#7a7a7a", "#e0e0e0", "white"])
    if lado == "fin":
        vol = vol[::-1]                 # pared torácica abajo en las vistas laterales
    nz, ny, nx = vol.shape
    dx, dy, dz = vox_cm
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(vol[nz // 2], cmap=cmap, vmin=0, vmax=3, aspect=dy / dx)
    ax[0].set_title(f"coronal (central slice)")
    ax[1].imshow(vol[:, ny // 2, :], cmap=cmap, vmin=0, vmax=3, aspect=dz / dx, origin="lower")
    ax[1].set_title("axial (chest wall at the bottom)")
    ax[2].imshow(vol[:, :, nx // 2], cmap=cmap, vmin=0, vmax=3, aspect=dz / dy, origin="lower")
    ax[2].set_title("sagittal (chest wall at the bottom)")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(titulo + "  (black air, dark gray adipose, light gray glandular, white skin)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefijo", help="prefijo usado en el paso 1 (p. ej. phantom4)")
    ap.add_argument("--gzip", type=int, default=6, help="nivel de compresión (1 rápido, 9 pequeño)")
    ap.add_argument("--sin-figura", action="store_true")
    args = ap.parse_args()

    vol = np.load(f"{args.prefijo}_etiquetas.npy")
    meta = cargar_json(f"{args.prefijo}_meta.json")
    nz, ny, nx = vol.shape
    assert [nx, ny, nz] == meta["dims_xyz"], "dimensiones del .npy y del .json no coinciden"
    vox_cm = [v / 10.0 for v in meta["voxel_mm_xyz"]]

    # --- Recuento de tejidos y comprobaciones ---------------------------------
    n = np.bincount(vol.ravel(), minlength=4)
    fg = fraccion_glandular_masa(n[2], n[1])
    v_vox = vox_cm[0] * vox_cm[1] * vox_cm[2]
    vol_mama = (n[1] + n[2] + n[3]) * v_vox
    print(f"Volumen de mama (piel incluida): {vol_mama:.1f} cm3")
    print(f"Fracción glandular por masa: {100*fg:.2f} %")

    # --- Orientación: dónde está la pared torácica ------------------------------
    lado, area, (k0, k1) = detectar_pared_toracica(vol)
    lz = nz * vox_cm[2]
    z_pared = 0.0 if lado == "inicio" else lz
    print(f"Cortes ocupados: z = {k0} a {k1}; pared torácica al {lado} del eje z "
          f"(área {area[k0]} vs {area[k1]} vóxeles) -> z_fuente = {z_pared:.4f} cm")

    # Centro del volumen en el plano coronal = eje de giro del escáner.
    # Los fantomas conservan la posición del examen clínico (el volumen
    # reconstruido está centrado en el eje de giro), así que usamos el centro
    # de la matriz, no el centroide de la mama.
    xc, yc = nx * vox_cm[0] / 2, ny * vox_cm[1] / 2
    kc = k0 if lado == "inicio" else k1
    yy, xx = np.nonzero(vol[kc] > 0)
    cx, cy = (xx.mean() + 0.5) * vox_cm[0], (yy.mean() + 0.5) * vox_cm[1]
    diam = 2 * np.sqrt(len(xx) * vox_cm[0] * vox_cm[1] / np.pi)
    print(f"Centro de giro (centro de la matriz): x = {xc:.3f}, y = {yc:.3f} cm")
    print(f"Centroide de la mama en la pared torácica: x = {cx:.3f}, y = {cy:.3f} cm "
          f"(desplazamiento {np.hypot(cx-xc, cy-yc):.2f} cm); diámetro equivalente {diam:.1f} cm")

    # --- Escritura del archivo de vóxeles ---------------------------------------
    ruta_vox = f"{args.prefijo}.vox.gz"
    t0 = time.time()
    escribir_vox_gz(ruta_vox, vol, vox_cm, args.gzip)
    import os
    print(f"Escrito {ruta_vox}: {os.path.getsize(ruta_vox)/1e6:.1f} MB comprimido, "
          f"{nx*ny*nz*11/1e6:.0f} MB de texto, en {time.time()-t0:.0f} s")

    guardar_json(f"{args.prefijo}_geometria.json", dict(
        archivo_vox=ruta_vox,
        dims_xyz=[nx, ny, nz], voxel_cm_xyz=vox_cm,
        caja_cm_xyz=[nx * vox_cm[0], ny * vox_cm[1], lz],
        centro_giro_cm_xy=[xc, yc],
        pared_toracica=lado, z_fuente_cm=z_pared,
        cortes_ocupados=[int(k0), int(k1)],
        centroide_pared_cm_xy=[cx, cy], diametro_pared_cm=diam,
        volumen_mama_cm3=vol_mama, fraccion_glandular_masa=fg,
        voxeles=dict(aire=int(n[0]), adiposo=int(n[1]), glandular=int(n[2]), piel=int(n[3])),
        materiales=[dict(id=mid, tejido=nom, etiqueta_dicom=etq, densidad=rho, archivo=arch)
                    for etq, mid, nom, rho, arch in TEJIDOS],
    ))
    print(f"Escrito {args.prefijo}_geometria.json")

    if not args.sin_figura:
        figura_cortes(vol, f"{args.prefijo}_cortes.png", f"{args.prefijo}: fG = {100*fg:.2f} %", vox_cm, lado)
        print(f"Escrito {args.prefijo}_cortes.png")


if __name__ == "__main__":
    main()
