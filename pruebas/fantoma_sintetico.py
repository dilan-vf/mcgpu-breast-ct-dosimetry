"""
Prueba de la cadena completa sin el DICOM real: genera una mama colgante
sintética (semielipsoide con piel y un núcleo glandular) con el mismo formato
que produce 01_identificar_phantom.py, y un espectro de prueba.

Uso: python pruebas/fantoma_sintetico.py [--pared inicio|fin]
"""

import argparse
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcgpu_comun import escribir_spc, guardar_json, fraccion_glandular_masa

ap = argparse.ArgumentParser()
ap.add_argument("--pared", choices=["inicio", "fin"], default="inicio")
ap.add_argument("--prefijo", default="sintetico")
ap.add_argument("--resolucion-real", action="store_true",
                help="410 x 410 x 411 vóxeles de 0,349 x 0,349 x 0,2026 mm, como el Phantom 4")
args = ap.parse_args()

if args.resolucion_real:
    dx = dy = 0.03490
    dz = 0.02026
    nx = ny = 410
    nz = 411
else:
    dx = dy = 0.20   # cm
    dz = 0.20
    nx = ny = 72     # 14,4 cm, como el Phantom 4 (410 x 0,349 mm = 14,3 cm)
    nz = 42          # 8,4 cm
R0, L = 5.5, 7.5          # radio en la pared torácica y largo hasta el pezón (cm)

x = (np.arange(nx) + 0.5) * dx - nx * dx / 2
y = (np.arange(ny) + 0.5) * dy - ny * dy / 2
z = (np.arange(nz) + 0.5) * dz                      # distancia a la pared torácica
Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

mama = (X**2 + Y**2) / R0**2 + Z**2 / L**2 <= 1.0
vol = np.zeros((nz, ny, nx), np.uint8)
vol[mama] = 1                                        # adiposo
glandula = ((X / 2.8)**2 + ((Y - 0.5) / 2.2)**2 + ((Z - 2.5) / 2.2)**2) <= 1.0
vol[mama & glandula] = 2                             # glandular

# Piel: vóxeles de mama con algún vecino de aire (no en la cara de la pared)
pad = np.pad(mama, 1, constant_values=False)
pad[0] = pad[1]                                      # la pared torácica no es borde
vecino_aire = np.zeros_like(mama)
for eje in range(3):
    for s in (-1, 1):
        vecino_aire |= ~np.roll(pad, s, axis=eje)[1:-1, 1:-1, 1:-1]
vol[mama & vecino_aire] = 3

if args.pared == "fin":
    vol = vol[::-1].copy()                           # pezón hacia z = 0

n = np.bincount(vol.ravel(), minlength=4)
fg = fraccion_glandular_masa(n[2], n[1])
np.save(f"{args.prefijo}_etiquetas.npy", vol)
guardar_json(f"{args.prefijo}_meta.json", dict(
    origen="sintético", archivo="-", tipo="prueba",
    dims_xyz=[nx, ny, nz], voxel_mm_xyz=[dx * 10, dy * 10, dz * 10],
    voxeles=dict(aire=int(n[0]), adiposo=int(n[1]), glandular=int(n[2]), piel=int(n[3])),
    fraccion_glandular_masa=fg, orden_npy="(z, y, x)"))
print(f"Fantoma sintético {nx}x{ny}x{nz}, pared al {args.pared}, fG = {100*fg:.1f} %")

# Espectro de prueba (NO es el del escáner): Kramers para W a 49 kV filtrado
# con 2 mm de Al usando los caminos libres medios del archivo de material.
def mu_aluminio(e_eV):
    ruta = os.path.join(os.path.dirname(__file__), "Aluminum__5-120keV.mcgpu.gz")
    if not os.path.exists(ruta):
        return None
    datos = []
    with gzip.open(ruta, "rt") as f:
        for linea in f:
            if linea.startswith("#"):
                if datos:
                    break
                continue
            datos.append([float(v) for v in linea.split()[:5]])
    d = np.array(datos)
    return 1.0 / np.interp(e_eV, d[:, 0], d[:, 4])    # 1/cm, a densidad nominal

e_inf = np.arange(5000.0, 49000.0, 500.0)
e_c = e_inf + 250.0
phi = (49000.0 - e_c) / e_c                             # Kramers
mu = mu_aluminio(e_c)
if mu is not None:
    phi *= np.exp(-mu * 0.20)
escribir_spc("espectro_prueba.spc", e_inf, phi / phi.sum(), 49000.0,
             comentarios=["Espectro de PRUEBA (Kramers + 2 mm Al): solo para validar la cadena"])
print("Escrito espectro_prueba.spc")
