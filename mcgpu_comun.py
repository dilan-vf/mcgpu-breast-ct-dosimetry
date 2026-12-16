"""
Parámetros compartidos del proyecto (hackatón HPC School 2026).

Reproducción cualitativa de la figura 2 de Mettivier et al. 2024,
Phys. Med. Biol. 69:045028: Phantom 4 en el escáner 3 (Koning, 49 kV).

Todas las distancias que van al archivo de entrada de MC-GPU están en cm.
"""

import gzip
import json
import numpy as np

# ---------------------------------------------------------------------------
# Materiales: etiqueta del DICOM de Zenodo -> material de MC-GPU
#   DICOM: 0 aire, 1 adiposo, 2 glandular, 3 piel
#   MC-GPU: los materiales se numeran desde 1, en el orden de la lista de
#           archivos de material del .in
# Densidades de Mettivier et al. 2024 (sección 2.2), en g/cm3.
# ---------------------------------------------------------------------------
TEJIDOS = [
    # (etiqueta DICOM, id MC-GPU, nombre, densidad, archivo de material)
    (0, 1, "aire",      1.225e-3, "air__5-120keV.mcgpu.gz"),
    (1, 2, "adiposo",   0.93,     "adipose__5-120keV.mcgpu.gz"),
    (2, 3, "glandular", 1.04,     "glandular__5-120keV.mcgpu.gz"),
    (3, 4, "piel",      1.09,     "skin__5-120keV.mcgpu.gz"),
]
RHO = {nombre: rho for _, _, nombre, rho, _ in TEJIDOS}

# ---------------------------------------------------------------------------
# Escáner 3 (Koning), tabla 1 de Mettivier et al. 2024
# ---------------------------------------------------------------------------
ESCANER3 = dict(
    kV=49.0,
    filtracion_al_mm=1.76,
    hvl_al_mm=1.41,
    energia_media_keV=30.0,
    sid_cm=65.0,            # fuente-isocentro
    idd_cm=27.3,            # isocentro-detector
    n_proyecciones=300,     # en 360 grados
    det_pix_u=2000,         # píxeles en dirección transversal (supuesto)
    det_pix_v=1500,         # píxeles a lo largo del eje de giro (supuesto)
    det_pitch_cm=0.0194,
)
ESCANER3["sdd_cm"] = ESCANER3["sid_cm"] + ESCANER3["idd_cm"]          # 92.3 cm
ESCANER3["det_ancho_cm"] = ESCANER3["det_pix_u"] * ESCANER3["det_pitch_cm"]  # 38.8
ESCANER3["det_alto_cm"] = ESCANER3["det_pix_v"] * ESCANER3["det_pitch_cm"]   # 29.1

# Conversión de unidades de dosis de MC-GPU: 1 eV/g = 1.602176634e-16 Gy
EV_POR_G_A_mGy = 1.602176634e-19 / 1e-3 * 1e3   # = 1.602e-13 mGy


def fraccion_glandular_masa(n_glandular, n_adiposo):
    """Ecuación 1 de Mettivier: fracción glandular por masa (sin piel)."""
    mg = n_glandular * RHO["glandular"]
    ma = n_adiposo * RHO["adiposo"]
    return mg / (mg + ma)


def escribir_spc(ruta, e_inf_eV, peso, e_max_eV, comentarios=()):
    """
    Escribe un espectro en el formato que lee MC-GPU (init_energy_spectrum):
      - líneas con '#' son comentarios
      - cada línea: energía inferior del bin [eV]  probabilidad relativa
      - la última línea: energía superior del último bin y una probabilidad
        negativa, que marca el final
    MC-GPU admite como máximo 255 bins (MAX_ENERGY_BINS = 256).
    """
    e_inf_eV = np.asarray(e_inf_eV, float)
    peso = np.asarray(peso, float)
    if len(e_inf_eV) > 255:
        raise ValueError("MC-GPU v1.3 admite como máximo 255 bins de energía")
    if np.any(np.diff(e_inf_eV) <= 0):
        raise ValueError("Las energías deben ser crecientes")
    if e_inf_eV[0] < 5000:
        raise ValueError("Los archivos de material empiezan en 5 keV")
    with open(ruta, "w") as f:
        for c in comentarios:
            f.write(f"# {c}\n")
        for e, p in zip(e_inf_eV, peso):
            f.write(f"{e:.1f}  {p:.6e}\n")
        f.write(f"{e_max_eV:.1f}  -1\n")


def leer_spc(ruta):
    """Lee un .spc de MC-GPU y devuelve (bordes_eV, pesos)."""
    bordes, pesos = [], []
    with open(ruta) as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue
            e, p = map(float, linea.split()[:2])
            bordes.append(e)
            if p < 0:
                break
            pesos.append(p)
    return np.array(bordes), np.array(pesos)


def leer_dosis_mcgpu(ruta_raw, dims_roi_xyz, historias_totales):
    """
    Lee el .raw de dosis de MC-GPU v1.3 y lo devuelve en mGy por examen.

    MC-GPU escribe float32 en eV/g POR HISTORIA, normalizado por
    (historias por proyección x número de proyecciones). Multiplicando por
    ese total se obtiene la dosis del examen simulado.
    Orden en disco: x varía más rápido, luego y, luego z -> forma (z, y, x).
    """
    nx, ny, nz = dims_roi_xyz
    d = np.fromfile(ruta_raw, dtype=np.float32)
    if d.size != nx * ny * nz:
        raise ValueError(f"Tamaño inesperado: {d.size} != {nx*ny*nz}")
    return d.reshape(nz, ny, nx).astype(np.float64) * historias_totales * EV_POR_G_A_mGy


def historias_reales(ruta_log):
    """
    MC-GPU redondea hacia arriba las historias de cada proyección (múltiplo de
    bloques x hilos x historias por hilo) y normaliza la dosis por el total
    real. Este total aparece al final de la salida estándar.
    """
    with open(ruta_log) as f:
        for linea in f:
            if "Total number of simulated x rays" in linea:
                return float(linea.split(":")[1])
    raise ValueError("No encontré el total de historias en la salida de MC-GPU")


def guardar_json(ruta, datos):
    with open(ruta, "w") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)


def cargar_json(ruta):
    with open(ruta) as f:
        return json.load(f)
