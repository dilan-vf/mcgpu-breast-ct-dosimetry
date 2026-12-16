"""
Paso 1. Identificar el Phantom 4 en Zenodo 4529852 y extraerlo.

Uso (solo necesita numpy; no hace falta pydicom):
  python3 01_identificar_phantom.py uncompressed_dicom.zip                  # inventario
  python3 01_identificar_phantom.py uncompressed_dicom.zip --extraer 64     # extraer y recortar

Cómo es el zip (comprobado el 9 de diciembre de 2026):
  - uncompressed_dicom/UncompressedBreastN/Breast_uncompressedN_0001.dcm ...
    una carpeta por mama y un DICOM por corte coronal.
  - Todos los cortes son matrices de 512 x 512, 16 bits, sintaxis implícita
    little endian, valores 0 aire, 1 adiposo, 2 glandular, 3 piel.
  - Los DICOM NO traen PixelSpacing ni SliceThickness: el tamaño de vóxel de
    cada mama está en Breast_Metadata.xlsx (columnas "Breast n.",
    "Coronal pixel pitch (mm)" y "slicethickness (mm)").
  - El corte 0001 es el de la pared torácica.

Identificación del Phantom 4 (confirmada con la tabla S1 del suplemento):
  - Phantom 4 = mama 64 de Zenodo; matriz 410 x 410 x 411, vóxel
    0,3490 x 0,3490 x 0,2026 mm; adiposo 309,82 g, glandular 129,86 g,
    volumen de la mama (con piel) 458,00 cm3, fG 29,53 %.
  - La mama 64 tiene 436 cortes con tejido. Quitando los 25 primeros (lado de
    la pared torácica) quedan 411 y las masas coinciden con S1 al 0,1 %.
  - Convención de la tabla S1: en la fracción glandular cuentan la PIEL COMO
    ADIPOSO (masa "adiposa" = (N_adiposo + N_piel) x 0,93). Con eso salen
    exactos el 29,53 % del Phantom 4 y el 18,14 % del Phantom 1 (mama 1).
    No afecta a la MGD, que es la media de la dosis en los vóxeles glandulares.
  - Mettivier asume la mama centrada en el campo de visión: recortamos a
    410 x 410 alrededor del centro de la mama, así el eje de giro queda en
    el centro de la matriz.

Salida de --extraer: phantom4_etiquetas.npy (uint8, forma z, y, x) y phantom4_meta.json
"""

import argparse
import io
import re
import struct
import sys
import zipfile
from collections import defaultdict

import numpy as np

from mcgpu_comun import fraccion_glandular_masa, guardar_json

OBJETIVO_VOX_MM = (0.3490, 0.2026)
OBJETIVO_FG = 0.2953


# ---------------------------------------------------------------------------
# Lector mínimo de DICOM (suficiente para este conjunto de datos)
# ---------------------------------------------------------------------------
def leer_pixeles_dicom(buf):
    """
    Recorre los elementos de datos hasta (7FE0,0010) PixelData y devuelve la
    matriz. Admite VR explícita e implícita, little endian, sin compresión.
    """
    i = 132 if buf[128:132] == b"DICM" else 0
    filas = cols = None
    bits = 16
    while i < len(buf) - 8:
        g, e = struct.unpack_from("<HH", buf, i)
        vr = buf[i + 4:i + 6]
        if vr.isalpha() and vr.isupper():                       # VR explícita
            if vr in (b"OB", b"OW", b"SQ", b"UN", b"UT", b"OF"):
                largo, cab = struct.unpack_from("<I", buf, i + 8)[0], 12
            else:
                largo, cab = struct.unpack_from("<H", buf, i + 6)[0], 8
        else:                                                   # VR implícita
            largo, cab = struct.unpack_from("<I", buf, i + 4)[0], 8
        if (g, e) == (0x0028, 0x0010):
            filas = struct.unpack_from("<H", buf, i + cab)[0]
        elif (g, e) == (0x0028, 0x0011):
            cols = struct.unpack_from("<H", buf, i + cab)[0]
        elif (g, e) == (0x0028, 0x0100):
            bits = struct.unpack_from("<H", buf, i + cab)[0]
        elif (g, e) == (0x7FE0, 0x0010):
            tipo = "<u2" if bits == 16 else "u1"
            return np.frombuffer(buf, tipo, count=filas * cols, offset=i + cab).reshape(filas, cols)
        if largo == 0xFFFFFFFF:
            raise ValueError("Longitud indefinida: este lector mínimo no la admite")
        i += cab + largo
    raise ValueError("No encontré PixelData")


# ---------------------------------------------------------------------------
# Lector mínimo de .xlsx (es un zip con XML; evita depender de openpyxl)
# ---------------------------------------------------------------------------
def leer_metadatos(z):
    nombre = next(n for n in z.namelist() if n.endswith("Breast_Metadata.xlsx"))
    x = zipfile.ZipFile(io.BytesIO(z.read(nombre)))
    hoja = x.read("xl/worksheets/sheet1.xml").decode()
    meta = {}
    for fila in re.findall(r"<row[^>]*>(.*?)</row>", hoja, re.S)[1:]:
        celdas = {}
        for attrs, cont in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", fila, re.S):
            col = re.search(r'r="([A-Z]+)', attrs).group(1)
            v = re.search(r"<v>(.*?)</v>", cont or "")
            celdas[col] = v.group(1) if v else ""
        try:   # F = Breast n., G = pixel pitch (mm), H = espesor de corte (mm)
            meta[int(float(celdas["F"]))] = (float(celdas["G"]), float(celdas["H"]))
        except (KeyError, ValueError):
            pass
    return meta


def cortes_por_mama(z):
    grupos = defaultdict(list)
    for n in z.namelist():
        m = re.search(r"UncompressedBreast(\d+)/.*_(\d+)\.dcm$", n)
        if m:
            grupos[int(m.group(1))].append((int(m.group(2)), n))
    return {k: [n for _, n in sorted(v)] for k, v in grupos.items()}


def cargar_mama(z, nombres):
    return np.stack([leer_pixeles_dicom(z.read(n)) for n in nombres]).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", help="uncompressed_dicom.zip")
    ap.add_argument("--extraer", type=int, help="número de mama a extraer (64 = Phantom 4)")
    ap.add_argument("--nxy", type=int, default=410, help="tamaño del recorte coronal (vóxeles)")
    ap.add_argument("--quitar-pared", type=int, default=None,
                    help="cortes con tejido a quitar del lado de la pared torácica "
                         "(por defecto 25 para la mama 64, como el Phantom 4 del artículo; 0 en las demás)")
    ap.add_argument("--salida", default="phantom4")
    args = ap.parse_args()

    z = zipfile.ZipFile(args.zip)
    meta = leer_metadatos(z)
    cortes = cortes_por_mama(z)
    print(f"{len(cortes)} mamas en el zip, {len(meta)} con metadatos en el Excel.\n")

    if args.extraer is None:
        print(" mama   pixel (mm)  corte (mm)  cortes")
        for k in sorted(cortes):
            p, s = meta.get(k, (float("nan"), float("nan")))
            marca = "  <== vóxel del Phantom 4" if abs(p - OBJETIVO_VOX_MM[0]) < 5e-5 and \
                abs(s - OBJETIVO_VOX_MM[1]) < 5e-5 else ""
            print(f"{k:5d}   {p:9.4f}  {s:10.4f}  {len(cortes[k]):6d}{marca}")
        return

    k = args.extraer
    p, s = meta[k]
    vol = cargar_mama(z, cortes[k])
    vals = np.unique(vol)
    if not set(vals.tolist()) <= {0, 1, 2, 3}:
        sys.exit(f"Valores inesperados: {vals}")

    # Recorte en z: cortes con tejido, menos los que quitó el artículo en la
    # pared torácica (el corte 0001 es la pared)
    quitar = args.quitar_pared if args.quitar_pared is not None else (25 if k == 64 else 0)
    ocupados = np.nonzero((vol > 0).reshape(vol.shape[0], -1).any(axis=1))[0]
    vol = vol[ocupados[0] + quitar:ocupados[-1] + 1]
    print(f"Cortes con tejido: {ocupados[0]} a {ocupados[-1]}; se quitan {quitar} del lado de la pared")

    # Ventana nxy x nxy centrada en la mama (calculada después del recorte en z)
    zz, yy, xx = np.nonzero(vol > 0)
    ancho_x, ancho_y = xx.max() - xx.min() + 1, yy.max() - yy.min() + 1
    if max(ancho_x, ancho_y) > args.nxy:
        sys.exit(f"La mama mide {ancho_x} x {ancho_y} vóxeles: no cabe en {args.nxy}")
    cx, cy = (xx.min() + xx.max() + 1) // 2, (yy.min() + yy.max() + 1) // 2
    x0, y0 = cx - args.nxy // 2, cy - args.nxy // 2
    # Si la ventana se sale de la matriz original, se rellena con aire
    pad = args.nxy
    grande = np.pad(vol, ((0, 0), (pad, pad), (pad, pad)))
    rec = grande[zz.min():zz.max() + 1, y0 + pad:y0 + pad + args.nxy, x0 + pad:x0 + pad + args.nxy]
    assert (rec > 0).sum() == (vol > 0).sum(), "el recorte perdió tejido"

    n = np.bincount(rec.ravel(), minlength=4)
    fg = fraccion_glandular_masa(n[2], n[1])
    fg_s1 = fraccion_glandular_masa(n[2], n[1] + n[3])     # piel contada como adiposo
    v_vox = p * p * s / 1000.0                      # cm3
    print(f"Mama {k}: matriz original 512 x 512, vóxel {p} x {p} x {s} mm")
    print(f"  Recorte: {args.nxy} x {args.nxy} x {rec.shape[0]}, centrado en la mama "
          f"(desplazada {(cx-256)*p/10:+.2f}, {(cy-256)*p/10:+.2f} cm del centro de la matriz)")
    print(f"  Vóxeles: aire {n[0]}, adiposo {n[1]}, glandular {n[2]}, piel {n[3]}")
    print(f"  Masas (convención S1): adiposo + piel {(n[1]+n[3])*v_vox*0.93:.2f} g, "
          f"glandular {n[2]*v_vox*1.04:.2f} g; volumen de la mama (con piel) {(n[1]+n[2]+n[3])*v_vox:.2f} cm3")
    print(f"  Fracción glandular: {100*fg_s1:.2f} % con la convención S1 (artículo {100*OBJETIVO_FG:.2f} %); "
          f"{100*fg:.2f} % sin contar la piel")

    np.save(f"{args.salida}_etiquetas.npy", rec)
    guardar_json(f"{args.salida}_meta.json", dict(
        origen="Zenodo 4529852", mama=k, archivo=f"UncompressedBreast{k}",
        dims_xyz=[args.nxy, args.nxy, int(rec.shape[0])],
        voxel_mm_xyz=[p, p, s],
        recorte=dict(cortes_originales=[int(ocupados[0] + quitar), int(ocupados[-1])],
                     quitados_pared=int(quitar),
                     y=[int(y0), int(y0 + args.nxy)], x=[int(x0), int(x0 + args.nxy)]),
        voxeles=dict(aire=int(n[0]), adiposo=int(n[1]), glandular=int(n[2]), piel=int(n[3])),
        fraccion_glandular_masa=fg,
        fraccion_glandular_masa_convencion_S1=fg_s1,
        orden_npy="(z, y, x); z = 0 en la pared torácica",
    ))
    print(f"\nGuardado: {args.salida}_etiquetas.npy y {args.salida}_meta.json")


if __name__ == "__main__":
    main()
