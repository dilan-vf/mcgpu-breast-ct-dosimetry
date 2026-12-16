"""
Paso 5. Promedio de lotes, normalización y figura tipo Mettivier et al. 2024, fig. 2.

Uso (en Kabré, dentro de un trabajo: kabre/analisis.slurm):
  python3 05_figura_dosis.py phantom4 phantom4_esc3_2p0e09_s10*_corrida.json

Qué hace:
  1. Lee los mapas de dosis de los lotes UNO POR UNO (cada mapa ocupa 553 MB
     en memoria) y acumula la media y la varianza con el algoritmo de Welford,
     así nunca hay más de tres mapas en memoria.
  2. Incertidumbre por lotes, como el artículo: error estándar = desviación
     entre lotes / sqrt(N). NO se usa el archivo de error de MC-GPU v1.3, que
     subestima el ruido unas 20 veces.
  3. Normaliza a dosis glandular media (MGD) = 5 mGy.
  4. Imprime estadísticas por tejido, perfil pared -> pezón y cupping coronal.
  5. Dibuja cortes coronal, axial y sagital (4 a 11 mGy, pared torácica abajo).
  6. Guarda el mapa normalizado (.npy y .raw + .mhd para ParaView o 3D Slicer)
     y el mapa de incertidumbre relativa.
"""

import argparse
import copy
import os

import numpy as np

from mcgpu_comun import cargar_json, leer_dosis_mcgpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefijo")
    ap.add_argument("corridas", nargs="+", help="archivos *_corrida.json (uno por lote)")
    ap.add_argument("--mgd", type=float, default=5.0)
    ap.add_argument("--vmin", type=float, default=4.0)
    ap.add_argument("--vmax", type=float, default=11.0)
    ap.add_argument("--salida", default=None, help="prefijo de los archivos de salida")
    args = ap.parse_args()
    sal = args.salida or f"{args.prefijo}_dosis"

    lab = np.load(f"{args.prefijo}_etiquetas.npy")
    geo = cargar_json(f"{args.prefijo}_geometria.json")
    dx, dy, dz = geo["voxel_cm_xyz"]
    g = lab == 2

    # --- 1 y 2. Media y varianza entre lotes (Welford), en mGy por historia ---
    n, hist_total = 0, 0.0
    media = m2 = None
    mgd_lotes = []
    for r in sorted(args.corridas):
        c = cargar_json(r)
        x = leer_dosis_mcgpu(c["dosis_raw"], c["dims_roi_xyz"], 1.0)   # mGy por historia
        n += 1
        hist_total += c["historias_totales"]
        mgd_lotes.append(x[g].mean())
        if media is None:
            media = x.copy()
            m2 = np.zeros_like(x)
        else:
            delta = x - media
            media += delta / n
            m2 += delta * (x - media)
        print(f"  lote {n:2d}: {c['dosis_raw']}  MGD/historia = {mgd_lotes[-1]:.4e} mGy")
        del x

    mgd_hist = media[g].mean()
    k = args.mgd / mgd_hist                     # historias simuladas para MGD = 5 mGy
    print(f"\n{n} lotes, {hist_total:.3e} historias simuladas en total")
    print(f"MGD por historia: {mgd_hist:.4e} mGy (dispersión entre lotes "
          f"{100*np.std(mgd_lotes, ddof=1)/np.mean(mgd_lotes):.2f} %)")
    print(f"MGD por fotón del medio cono clínico: {2*mgd_hist:.4e} mGy")
    print(f"MGD por (fotones por proyección): {2*mgd_hist*300:.3e} mGy  "
          f"(tablas 2 y S2, escáner 3, Phantom 1/2/3/10: 1,8 a 2,45e-10)")
    print(f"Fotones del medio cono para {args.mgd} mGy: {k/2:.3e} en total, "
          f"{k/2/300:.3e} por proyección")

    D = (media * k).astype(np.float32)          # mGy por examen con MGD = 5 mGy
    del media
    if n > 1:
        sem = np.sqrt(m2 / (n - 1) / n) * k
        rel = np.where(D > 0, sem / np.maximum(D, 1e-30), 0).astype(np.float32)
        del sem
        print(f"Incertidumbre por lotes (1 sigma, error estándar de la media):")
        for t, nombre in [(1, "adiposo"), (2, "glandular"), (3, "piel")]:
            print(f"  {nombre:9s}: mediana {100*np.median(rel[lab == t]):.2f} % por vóxel")
        np.save(f"{sal}_incertidumbre_relativa.npy", rel)
        del rel
    del m2

    # --- 4. Estadísticas por tejido ---
    print("\nDosis por tejido (MGD normalizada a 5 mGy):")
    for t, nombre in [(1, "adiposo"), (2, "glandular"), (3, "piel")]:
        v = D[lab == t]
        print(f"  {nombre:9s}: media {v.mean():5.2f} mGy, COV {100*v.std()/v.mean():5.1f} %, "
              f"percentil 5-95: {np.percentile(v, 5):.2f}-{np.percentile(v, 95):.2f} mGy")
    print(f"  Piel / MGD = {D[lab == 3].mean()/args.mgd:.2f}")

    # Pared torácica en z = 0 (si estuviera al final, se invierte)
    if geo["pared_toracica"] == "fin":
        D, lab = D[::-1], lab[::-1]
    nz, ny, nx = D.shape
    zs = np.nonzero((lab == 2).reshape(nz, -1).any(axis=1))[0]
    print("\nDosis glandular media por profundidad (desde la pared torácica):")
    for frac in (0.05, 0.25, 0.5, 0.75, 0.95):
        z = zs[int(frac * (len(zs) - 1))]
        print(f"  z = {z*dz:5.2f} cm: {D[z][lab[z] == 2].mean():5.2f} mGy")

    zc = int(np.nonzero((lab > 0).reshape(nz, -1).any(axis=1))[0].mean())
    yy, xx = np.nonzero(lab[zc] > 0)
    cy, cx = yy.mean(), xx.mean()
    r = np.hypot((np.arange(nx)[None, :] - cx) * dx, (np.arange(ny)[:, None] - cy) * dy)
    rmax = r[lab[zc] > 0].max()
    tej = (lab[zc] == 1) | (lab[zc] == 2)        # tejido interno, sin la piel
    print(f"\nCupping en el corte coronal z = {zc*dz:.2f} cm (adiposo + glandular, sin piel): "
          f"centro (r < {0.3*rmax:.1f} cm) {D[zc][tej & (r < 0.3*rmax)].mean():.2f} mGy, "
          f"periferia (r > {0.7*rmax:.1f} cm) {D[zc][tej & (r > 0.7*rmax)].mean():.2f} mGy")

    # --- 6. Guardar el volumen normalizado ---
    np.save(f"{sal}_mGy.npy", D)
    D.tofile(f"{sal}_mGy.raw")                   # float32, x más rápido, luego y, luego z
    with open(f"{sal}_mGy.mhd", "w") as f:
        f.write("ObjectType = Image\nNDims = 3\n"
                f"DimSize = {nx} {ny} {nz}\n"
                f"ElementSpacing = {dx*10:.4f} {dy*10:.4f} {dz*10:.4f}\n"
                "ElementType = MET_FLOAT\nByteOrder = False\n"
                f"ElementDataFile = {os.path.basename(sal)}_mGy.raw\n")
    print(f"\nGuardado: {sal}_mGy.npy, {sal}_mGy.raw + .mhd (abre el .mhd en ParaView o 3D Slicer)")

    # --- 5. Figura ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = copy.copy(plt.get_cmap("inferno"))   # compatible con Matplotlib antiguos (Kabré: 3.1)
    cmap.set_bad("black")
    zcor = zs[0] + (zs[-1] - zs[0]) // 3          # coronal a un tercio desde la pared
    yc, xc = int(round(cy)), int(round(cx))
    cortes = [
        (np.ma.masked_where(lab[zcor] == 0, D[zcor]), "Coronal", dy / dx, "upper"),
        (np.ma.masked_where(lab[:, yc, :] == 0, D[:, yc, :]), "Axial", dz / dx, "lower"),
        (np.ma.masked_where(lab[:, :, xc] == 0, D[:, :, xc]), "Sagittal", dz / dy, "lower"),
    ]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), facecolor="black")
    for a, (img, titulo, asp, origen) in zip(ax, cortes):
        im = a.imshow(img, cmap=cmap, vmin=args.vmin, vmax=args.vmax, origin=origen,
                      aspect=asp, interpolation="nearest")
        a.set_title(titulo, color="white")
        a.set_xticks([]); a.set_yticks([])
        a.set_facecolor("black")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Absorbed dose (mGy)", color="white")
    cb.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    fig.suptitle(f"Phantom 4, scanner 3 (49 kV), MGD = {args.mgd:g} mGy - MC-GPU on Kabré, "
                 f"{n} batches, {hist_total:.1e} histories", color="white")
    fig.savefig(f"{sal}_cortes.png", dpi=150, facecolor="black")
    print(f"Escrito {sal}_cortes.png")


if __name__ == "__main__":
    main()
