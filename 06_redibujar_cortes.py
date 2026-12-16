"""
Paso 6. Redibujar los cortes de dosis con otra escala, otro corte u otra paleta,
sin volver a procesar los lotes (usa el mapa final que guardó el script 05).

Uso, en tu computadora (necesita numpy y matplotlib):
  py 06_redibujar_cortes.py                                   # escala 2-10 mGy, coronal al centro
  py 06_redibujar_cortes.py --vmin 4 --vmax 11 --zfrac 0.33   # como la versión original
  py 06_redibujar_cortes.py --cmap magma --salida prueba.png

Archivos que necesita en la misma carpeta:
  phantom4_dosis_mGy.npy    (de Kabré, lo escribe el script 05; 276 MB)
  phantom4_etiquetas.npy    (ya lo tienes)
  phantom4_geometria.json   (ya lo tienes)

Opciones:
  --zfrac    posición del corte coronal entre la pared torácica (0) y el pezón (1)
  --perfil   agrega un panel con la dosis glandular media según la profundidad
"""

import argparse
import copy
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefijo", default="phantom4")
    ap.add_argument("--vmin", type=float, default=2.0)
    ap.add_argument("--vmax", type=float, default=10.0)
    ap.add_argument("--cmap", default="inferno", help="paleta de matplotlib (inferno, magma, hot, gnuplot2...)")
    ap.add_argument("--zfrac", type=float, default=0.5, help="corte coronal: 0 = pared torácica, 1 = pezón")
    ap.add_argument("--perfil", action="store_true", help="agregar el perfil de dosis según la profundidad")
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()

    D = np.load(f"{args.prefijo}_dosis_mGy.npy")
    lab = np.load(f"{args.prefijo}_etiquetas.npy")
    with open(f"{args.prefijo}_geometria.json") as f:
        geo = json.load(f)
    dx, dy, dz = geo["voxel_cm_xyz"]
    if geo["pared_toracica"] == "fin":
        D, lab = D[::-1], lab[::-1]
    nz, ny, nx = D.shape

    ocupados = np.nonzero((lab > 0).reshape(nz, -1).any(axis=1))[0]
    z0, z1 = ocupados[0], ocupados[-1]
    zcor = int(round(z0 + args.zfrac * (z1 - z0)))
    # Centro de la mama en el corte coronal elegido (para los cortes axial y sagital)
    yy, xx = np.nonzero(lab[(z0 + z1) // 2] > 0)
    yc, xc = int(round(yy.mean())), int(round(xx.mean()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = copy.copy(plt.get_cmap(args.cmap))
    cmap.set_bad("black")
    cortes = [
        (np.ma.masked_where(lab[zcor] == 0, D[zcor]), f"Coronal (z = {zcor*dz:.1f} cm)", dy / dx, "upper"),
        (np.ma.masked_where(lab[:, yc, :] == 0, D[:, yc, :]), "Axial", dz / dx, "lower"),
        (np.ma.masked_where(lab[:, :, xc] == 0, D[:, :, xc]), "Sagital", dz / dy, "lower"),
    ]
    npan = 4 if args.perfil else 3
    fig, ax = plt.subplots(1, npan, figsize=(4.4 * npan, 4.8), facecolor="black")
    for a, (img, titulo, asp, origen) in zip(ax, cortes):
        im = a.imshow(img, cmap=cmap, vmin=args.vmin, vmax=args.vmax, origin=origen,
                      aspect=asp, interpolation="nearest")
        a.set_title(titulo, color="white")
        a.set_xticks([]); a.set_yticks([])
        a.set_facecolor("black")
    # Marca de la altura del corte coronal en las vistas laterales
    for a in ax[1:3]:
        a.axhline(zcor, color="white", lw=0.6, ls=":")

    if args.perfil:
        a = ax[3]
        zs, dg, da = [], [], []
        for z in range(z0, z1 + 1):
            g = lab[z] == 2
            ad = lab[z] == 1
            if g.sum() > 50 and ad.sum() > 50:
                zs.append(z * dz); dg.append(D[z][g].mean()); da.append(D[z][ad].mean())
        a.set_facecolor("black")
        a.plot(zs, dg, color="#f4a259", label="glandular")
        a.plot(zs, da, color="#b07cc6", label="adiposo")
        a.axhline(D[lab == 2].mean(), color="white", lw=0.8, ls="--", label="MGD")
        a.set_xlabel("distancia a la pared torácica (cm)", color="white")
        a.set_ylabel("dosis media en el corte (mGy)", color="white")
        a.tick_params(colors="white")
        for s in a.spines.values():
            s.set_color("white")
        ley = a.legend(frameon=False)
        for t in ley.get_texts():          # compatible con matplotlib antiguos
            t.set_color("white")
        a.set_title("Perfil de profundidad", color="white")

    cb = fig.colorbar(im, ax=ax[:3], shrink=0.85, pad=0.02)
    cb.set_label("Dosis absorbida (mGy)", color="white")
    cb.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    fig.suptitle(f"Phantom 4, escáner 3 (49 kV), MGD = {D[lab == 2].mean():.2f} mGy  -  "
                 f"escala {args.vmin:g} a {args.vmax:g} mGy", color="white")
    salida = args.salida or f"{args.prefijo}_cortes_{args.vmin:g}-{args.vmax:g}mGy_z{args.zfrac:g}.png"
    fig.savefig(salida, dpi=150, facecolor="black")
    print(f"Escrito {salida}")


if __name__ == "__main__":
    main()
