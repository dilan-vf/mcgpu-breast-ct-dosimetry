"""
Paso 6. Vista 3D del mapa de dosis (como los paneles "3D view" de la figura 2).

Uso (en Kabré, después del paso 5; unos 1 a 2 minutos, ~4 GB de memoria):
  CMD="module load intelpython/3.7; python3 06_vista3d.py phantom4"
  sbatch -p kura-debug --mem=16G -t 20 -J vista3d -o vista3d_%j.log --wrap "$CMD"

  Versión "estilo artículo" (no reemplaza la anterior; escribe otro archivo):
  CMD="module load intelpython/3.7; python3 06_vista3d.py phantom4 --estilo articulo"
  sbatch -p kura-debug --mem=16G -t 20 -J vista3d -o vista3d_art_%j.log --wrap "$CMD"

Entrada: phantom4_dosis_mGy.npy (paso 5), phantom4_etiquetas.npy, phantom4_geometria.json
Salida:
  phantom4_vista3d.png             render 3D (estilo "local"): el color es la dosis del lugar
  phantom4_vista3d_articulo.png    render 3D (estilo "articulo"): el brillo se acumula
                                   a lo largo de la vista (dosis x espesor atravesado)
  phantom4_vista3d_mGy.raw + .mhd  volumen limpio para ParaView o 3D Slicer:
                                   sin aire (dosis 0), a la mitad de resolución (34 MB)

Cómo se dibuja (render volumétrico por emisión y absorción, con iluminación):
  1. Se quita el aire: su "dosis" en eV/g es alta por su baja densidad y
     taparía la mama.
  2. Se pasa a vóxeles cúbicos (el eje z tiene vóxeles de 0,2026 mm y x, y de
     0,349 mm) para poder inclinar la vista sin deformarla.
  3. Suavizado distinto por tejido. La piel (un vóxel de espesor) se suaviza
     ~1,2 vóxeles para quitar franjas de moiré; la glándula solo ~0,5 vóxeles
     para conservar su textura real (ramas y fragmentos). La dosis no se suaviza.
  4. Opacidad por tejido, en 1/mm: la glándula es casi opaca (se ve su
     superficie, como en el render del artículo), la piel es un velo
     semitransparente y el adiposo casi invisible.
  5. Iluminación tipo Lambert: la normal de la superficie es el gradiente de la
     opacidad; las superficies que miran hacia la luz se ven más claras. Es lo
     que da la sensación de relieve.
  6. Se recorre el volumen capa por capa desde el observador hacia atrás,
     acumulando color (según la dosis) y opacidad. La escala empieza en
     2,5 mGy (no en 4 como los cortes): la glándula junto a la pared torácica
     recibe ~3,4 mGy y con mínimo 4 se pintaría negra sobre fondo negro.

Estilo "articulo" (--estilo articulo), para parecerse al render de Mettivier et al.:
  - Cada tejido tiene por separado un coeficiente de EMISIÓN y uno de ABSORCIÓN
    (1/mm). El adiposo emite más de lo que absorbe, así que su brillo se SUMA a
    lo largo de la línea de visión: donde la vista atraviesa mucho tejido
    (el interior, o la piel vista de canto en el borde) se satura a amarillo.
  - Lo que se dibuja es I = suma de T * dosis * (1 - exp(-emision * paso)),
    con T la transparencia acumulada delante. En una superficie opaca
    (glándula) I es igual a la dosis; en tejido semitransparente I crece con el
    espesor. Por eso la barra NO es dosis: es brillo acumulado (u.a.).
  - Sirve para comparar con la figura del artículo; para leer dosis, usar el
    estilo "local".
"""

import argparse
import copy

import numpy as np

from mcgpu_comun import cargar_json

try:
    from scipy import ndimage
except ImportError:
    ndimage = None


def bloques(v, f):
    """Promedio por bloques f x f x f."""
    nz, ny, nx = (s // f * f for s in v.shape)
    v = v[:nz, :ny, :nx]
    return v.reshape(nz // f, f, ny // f, f, nx // f, f).mean(axis=(1, 3, 5))


def a_cubico(v, factor_z):
    """Remuestrea el eje z por factor_z (lineal con SciPy; si no, vecino más cercano)."""
    if abs(factor_z - 1) < 1e-3:
        return v
    if ndimage is not None:
        return ndimage.zoom(v, (factor_z, 1, 1), order=1).astype(np.float32)
    idx = np.round(np.arange(0, v.shape[0] - 0.5, 1 / factor_z)).astype(int)
    return v[np.clip(idx, 0, v.shape[0] - 1)]


def preparar(D, lab, dz, dxy, sigmas):
    """Volúmenes con vóxeles cúbicos: dosis y fracción de cada tejido.
    sigmas: suavizado (vóxeles) para adiposo, glandular y piel por separado."""
    fz = dz / dxy
    tejido = (lab > 0).astype(np.float32)
    # Dosis: promedio solo sobre el tejido, para que el borde no se oscurezca
    num = a_cubico(D * tejido, fz)
    den = a_cubico(tejido, fz)
    Dc = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0).astype(np.float32)
    fr = []
    for t, sigma in zip((1, 2, 3), sigmas):
        v = a_cubico((lab == t).astype(np.float32), fz)
        if sigma > 0 and ndimage is not None:
            v = ndimage.gaussian_filter(v, sigma).astype(np.float32)
        fr.append(v)
    return Dc, fr


def render(D, fr, k_mm, paso_mm, inclinacion, corte, luz, cmap, vmin, vmax):
    """Mira a lo largo de +y; la pared torácica (z = 0) queda arriba."""
    fa, fg, fs = fr
    if corte:                                   # quitar la mitad delantera
        ny = D.shape[1]
        fa, fg, fs = [c.copy() for c in (fa, fg, fs)]
        for c in (fa, fg, fs):
            c[:, : ny // 2, :] = 0
    if inclinacion and ndimage is not None:     # mirar un poco desde arriba
        rot = lambda c: ndimage.rotate(c, inclinacion, axes=(0, 1), reshape=True,
                                       order=1, mode="constant").astype(np.float32)
        D, fa, fg, fs = rot(D), rot(fa), rot(fg), rot(fs)

    # Opacidad por paso: alfa = 1 - exp(-k * paso)
    k = k_mm[0] * fa + k_mm[1] * fg + k_mm[2] * fs
    del fa, fg, fs
    alfa = (1 - np.exp(-k * paso_mm)).astype(np.float32)

    # Iluminación: normal = -gradiente de la opacidad (apunta hacia afuera)
    gz, gy, gx = np.gradient(k)
    gn = np.sqrt(gz * gz + gy * gy + gx * gx) + 1e-12
    L = np.array(luz, dtype=np.float32)
    L /= np.linalg.norm(L)
    lambert = np.clip(-(gz * L[0] + gy * L[1] + gx * L[2]) / gn, 0, 1)
    w = np.clip(gn / (0.15 * max(k_mm)), 0, 1)        # peso: 1 en superficies, 0 en el interior
    sombra = (1 - w + w * (0.40 + 0.85 * lambert)).astype(np.float32)
    del gz, gy, gx, gn, lambert, w, k

    norm = np.clip((D - vmin) / (vmax - vmin), 0, 1)
    nz, ny, nx = D.shape
    color = np.zeros((nz, nx, 3), np.float32)
    acum = np.zeros((nz, nx), np.float32)
    for j in range(ny):
        a = alfa[:, j, :]
        if not a.any():
            continue
        c = cmap(norm[:, j, :])[..., :3] * sombra[:, j, :, None]
        peso = (1 - acum) * a
        color += peso[..., None] * c
        acum += peso
        if acum.min() > 0.995:
            break
    return np.clip(color, 0, 1)


def render_acumulado(D, fr, em_mm, k_mm, paso_mm, inclinacion, corte, luz):
    """Estilo artículo: devuelve el brillo acumulado I (mGy en superficies opacas,
    mayor que la dosis donde se atraviesa mucho tejido semitransparente)."""
    fa, fg, fs = fr
    if corte:
        ny = D.shape[1]
        fa, fg, fs = [c.copy() for c in (fa, fg, fs)]
        for c in (fa, fg, fs):
            c[:, : ny // 2, :] = 0
    if inclinacion and ndimage is not None:
        rot = lambda c: ndimage.rotate(c, inclinacion, axes=(0, 1), reshape=True,
                                       order=1, mode="constant").astype(np.float32)
        D, fa, fg, fs = rot(D), rot(fa), rot(fg), rot(fs)

    k = (k_mm[0] * fa + k_mm[1] * fg + k_mm[2] * fs).astype(np.float32)
    e = (em_mm[0] * fa + em_mm[1] * fg + em_mm[2] * fs).astype(np.float32)
    del fa, fg, fs
    trans = np.exp(-k * paso_mm).astype(np.float32)           # transmisión por paso
    emis = (1 - np.exp(-e * paso_mm)).astype(np.float32)      # emisión por paso
    del e

    gz, gy, gx = np.gradient(k)
    gn = np.sqrt(gz * gz + gy * gy + gx * gx) + 1e-12
    L = np.array(luz, dtype=np.float32)
    L /= np.linalg.norm(L)
    lambert = np.clip(-(gz * L[0] + gy * L[1] + gx * L[2]) / gn, 0, 1)
    w = np.clip(gn / (0.15 * max(k_mm)), 0, 1)
    sombra = (1 - w + w * (0.40 + 0.85 * lambert)).astype(np.float32)
    del gz, gy, gx, gn, lambert, w, k

    nz, ny, nx = D.shape
    I = np.zeros((nz, nx), np.float32)
    T = np.ones((nz, nx), np.float32)
    for j in range(ny):
        em = emis[:, j, :]
        if not em.any():
            continue
        I += T * em * D[:, j, :] * sombra[:, j, :]
        T *= trans[:, j, :]
        if T.max() < 0.005:
            break
    return I


def recortar(img, m=6):
    filas = np.nonzero(img.sum(axis=(1, 2)) > 0)[0]
    cols = np.nonzero(img.sum(axis=(0, 2)) > 0)[0]
    if not len(filas):
        return img
    return img[max(filas[0] - m, 0):filas[-1] + m, max(cols[0] - m, 0):cols[-1] + m]


def exportar_volumen(D, lab, p, dx, dy, dz):
    """Volumen limpio para ParaView / 3D Slicer: mitad de resolución, aire = 0."""
    tej2 = bloques((lab > 0).astype(np.float32), 2)
    D2 = np.where(tej2 > 0, bloques(D, 2) / np.maximum(tej2, 1e-6), 0).astype(np.float32)
    D2[tej2 < 0.5] = 0
    nz2, ny2, nx2 = D2.shape
    D2.tofile(f"{p}_vista3d_mGy.raw")
    with open(f"{p}_vista3d_mGy.mhd", "w") as fh:
        fh.write("ObjectType = Image\nNDims = 3\n"
                 f"DimSize = {nx2} {ny2} {nz2}\n"
                 f"ElementSpacing = {dx*2:.4f} {dy*2:.4f} {dz*2:.4f}\n"
                 "ElementType = MET_FLOAT\nByteOrder = False\n"
                 f"ElementDataFile = {p}_vista3d_mGy.raw\n")
    print(f"Volumen para ParaView/3D Slicer: {p}_vista3d_mGy.mhd ({nx2} x {ny2} x {nz2}, aire = 0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefijo")
    ap.add_argument("--factor", type=int, default=1, help="reducción de resolución del render (1 = completa)")
    ap.add_argument("--vmin", type=float, default=2.5,
                    help="mínimo de la escala; 2,5 y no 4 para que la glándula junto a la pared (~3,4 mGy) no quede negra")
    ap.add_argument("--vmax", type=float, default=11.0)
    ap.add_argument("--inclinacion", type=float, default=25.0, help="grados; 0 = vista lateral pura")
    ap.add_argument("--opacidad", type=float, nargs=3, default=[0.004, 0.60, 0.20],
                    metavar=("ADIPOSO", "GLANDULAR", "PIEL"), help="coeficientes de opacidad en 1/mm")
    ap.add_argument("--suavizado", type=float, nargs=3, default=[1.2, 0.5, 1.2],
                    metavar=("ADIPOSO", "GLANDULAR", "PIEL"), help="sigma de la gaussiana (vóxeles) por tejido")
    ap.add_argument("--luz", type=float, nargs=3, default=[-0.6, -1.0, -0.35],
                    metavar=("Z", "Y", "X"), help="dirección hacia la luz (z<0: arriba, y<0: observador)")
    ap.add_argument("--estilo", choices=["local", "articulo"], default="local",
                    help="local: color = dosis del lugar; articulo: brillo acumulado a lo largo de la vista")
    ap.add_argument("--emision", type=float, nargs=3, default=[0.03, 0.60, 0.15],
                    metavar=("ADIPOSO", "GLANDULAR", "PIEL"), help="(solo articulo) emisión en 1/mm")
    ap.add_argument("--absorcion", type=float, nargs=3, default=[0.012, 0.60, 0.6],
                    metavar=("ADIPOSO", "GLANDULAR", "PIEL"), help="(solo articulo) absorción en 1/mm")
    ap.add_argument("--percentil", type=float, default=99.5,
                    help="(solo articulo) el brillo de este percentil se pinta en el tope de la escala")
    args = ap.parse_args()
    p = args.prefijo
    articulo = args.estilo == "articulo"

    D = np.load(f"{p}_dosis_mGy.npy").astype(np.float32)
    lab = np.load(f"{p}_etiquetas.npy")
    geo = cargar_json(f"{p}_geometria.json")
    dx, dy, dz = [v * 10 for v in geo["voxel_cm_xyz"]]         # mm
    if geo["pared_toracica"] == "fin":
        D, lab = D[::-1], lab[::-1]
    D[lab == 0] = 0                                             # fuera el aire

    # --- Volumen para ParaView / 3D Slicer (mitad de resolución, 34 MB) ---
    # (solo en estilo local; en estilo articulo sería idéntico)
    if not articulo:
        exportar_volumen(D, lab, p, dx, dy, dz)

    # --- Render ---
    f = args.factor
    if f > 1:
        tej = bloques((lab > 0).astype(np.float32), f)
        Df = np.where(tej > 0, bloques(D, f) / np.maximum(tej, 1e-6), 0).astype(np.float32)
        labf = np.zeros(Df.shape, np.uint8)
        frs = [bloques((lab == t).astype(np.float32), f) for t in (1, 2, 3)]
        for t, v in zip((1, 2, 3), frs):
            labf[v >= 0.5] = t
        D, lab = Df, labf
    if ndimage is None:
        print("SciPy no está disponible: sin suavizado, sin inclinación, remuestreo simple")
    Dc, fr = preparar(D, lab, dz * f, dx * f, args.suavizado)
    del D, lab
    paso = dx * f
    print(f"Volumen del render: {Dc.shape[2]} x {Dc.shape[1]} x {Dc.shape[0]} vóxeles cúbicos de {paso:.3f} mm")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = copy.copy(plt.get_cmap("inferno"))

    vistas = [("Vista 3D", False), ("Vista 3D con corte lateral", True)]
    imgs = []
    if not articulo:
        for titulo, corte in vistas:
            imgs.append(recortar(render(Dc, fr, args.opacidad, paso, args.inclinacion, corte,
                                        args.luz, cmap, args.vmin, args.vmax)))
            print(f"  {titulo}: {imgs[-1].shape[1]} x {imgs[-1].shape[0]} píxeles")
        norma = plt.Normalize(args.vmin, args.vmax)
        etiqueta = "Dosis absorbida (mGy)"
        titulo_fig = (f"Phantom 4, escáner 3: dosis 3D (MGD = 5 mGy; escala {args.vmin:g}–{args.vmax:g} mGy; "
                      "pared torácica arriba)")
        salida = f"{p}_vista3d.png"
    else:
        brillos = [render_acumulado(Dc, fr, args.emision, args.absorcion, paso, args.inclinacion,
                                    corte, args.luz) for _, corte in vistas]
        todos = np.concatenate([b[b > 0.05].ravel() for b in brillos])
        tope = float(np.percentile(todos, args.percentil))
        print(f"  Brillo acumulado: mediana {np.median(todos):.2f}, percentil {args.percentil:g} = {tope:.2f} "
              "(en superficies opacas el brillo es igual a la dosis en mGy)")
        for (titulo, _), b in zip(vistas, brillos):
            imgs.append(recortar(cmap(np.clip(b / tope, 0, 1))[..., :3] * (b > 0)[..., None]))
            print(f"  {titulo}: {imgs[-1].shape[1]} x {imgs[-1].shape[0]} píxeles")
        norma = plt.Normalize(0, tope)
        etiqueta = "Brillo acumulado (u.a.): dosis × espesor atravesado"
        titulo_fig = ("Phantom 4, escáner 3: render estilo artículo (MGD = 5 mGy; el brillo se acumula "
                      "a lo largo de la vista; no es una escala de dosis)")
        salida = f"{p}_vista3d_articulo.png"

    fig, axs = plt.subplots(1, 2, figsize=(12, 6.2), facecolor="black")
    for a, (titulo, _), img in zip(axs, vistas, imgs):
        a.imshow(img, interpolation="lanczos")
        a.set_title(titulo, color="white", fontsize=13)
        a.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norma)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=list(axs), shrink=0.75, pad=0.02)
    cb.set_label(etiqueta, color="white")
    cb.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    fig.suptitle(titulo_fig, color="white", fontsize=11)
    fig.savefig(salida, dpi=200, facecolor="black")
    print(f"Escrito {salida}")


if __name__ == "__main__":
    main()
