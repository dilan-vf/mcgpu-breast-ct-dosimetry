"""
09_reconstruir_ct.py — Reconstruye el CT de mama simulado (FDK) a partir de las
proyecciones de MC-GPU y lo compara con la imagen "ideal" del fantoma.

Pasos (los mismos de un CT clínico de haz cónico):
  1. Normalizar:  p = -ln(I / I0), con I0 el escaneo en aire suavizado.
  2. Ponderar:    p * SID / sqrt(SID^2 + a^2 + b^2)   (rayos oblicuos recorren más)
  3. Filtrar:     filtro rampa con ventana de Hann, fila por fila (FFT)
  4. Retroproyectar con el peso SID^2 / t^2 (en C con OpenMP: kabre/fdk_retro.c)
El resultado es el coeficiente de atenuación lineal mu (1/cm) en cada vóxel.

Uso (en Kabré, en un nodo de CPU; ver kabre/reconstruir_ct.slurm):
  python3 09_reconstruir_ct.py phantom4
  python3 09_reconstruir_ct.py phantom4 --barrido-hilos        # mide el escalado con 1, 2, 4... hilos

Salida:
  phantom4_ct_mu.raw/.mhd    reconstrucción (float32, 1/cm), en la rejilla del fantoma
  phantom4_ct_visor.raw/.mhd la misma, a media resolución, para el visor 3D
  phantom4_ct_cortes.png     cortes: CT simulado frente a la imagen ideal
"""
import argparse
import ctypes
import gzip
import json
import os
import subprocess
import time

import numpy as np

DENSIDADES = {"adipose": 0.93, "glandular": 1.04, "skin": 1.09}


def mu_tejidos(energia_kev, carpeta="materiales"):
    mu = {}
    for nombre, rho in DENSIDADES.items():
        with gzip.open(f"{carpeta}/{nombre}__5-120keV.mcgpu.gz", "rt") as fh:
            lineas = fh.readlines()
        rho_nom = float(lineas[[i for i, l in enumerate(lineas) if "NOMINAL DENSITY" in l][0] + 1].strip("# \n"))
        E, mfp = [], []
        for l in lineas:
            if l.startswith("#") or not l.strip():
                continue
            c = l.split()
            E.append(float(c[0])); mfp.append(float(c[4]))
            if len(E) > 23001:
                break
        mu[nombre] = float(np.interp(energia_kev * 1e3, E, 1 / np.array(mfp))) * rho / rho_nom
    return mu


def cargar_retro():
    """Compila (si hace falta) y carga la retroproyección en C."""
    aqui = os.path.dirname(os.path.abspath(__file__))
    fuente = os.path.join(aqui, "kabre", "fdk_retro.c")
    lib = os.path.join(aqui, "kabre", "fdk_retro.so")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(fuente):
        cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", fuente, "-o", lib]
        print("Compilando:", " ".join(cmd))
        subprocess.check_call(cmd)
    f = ctypes.CDLL(lib).retroproyectar
    pf = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    pd = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    I, D = ctypes.c_int, ctypes.c_double
    f.argtypes = [pf, I, I, I, pd, D, D, D, pf, I, I, I, D, D, D, D, D, D, D, I]
    f.restype = None
    return f


def filtro_rampa(npu, da, ventana="hann"):
    """Respuesta en frecuencia del filtro rampa discreto (Ram-Lak) con apodización."""
    n = 1
    while n < 2 * npu:
        n *= 2
    k = np.arange(n)
    k = np.where(k > n // 2, k - n, k)
    h = np.zeros(n)
    h[0] = 1 / (4 * da * da)
    impar = (k % 2) == 1
    h[impar] = -1 / (np.pi * k[impar] * da) ** 2
    H = np.real(np.fft.fft(h)) * da
    f = np.abs(np.fft.fftfreq(n))            # ciclos por muestra, 0 a 0,5
    if ventana == "hann":
        H *= 0.5 * (1 + np.cos(2 * np.pi * f))
    return H, n


def escribir_mhd(base, vol, esp_cm):
    nz, ny, nx = vol.shape
    vol.astype("<f4").tofile(base + ".raw")
    with open(base + ".mhd", "w") as fh:
        fh.write("ObjectType = Image\nNDims = 3\n"
                 f"DimSize = {nx} {ny} {nz}\n"
                 f"ElementSpacing = {esp_cm[0]*10:.4f} {esp_cm[1]*10:.4f} {esp_cm[2]*10:.4f}\n"
                 "ElementType = MET_FLOAT\nByteOrder = False\n"
                 f"ElementDataFile = {os.path.basename(base)}.raw\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefijo")
    ap.add_argument("--voxel-mm", type=float, default=0.5)
    ap.add_argument("--ventana", choices=["hann", "ramlak"], default="hann")
    ap.add_argument("--suavizar-aire", type=float, default=3.0, help="sigma (píxeles) del suavizado de I0")
    ap.add_argument("--energia-kev", type=float, default=25.0, help="para la imagen ideal de comparación")
    ap.add_argument("--hilos", type=int, default=0, help="hilos OpenMP (0 = los de OMP_NUM_THREADS)")
    ap.add_argument("--barrido-hilos", action="store_true")
    ap.add_argument("--sin-figura", action="store_true")
    args = ap.parse_args()
    p = args.prefijo

    with open(f"{p}_ct.json") as fh:
        c = json.load(fh)
    with open(f"{p}_geometria.json") as fh:
        g = json.load(fh)
    npu, npv, pix = c["npu"], c["npv"], c["pixel_cm"]
    sid, sdd = c["sid_cm"], c["sdd_cm"]
    nproj = c["proyecciones"]
    xc, yc = c["centro_giro_cm_xy"]
    zf = c["z_fuente_cm"]

    # --- 1. Proyecciones y escaneo en aire ---
    t0 = time.time()
    n_img = npu * npv
    aire = np.fromfile(c["aire"], dtype="<f4", count=n_img).reshape(npv, npu).astype(np.float64)
    if args.suavizar_aire > 0:
        from scipy import ndimage
        aire = ndimage.gaussian_filter(aire, args.suavizar_aire, mode="nearest")
    faltan = [k for k in range(nproj) if not os.path.exists(c["imagen_patron"] % k)]
    if faltan:
        raise SystemExit(f"Faltan {len(faltan)} proyecciones (por ejemplo la {faltan[0]}): ¿terminaron todos los trabajos?")

    da = pix * sid / sdd
    db = pix * sid / sdd
    a = (np.arange(npu) - (npu / 2 - 0.5)) * da
    b = (np.arange(npv) - (npv / 2 - 0.5)) * db
    peso = sid / np.sqrt(sid ** 2 + a[None, :] ** 2 + b[:, None] ** 2)
    H, n_fft = filtro_rampa(npu, da, args.ventana)

    q = np.empty((nproj, npv, npu), np.float32)
    geom = np.empty((nproj, 7), np.float64)
    fraccion_disp = []
    for k in range(nproj):
        datos = np.fromfile(c["imagen_patron"] % k, dtype="<f4", count=2 * n_img)
        tot = datos[:n_img].reshape(npv, npu).astype(np.float64)
        prim = datos[n_img:].reshape(npv, npu)
        if k % 50 == 0:
            m = prim < 0.9 * aire                 # píxeles detrás de la mama
            if m.any():
                fraccion_disp.append(1 - prim[m].sum() / tot[m].sum())
        proy = -np.log(np.clip(tot, 1e-12, None) / aire)
        proy = proy * peso
        F = np.fft.fft(proy, n=n_fft, axis=1) * H[None, :]
        q[k] = np.real(np.fft.ifft(F, axis=1))[:, :npu]
        ang = np.radians(c["angulo_inicial_grados"] + k * c["d_ang_grados"])
        geom[k] = [xc + sid * np.cos(ang), yc + sid * np.sin(ang), zf,
                   -np.cos(ang), -np.sin(ang), -np.sin(ang), np.cos(ang)]
    t_pre = time.time() - t0
    print(f"Preprocesado de {nproj} proyecciones de {npu} x {npv}: {t_pre:.1f} s")
    if fraccion_disp:
        print(f"Fracción de radiación dispersa detrás de la mama: {100*np.mean(fraccion_disp):.1f} % "
              "(MC-GPU la incluye; produce 'cupping' en la imagen)")

    # --- 2. Retroproyección ---
    caja = c["caja_cm_xyz"]
    v = args.voxel_mm / 10
    nx, ny, nz = (int(round(L / v)) for L in caja)
    esp = (caja[0] / nx, caja[1] / ny, caja[2] / nz)
    retro = cargar_retro()
    hilos_disp = int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 1))
    lista = [h for h in (1, 2, 4, 8, 16, 20, 32, 40) if h <= hilos_disp] if args.barrido_hilos else [args.hilos]
    tiempos = {}
    for h in lista:
        vol = np.zeros((nz, ny, nx), np.float32)
        t0 = time.time()
        retro(q, nproj, npv, npu, geom.ravel().copy(), sid, da, db, vol, nx, ny, nz,
              0.0, 0.0, 0.0, esp[0], esp[1], esp[2], 2 * np.pi / nproj, h)
        tiempos[h] = time.time() - t0
        print(f"Retroproyección ({nx} x {ny} x {nz} vóxeles, {h or 'OMP_NUM_THREADS'} hilos): {tiempos[h]:.2f} s")
    if args.barrido_hilos:
        t1 = tiempos[lista[0]]
        print("\nEscalado fuerte de la retroproyección (mismo problema, más hilos):")
        print(" hilos   tiempo (s)   aceleración   eficiencia")
        for h in lista:
            print(f" {h:5d}   {tiempos[h]:10.2f}   {t1 / tiempos[h]:11.2f}   {100 * t1 / tiempos[h] / h:9.0f} %")
        with open(f"{p}_ct_escalado.json", "w") as fh:
            json.dump({"hilos": lista, "tiempo_s": [tiempos[h] for h in lista],
                       "preprocesado_s": t_pre, "voxeles": [nx, ny, nz]}, fh, indent=2)

    escribir_mhd(f"{p}_ct_mu", vol, esp)
    np.save(f"{p}_ct_mu.npy", vol)
    print(f"Escrito {p}_ct_mu.mhd ({nx} x {ny} x {nz}, vóxel {args.voxel_mm} mm)")

    # --- 3. Comparación con la imagen ideal ---
    lab = np.load(f"{p}_etiquetas.npy")
    if g["pared_toracica"] == "fin":
        lab = lab[::-1]
    mu = mu_tejidos(args.energia_kev)
    tabla = np.array([0.0, mu["adipose"], mu["glandular"], mu["skin"]], np.float32)
    # etiquetas en la rejilla de la reconstrucción (vecino más cercano)
    dz_l, dy_l, dx_l = g["voxel_cm_xyz"][2], g["voxel_cm_xyz"][1], g["voxel_cm_xyz"][0]
    iz = np.minimum(((np.arange(nz) + 0.5) * esp[2] / dz_l).astype(int), lab.shape[0] - 1)
    iy = np.minimum(((np.arange(ny) + 0.5) * esp[1] / dy_l).astype(int), lab.shape[1] - 1)
    ix = np.minimum(((np.arange(nx) + 0.5) * esp[0] / dx_l).astype(int), lab.shape[2] - 1)
    lab_r = lab[np.ix_(iz, iy, ix)]
    ideal = tabla[lab_r]
    from scipy import ndimage
    print(f"\nμ reconstruido frente al ideal a {args.energia_kev:g} keV (interior de cada tejido, sin bordes):")
    resumen = {}
    for t, nombre in ((1, "adiposo"), (2, "glandular"), (3, "piel")):
        m = ndimage.binary_erosion(lab_r == t, iterations=1 if t == 3 else 2)
        if m.sum() < 50:
            m = lab_r == t
        r = vol[m]
        resumen[nombre] = dict(media=float(r.mean()), desv=float(r.std()), ideal=float(tabla[t]))
        print(f"  {nombre:9s}: {r.mean():.3f} ± {r.std():.3f} 1/cm   (ideal {tabla[t]:.3f})")
    contraste = (resumen["glandular"]["media"] - resumen["adiposo"]["media"]) / resumen["adiposo"]["desv"]
    print(f"  Contraste glandular-adiposo / ruido del adiposo: {contraste:.1f}")
    with open(f"{p}_ct_resumen.json", "w") as fh:
        json.dump(dict(tejidos=resumen, energia_kev=args.energia_kev, cnr=contraste,
                       voxel_mm=args.voxel_mm, ventana=args.ventana), fh, indent=2)

    # Volumen para el visor: media resolución
    f2 = 2
    nz2, ny2, nx2 = nz // f2, ny // f2, nx // f2
    vis = vol[:nz2 * f2, :ny2 * f2, :nx2 * f2].reshape(nz2, f2, ny2, f2, nx2, f2).mean(axis=(1, 3, 5))
    escribir_mhd(f"{p}_ct_visor", vis.astype(np.float32), (esp[0] * f2, esp[1] * f2, esp[2] * f2))
    print(f"Escrito {p}_ct_visor.mhd ({nx2} x {ny2} x {nz2}) para el visor 3D")

    if args.sin_figura:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Ventanas: el CT simulado sale con mu menores que el ideal (endurecimiento del haz y
    # dispersión), así que cada fila usa su propia ventana y su propia barra.
    tejido = vol[lab_r > 0]
    ventanas = [(float(np.percentile(tejido, 1)), float(np.percentile(tejido, 99.7))),
                (mu["adipose"] - 0.05, mu["skin"] + 0.02)]
    kz = int(nz * 0.3)
    jy = int(np.argmax((lab_r == 2).sum(axis=(0, 2))))
    cortes = [("Coronal (z = {:.1f} cm from the chest wall)".format((kz + 0.5) * esp[2]), lambda V: V[kz], (esp[0], esp[1])),
              ("Sagittal (through the center)", lambda V: V[:, :, nx // 2], (esp[1], esp[2])),
              ("Axial (most glandular plane)", lambda V: V[:, jy, :], (esp[0], esp[2]))]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.2), facecolor="black")
    for col, (titulo, corte, (ex, ey)) in enumerate(cortes):
        for fila, (V, nombre) in enumerate(((vol, "Simulated CT (MC-GPU + FDK)"), (ideal, f"Ideal image (μ at {args.energia_kev:g} keV)"))):
            a = axs[fila, col]
            img = corte(V)
            a.imshow(img, cmap="gray", vmin=ventanas[fila][0], vmax=ventanas[fila][1], origin="upper",
                     extent=[0, img.shape[1] * ex, img.shape[0] * ey, 0], interpolation="nearest")
            a.set_title(f"{nombre}\n{titulo}", color="white", fontsize=10)
            a.axis("off")
    for fila in range(2):
        sm = plt.cm.ScalarMappable(cmap="gray", norm=plt.Normalize(*ventanas[fila]))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=list(axs[fila]), shrink=0.85, pad=0.02)
        cb.set_label("μ (1/cm)", color="white")
        cb.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    dosis = (f"{c['historias_por_proyeccion']:.1e} histories per projection" if c.get("historias_a_mano")
             else f"MGD ≈ {5 * c['fraccion_dosis']:g} mGy")
    fig.suptitle(f"{p}: breast CT simulated with MC-GPU, {nproj} projections, {dosis}; "
                 "chest wall at the top", color="white")
    fig.savefig(f"{p}_ct_cortes.png", dpi=150, facecolor="black")
    print(f"Escrito {p}_ct_cortes.png")


if __name__ == "__main__":
    main()
