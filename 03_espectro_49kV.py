"""
Paso 3. Espectro de rayos X del escáner 3 (Koning): ánodo de W, 49 kV.

Uso (en tu computadora, con: pip install spekpy numpy matplotlib):
  python 03_espectro_49kV.py

Estrategia: la tabla 1 del artículo da 49 kV, 1,76 mm Al de filtración
añadida y una capa hemirreductora (HVL) de 1,41 mm Al. No conocemos la
filtración inherente ni el ángulo del ánodo del tubo Koning, así que
ajustamos el espesor total de Al hasta reproducir la HVL. Es la práctica
habitual en dosimetría: la HVL es lo que se mide en el equipo y lo que fija
la penetración del haz. Después comprobamos la energía media (30 keV).

Salida:
  W49kV_HVL1.41mmAl.spc   espectro en formato MC-GPU (bins de 0,5 keV desde 5 keV)
  W49kV_HVL1.41mmAl.png   figura del espectro
"""

import argparse
import sys

import numpy as np

from mcgpu_comun import ESCANER3, escribir_spc, leer_spc

try:
    import spekpy as sp
except ImportError:
    sys.exit("Falta SpekPy: pip install spekpy")


def espectro(kv, al_mm, angulo, dk):
    s = sp.Spek(kvp=kv, th=angulo, targ="W", dk=dk)
    s.filter("Al", al_mm)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", type=float, default=ESCANER3["kV"])
    ap.add_argument("--hvl", type=float, default=ESCANER3["hvl_al_mm"], help="HVL objetivo (mm Al)")
    ap.add_argument("--angulo", type=float, default=12.0, help="ángulo del ánodo (grados); desconocido para Koning")
    ap.add_argument("--dk", type=float, default=0.5, help="ancho de bin (keV)")
    ap.add_argument("--sin-ajuste", action="store_true", help="usar solo 1,76 mm Al, sin ajustar la HVL")
    args = ap.parse_args()

    al_nominal = ESCANER3["filtracion_al_mm"]
    s = espectro(args.kv, al_nominal, args.angulo, args.dk)
    hvl_nom = s.get_hvl1()
    print(f"Con {al_nominal} mm Al: HVL = {hvl_nom:.3f} mm Al, E media = {s.get_emean():.2f} keV")

    al = al_nominal
    if not args.sin_ajuste:
        # Bisección: la HVL crece monótonamente con el espesor de Al
        lo, hi = 0.0, 6.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if espectro(args.kv, mid, args.angulo, args.dk).get_hvl1() < args.hvl:
                lo = mid
            else:
                hi = mid
        al = 0.5 * (lo + hi)
        s = espectro(args.kv, al, args.angulo, args.dk)
        print(f"Ajuste: {al:.3f} mm Al total para HVL = {s.get_hvl1():.3f} mm Al "
              f"(equivale a {al - al_nominal:+.3f} mm Al de filtración inherente)")
        if al < al_nominal:
            print("  AVISO: con solo la filtración añadida la HVL ya supera la del artículo;"
                  " el ángulo de ánodo supuesto puede ser distinto.")

    hvl, emean = s.get_hvl1(), s.get_emean()
    print(f"Espectro final: HVL = {hvl:.3f} mm Al, energía media = {emean:.2f} keV "
          f"(artículo: {ESCANER3['hvl_al_mm']} mm Al y {ESCANER3['energia_media_keV']} keV)")

    # --- Formato MC-GPU ---------------------------------------------------------
    k, phi = s.get_spectrum()                 # centros de bin (keV) y fluencia
    e_inf = (k - args.dk / 2) * 1000.0        # borde inferior del bin, en eV
    sel = e_inf >= 5000.0                     # los materiales empiezan en 5 keV
    e_inf, phi = e_inf[sel], phi[sel]
    e_max = (k[-1] + args.dk / 2) * 1000.0
    nombre = f"W{args.kv:.0f}kV_HVL{args.hvl:.2f}mmAl"
    escribir_spc(f"{nombre}.spc", e_inf, phi / phi.sum(), e_max, comentarios=[
        f"Espectro W {args.kv:.0f} kV, {al:.3f} mm Al total, angulo anodo {args.angulo} grados (SpekPy {sp.__version__})",
        f"HVL = {hvl:.3f} mm Al; energia media = {emean:.2f} keV",
        "Escaner 3 (Koning) de Mettivier et al. 2024, tabla 1",
        "Formato: energia inferior del bin [eV]  probabilidad; la linea final marca el limite superior",
    ])

    # Relectura: la energía media que calculará MC-GPU al cargar el archivo
    b, p = leer_spc(f"{nombre}.spc")
    print(f"Escrito {nombre}.spc: {len(p)} bins; E media según MC-GPU = "
          f"{np.sum(0.5*(b[:-1]+b[1:])*p)/p.sum()/1000:.2f} keV")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.step(k[sel], phi / phi.max(), where="mid")
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Relative fluence")
    ax.set_title(f"W {args.kv:.0f} kV + {al:.2f} mm Al: HVL {hvl:.2f} mm Al, mean energy {emean:.1f} keV", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{nombre}.png", dpi=120)
    print(f"Escrito {nombre}.png")


if __name__ == "__main__":
    main()
