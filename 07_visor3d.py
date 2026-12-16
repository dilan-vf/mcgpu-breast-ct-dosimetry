"""
07_visor3d.py — Visor 3D interactivo del mapa de dosis, en un solo archivo HTML.

El HTML resultante se abre con doble clic en cualquier navegador moderno (Chrome,
Edge, Firefox, Safari), sin internet y sin instalar nada: el volumen va dentro
del archivo, comprimido, y la GPU de la computadora lo dibuja con WebGL2.

Uso (en la carpeta hackaton, con NumPy, SciPy y Matplotlib):
  python 07_visor3d.py phantom4
  python 07_visor3d.py phantom4 --voxel-mm 0.5     # más detalle, archivo más grande

Entradas:
  phantom4_vista3d_mGy.mhd/.raw   dosis a media resolución (la escribe 06_vista3d.py)
                                  o, si no existe, phantom4_dosis_mGy.npy (resolución completa)
  phantom4_etiquetas.npy          etiquetas 0 aire, 1 adiposo, 2 glandular, 3 piel
  phantom4_geometria.json         tamaño de vóxel y lado de la pared torácica

Salida:
  phantom4_visor3d.html

Qué guarda el HTML, por vóxel de ~0,7 mm (4 bytes, canales RGBA):
  R = dosis local en mGy (0 a --dmax, 256 niveles)
  G, B, A = fracción de adiposo, glandular y piel dentro del vóxel
Las fracciones se calculan desde las etiquetas de resolución completa con un
filtro antialias, así los bordes entre tejidos quedan suaves al interpolar.

El navegador hace el mismo render volumétrico (emisión-absorción, sombreado por
gradiente) que 06_vista3d.py, pero en tiempo real: cada tejido tiene su
opacidad, hay un plano de corte móvil y el modo "estilo artículo".
"""
import argparse
import base64
import json
import math
import zlib

import numpy as np
from scipy import ndimage


def leer_mhd(ruta_mhd):
    cab = {}
    with open(ruta_mhd) as fh:
        for linea in fh:
            if "=" in linea:
                k, v = linea.split("=", 1)
                cab[k.strip()] = v.strip()
    nx, ny, nz = (int(v) for v in cab["DimSize"].split())
    sx, sy, sz = (float(v) for v in cab["ElementSpacing"].split())
    carpeta = ruta_mhd.rsplit("/", 1)[0] + "/" if "/" in ruta_mhd else ""
    raw = np.fromfile(carpeta + cab["ElementDataFile"], dtype="<f4")
    return raw.reshape(nz, ny, nx), (sz, sy, sx)


def remuestrear(vol, esp_origen, inicio_mm, n_dest, esp_dest, suavizar=True):
    """Muestrea vol (z, y, x) en la rejilla destino (centros de vóxel, en mm)."""
    if suavizar:
        sig = [max(0.0, 0.42 * (d / o - 1.0)) for d, o in zip(esp_dest, esp_origen)]
        if max(sig) > 0:
            vol = ndimage.gaussian_filter(vol, sig, mode="nearest")
    ejes = [inicio_mm[i] + (np.arange(n_dest[i]) + 0.5) * esp_dest[i] for i in range(3)]
    idx = [e / esp_origen[i] - 0.5 for i, e in enumerate(ejes)]
    zz, yy, xx = np.meshgrid(*idx, indexing="ij")
    return ndimage.map_coordinates(vol, [zz, yy, xx], order=1, mode="nearest").astype(np.float32)


DENSIDADES = {"adipose": 0.93, "glandular": 1.04, "skin": 1.09}   # g/cm3 (Mettivier et al. 2024)


def mu_tejidos(energia_kev, carpeta="materiales"):
    """Coeficiente lineal de atenuación total (1/cm) de cada tejido a una energía,
    leído de las tablas de MC-GPU (camino libre medio a la densidad nominal)."""
    import gzip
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


def colormap_inferno():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = plt.get_cmap("inferno")(np.linspace(0, 1, 256))[:, :3]
    return [int(round(v * 255)) for v in c.ravel()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefijo")
    ap.add_argument("--voxel-mm", type=float, default=0.7, help="tamaño de vóxel del visor (mm)")
    ap.add_argument("--dmax", type=float, default=12.75, help="dosis máxima representable (mGy)")
    ap.add_argument("--energia-kev", type=float, default=25.0,
                    help="energía efectiva para el modo Anatomía (25 keV: la del HVL de 1,41 mm Al)")
    ap.add_argument("--ct", default=None,
                    help="reconstrucción del CT simulado (.mhd de 09_reconstruir_ct.py); por defecto <prefijo>_ct_mu.mhd si existe")
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()
    p = args.prefijo

    lab = np.load(f"{p}_etiquetas.npy")
    with open(f"{p}_geometria.json") as fh:
        geo = json.load(fh)
    dx, dy, dz = [v * 10 for v in geo["voxel_cm_xyz"]]
    esp_lab = (dz, dy, dx)
    if geo.get("pared_toracica") == "fin":
        lab = lab[::-1]

    try:
        D, esp_D = leer_mhd(f"{p}_vista3d_mGy.mhd")
        origen = "media resolución (.mhd)"
    except FileNotFoundError:
        D = np.load(f"{p}_dosis_mGy.npy").astype(np.float32)
        if geo.get("pared_toracica") == "fin":
            D = D[::-1]
        D[lab == 0] = 0
        esp_D = esp_lab
        origen = "resolución completa (.npy)"
    print(f"Dosis: {origen}, {D.shape[2]} x {D.shape[1]} x {D.shape[0]} vóxeles")

    # Caja que contiene el tejido (más un margen de 2 mm)
    ocupado = np.nonzero(lab > 0)
    lo = [max(0.0, ocupado[i].min() * esp_lab[i] - 2) for i in range(3)]
    hi = [min(lab.shape[i] * esp_lab[i], (ocupado[i].max() + 1) * esp_lab[i] + 2) for i in range(3)]
    largo = [h - l for l, h in zip(lo, hi)]
    n = [max(8, int(round(L / args.voxel_mm))) for L in largo]
    esp = [L / k for L, k in zip(largo, n)]
    print(f"Visor: {n[2]} x {n[1]} x {n[0]} vóxeles de {esp[2]:.2f} x {esp[1]:.2f} x {esp[0]:.2f} mm "
          f"(caja de {largo[2]:.0f} x {largo[1]:.0f} x {largo[0]:.0f} mm)")

    fr = []
    for t in (1, 2, 3):
        fr.append(np.clip(remuestrear((lab == t).astype(np.float32), esp_lab, lo, n, esp), 0, 1))
    tejido_fr = fr[0] + fr[1] + fr[2]

    con_tejido = (D > 0).astype(np.float32)
    num = remuestrear(D * con_tejido, esp_D, lo, n, esp)
    den = remuestrear(con_tejido, esp_D, lo, n, esp)
    dosis = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0).astype(np.float32)
    dosis[tejido_fr < 0.01] = 0

    sel = tejido_fr > 0.5
    print(f"Dosis en el tejido del visor: media {dosis[sel].mean():.2f} mGy, "
          f"P1–P99 {np.percentile(dosis[sel], 1):.2f}–{np.percentile(dosis[sel], 99):.2f} mGy")

    rgba = np.empty(tuple(n) + (4,), np.uint8)
    rgba[..., 0] = np.clip(np.round(dosis / args.dmax * 255), 0, 255)
    for c in range(3):
        rgba[..., c + 1] = np.clip(np.round(fr[c] * 255), 0, 255)
    comprimido = zlib.compress(rgba.tobytes(), 9)
    b64 = base64.b64encode(comprimido).decode("ascii")
    print(f"Volumen: {rgba.nbytes / 1e6:.1f} MB sin comprimir, {len(comprimido) / 1e6:.1f} MB comprimido")

    mu = mu_tejidos(args.energia_kev)
    print("μ a {:g} keV (1/cm): adiposo {:.3f}, glandular {:.3f}, piel {:.3f}".format(
        args.energia_kev, mu["adipose"], mu["glandular"], mu["skin"]))
    meta = {
        "nx": n[2], "ny": n[1], "nz": n[0],
        "Lx": largo[2], "Ly": largo[1], "Lz": largo[0],
        "voxel_mm": [esp[2], esp[1], esp[0]],
        "dmax": args.dmax,
        "mu": [mu["adipose"], mu["glandular"], mu["skin"]],
        "energia_kev": args.energia_kev,
        "titulo": "Phantom 4 · escáner 3 (Koning, 49 kV) · visor 3D de dosis y anatomía",
        "subtitulo": "MC-GPU v1.3 en Kabré (CeNAT) · 6 × 10¹² historias · MGD normalizada a 5 mGy",
    }
    # --- CT simulado (opcional): mu reconstruido en la misma rejilla del visor ---
    import os
    ruta_ct = args.ct or (f"{p}_ct_mu.mhd" if os.path.exists(f"{p}_ct_mu.mhd") else None)
    b64_ct = ""
    if ruta_ct:
        V, esp_ct = leer_mhd(ruta_ct)
        mu_ct = np.clip(remuestrear(V.astype(np.float32), esp_ct, lo, n, esp, suavizar=False), 0, None)
        mu_ct[tejido_fr < 0.02] = 0
        en_tejido = mu_ct[tejido_fr > 0.5]
        ctmax = 0.7
        meta["ct"] = {"max": ctmax, "cmin": round(float(np.percentile(en_tejido, 1)), 3),
                      "cmax": round(float(np.percentile(en_tejido, 99.7)), 3)}
        q = np.clip(np.round(mu_ct / ctmax * 255), 0, 255).astype(np.uint8)
        b64_ct = base64.b64encode(zlib.compress(q.tobytes(), 9)).decode("ascii")
        print(f"CT simulado: {ruta_ct}; μ en el tejido P1–P99.7 = {meta['ct']['cmin']}–{meta['ct']['cmax']} 1/cm; "
              f"{len(b64_ct) / 1e6:.1f} MB")
    html = PLANTILLA.replace("__DATOS_CT__", b64_ct).replace("__META__", json.dumps(meta)).replace(
        "__LUT__", json.dumps(colormap_inferno())).replace("__DATOS__", b64)
    salida = args.salida or f"{p}_visor3d.html"
    with open(salida, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"Escrito {salida} ({len(html) / 1e6:.1f} MB). Ábralo con doble clic.")


PLANTILLA = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phantom 4: dosis 3D interactiva</title>
<style>
  :root { --fondo:#000; --panel:rgba(18,18,22,.88); --borde:#33333b; --texto:#e8e8ec; --tenue:#9a9aa6; --acento:#f4a340; }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; background:var(--fondo); color:var(--texto);
    font:14px/1.35 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; overflow:hidden; }
  #lienzo { position:fixed; inset:0; width:100%; height:100%; touch-action:none; cursor:grab; display:block; }
  #lienzo.arrastrando { cursor:grabbing; }
  #encabezado { position:fixed; top:14px; left:calc(50% + 120px); transform:translateX(-50%); text-align:center;
    pointer-events:none; width:min(calc(100vw - 340px),760px); }
  #encabezado h1 { font-size:17px; font-weight:600; margin:0 0 3px; }
  #encabezado p { margin:0; color:var(--tenue); font-size:12.5px; }
  #panel { position:fixed; top:12px; left:12px; width:268px; max-height:calc(100% - 24px); overflow:auto;
    background:var(--panel); border:1px solid var(--borde); border-radius:10px; padding:12px 14px 14px;
    backdrop-filter:blur(6px); }
  #panel h2 { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--tenue);
    margin:14px 0 6px; font-weight:600; }
  #panel h2:first-of-type { margin-top:2px; }
  .botones { display:flex; flex-wrap:wrap; gap:6px; }
  button, select { background:#26262d; color:var(--texto); border:1px solid #3a3a44; border-radius:6px;
    padding:5px 9px; font:inherit; font-size:13px; cursor:pointer; }
  button:hover, select:hover { border-color:#5a5a66; }
  button.activo { border-color:var(--acento); color:#fff; background:#3a2a14; }
  .fila { display:grid; grid-template-columns:78px 1fr 46px; align-items:center; gap:6px; margin:4px 0; }
  .fila label { color:var(--tenue); font-size:12.5px; }
  .fila output { text-align:right; font-variant-numeric:tabular-nums; font-size:12.5px; }
  input[type=range] { width:100%; accent-color:var(--acento); }
  .modo { display:flex; flex-wrap:wrap; gap:6px; }
  .modo button { flex:1 1 calc(50% - 3px); }
  .nota { color:var(--tenue); font-size:12px; margin:6px 0 0; }
  #barra { position:fixed; right:18px; top:50%; transform:translateY(-50%); display:flex; align-items:stretch; gap:8px;
    pointer-events:none; }
  #barra canvas { width:16px; height:min(46vh,340px); border:1px solid #444; }
  #marcas { position:relative; width:40px; font-size:12px; font-variant-numeric:tabular-nums; }
  #marcas span { position:absolute; left:0; transform:translateY(50%); white-space:nowrap; }
  #etiquetaBarra { writing-mode:vertical-rl; transform:rotate(180deg); color:var(--tenue); font-size:12.5px; text-align:center; }
  #ayuda { position:fixed; bottom:12px; left:50%; transform:translateX(-50%); color:var(--tenue); font-size:12.5px;
    pointer-events:none; text-align:center; width:90vw; }
  #cargando { position:fixed; inset:0; display:flex; align-items:center; justify-content:center; font-size:15px;
    color:var(--tenue); background:#000; }
  #plegar { display:none; }
  @media (max-width: 760px) {
    #panel { width:auto; right:12px; top:auto; bottom:44px; max-height:52vh; }
    #panel.plegado > :not(#plegar) { display:none; }
    #plegar { display:block; width:100%; margin-bottom:6px; }
    #encabezado { left:50%; width:92vw; }
    #encabezado h1 { font-size:14px; } #encabezado p { display:none; }
    #barra { right:8px; } #barra canvas { height:30vh; }
  }
</style>
</head>
<body>
<canvas id="lienzo"></canvas>
<div id="encabezado"><h1 id="titulo"></h1><p id="subtitulo"></p></div>

<aside id="panel">
  <button id="plegar">Mostrar / ocultar controles</button>
  <h2>Vistas</h2>
  <div class="botones" id="vistas">
    <button data-vista="completa">Completa</button>
    <button data-vista="corte">Corte lateral</button>
    <button data-vista="glandula">Solo glándula</button>
    <button data-vista="coronal">Corte coronal</button>
    <button data-vista="articulo">Estilo artículo</button>
    <button data-vista="anatomia">Anatomía</button>
    <button data-vista="ct" class="soloCt">CT simulado</button>
  </div>

  <h2>Modo</h2>
  <div class="modo">
    <button id="modoLocal" class="activo">Dosis</button>
    <button id="modoMu">Anatomía (μ)</button>
    <button id="modoCt" class="soloCt">CT simulado</button>
    <button id="modoArt">Estilo artículo</button>
  </div>
  <p class="nota" id="notaModo"></p>

  <h2>Escala de color</h2>
  <div id="escalaLocal">
    <div class="fila"><label for="vmin">Mínimo</label><input type="range" id="vmin" min="0" max="12" step="0.1"><output id="ovmin"></output></div>
    <div class="fila"><label for="vmax">Máximo</label><input type="range" id="vmax" min="1" max="12.7" step="0.1"><output id="ovmax"></output></div>
  </div>
  <div id="escalaMu" hidden>
    <div class="fila"><label for="mmin">Mínimo</label><input type="range" id="mmin" min="0" max="0.7" step="0.005"><output id="ommin"></output></div>
    <div class="fila"><label for="mmax">Máximo</label><input type="range" id="mmax" min="0.05" max="0.8" step="0.005"><output id="ommax"></output></div>
  </div>
  <div id="escalaArt" hidden>
    <div class="fila"><label for="iref">Tope</label><input type="range" id="iref" min="2" max="20" step="0.1"><output id="oiref"></output></div>
  </div>

  <div id="opacidadCt" hidden>
    <h2>Opacidad (1/mm)</h2>
    <div class="fila"><label for="kct">CT</label><input type="range" id="kct" min="0" max="2" step="0.01"><output id="okct"></output></div>
  </div>
  <div id="opacidadTejidos">
  <h2>Opacidad por tejido (1/mm)</h2>
  <div class="fila"><label for="ka">Adiposo</label><input type="range" id="ka" min="0" max="0.1" step="0.001"><output id="oka"></output></div>
  <div class="fila"><label for="kg">Glandular</label><input type="range" id="kg" min="0" max="1" step="0.005"><output id="okg"></output></div>
  <div class="fila"><label for="ks">Piel</label><input type="range" id="ks" min="0" max="1" step="0.005"><output id="oks"></output></div>
  </div>

  <h2>Plano de corte</h2>
  <div class="fila"><label for="ejeCorte">Eje</label>
    <select id="ejeCorte" style="grid-column: span 2">
      <option value="0">Sin corte</option>
      <option value="3">Lateral (frente a la vista inicial)</option>
      <option value="2">Lateral (de lado)</option>
      <option value="1">Coronal (desde la pared torácica)</option>
    </select></div>
  <div class="fila"><label for="posCorte">Posición</label><input type="range" id="posCorte" min="0" max="1" step="0.005"><output id="oposCorte"></output></div>

  <h2>Imagen</h2>
  <div class="fila"><label for="calidad">Calidad</label>
    <select id="calidad" style="grid-column: span 2">
      <option value="0.35">Alta</option>
      <option value="0.6" selected>Normal</option>
      <option value="1.0">Rápida</option>
    </select></div>
  <div class="botones" style="margin-top:8px">
    <button id="reiniciar">Reiniciar vista</button>
    <button id="guardar">Guardar PNG</button>
  </div>
  <p class="nota">La dosis de cada vóxel es la del tejido que contiene (sin aire). Volumen remuestreado a <span id="tamVoxel"></span>.</p>
</aside>

<div id="barra"><canvas id="lut" width="1" height="256"></canvas><div id="marcas"></div><div id="etiquetaBarra"></div></div>
<div id="ayuda">Arrastre para rotar · rueda o pellizco para acercar · doble clic para reiniciar · pared torácica arriba</div>
<div id="cargando">Cargando el volumen…</div>

<script>
const META = __META__;
const LUT = __LUT__;
const DATOS = "__DATOS__";
const DATOS_CT = "__DATOS_CT__";
</script>
<script>
"use strict";
// ---------- Utilidades de matrices (columna mayor, como WebGL) ----------
function perspectiva(fovy, asp, n, f) {
  const t = 1 / Math.tan(fovy / 2), m = new Float32Array(16);
  m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f); return m;
}
function mirarA(ojo, obj, arriba) {
  const z = norm(resta(ojo, obj)), x = norm(cruz(arriba, z)), y = cruz(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
    -punto(x, ojo), -punto(y, ojo), -punto(z, ojo), 1]);
}
function mult(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s;
  }
  return o;
}
function invertir(m) {
  const a = m, o = new Float32Array(16);
  const b00 = a[0]*a[5]-a[1]*a[4], b01 = a[0]*a[6]-a[2]*a[4], b02 = a[0]*a[7]-a[3]*a[4];
  const b03 = a[1]*a[6]-a[2]*a[5], b04 = a[1]*a[7]-a[3]*a[5], b05 = a[2]*a[7]-a[3]*a[6];
  const b06 = a[8]*a[13]-a[9]*a[12], b07 = a[8]*a[14]-a[10]*a[12], b08 = a[8]*a[15]-a[11]*a[12];
  const b09 = a[9]*a[14]-a[10]*a[13], b10 = a[9]*a[15]-a[11]*a[13], b11 = a[10]*a[15]-a[11]*a[14];
  const d = 1 / (b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06);
  o[0]=(a[5]*b11-a[6]*b10+a[7]*b09)*d; o[1]=(a[2]*b10-a[1]*b11-a[3]*b09)*d; o[2]=(a[13]*b05-a[14]*b04+a[15]*b03)*d; o[3]=(a[10]*b04-a[9]*b05-a[11]*b03)*d;
  o[4]=(a[6]*b08-a[4]*b11-a[7]*b07)*d; o[5]=(a[0]*b11-a[2]*b08+a[3]*b07)*d; o[6]=(a[14]*b02-a[12]*b05-a[15]*b01)*d; o[7]=(a[8]*b05-a[10]*b02+a[11]*b01)*d;
  o[8]=(a[4]*b10-a[5]*b08+a[7]*b06)*d; o[9]=(a[1]*b08-a[0]*b10-a[3]*b06)*d; o[10]=(a[12]*b04-a[13]*b02+a[15]*b00)*d; o[11]=(a[9]*b02-a[8]*b04-a[11]*b00)*d;
  o[12]=(a[5]*b07-a[4]*b09-a[6]*b06)*d; o[13]=(a[0]*b09-a[1]*b07+a[2]*b06)*d; o[14]=(a[13]*b01-a[12]*b03-a[14]*b00)*d; o[15]=(a[8]*b03-a[9]*b01+a[10]*b00)*d;
  return o;
}
const resta = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const cruz = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const punto = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; };

// ---------- Shaders ----------
const VS = `#version 300 es
in vec2 aPos; out vec2 vNdc;
void main(){ vNdc = aPos; gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FS = `#version 300 es
precision highp float; precision highp sampler3D;
uniform sampler3D uVol, uCt; uniform sampler2D uLut;
uniform float uCtMax, uKct;
uniform mat4 uInvVP; uniform vec3 uCam, uHalf, uK, uE, uLuz, uTexel, uMu;
uniform float uDmax, uVmin, uVmax, uPaso, uIref, uCortePos, uMmin, uMmax;
uniform int uModo, uCorte;
in vec2 vNdc; out vec4 color;

// Mundo: x = eje x del volumen, y = vertical (pared torácica arriba), z = eje y del volumen
vec3 aTex(vec3 p){ return vec3(p.x / (2.0*uHalf.x) + 0.5, p.z / (2.0*uHalf.z) + 0.5, 0.5 - p.y / (2.0*uHalf.y)); }
float xCt(vec3 t){ return clamp((texture(uCt, t).r * uCtMax - uMmin) / max(uMmax - uMmin, 1e-4), 0.0, 1.0); }
float kCt(vec3 t){ float x = xCt(t); return uKct * x * x; }
float kEn(vec3 t){ return uModo == 3 ? kCt(t) : dot(texture(uVol, t).gba, uK); }
bool cortado(vec3 t){
  if (uCorte == 3) return t.y < uCortePos;          // quita el frente (eje y del volumen)
  if (uCorte == 2) return t.x < uCortePos;          // quita un lado (eje x del volumen)
  if (uCorte == 1) return t.z < uCortePos;          // quita desde la pared torácica (eje z)
  return false;
}
void main(){
  vec4 w = uInvVP * vec4(vNdc, 1.0, 1.0);
  vec3 dir = normalize(w.xyz / w.w - uCam);
  vec3 inv = 1.0 / dir;
  vec3 t0 = (-uHalf - uCam) * inv, t1 = (uHalf - uCam) * inv;
  vec3 tmin = min(t0, t1), tmax = max(t0, t1);
  float tn = max(max(max(tmin.x, tmin.y), tmin.z), 0.0);
  float tf = min(min(tmax.x, tmax.y), tmax.z);
  if (tf <= tn) { color = vec4(0.0, 0.0, 0.0, 1.0); return; }
  float jit = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  vec3 acum = vec3(0.0); float T = 1.0, I = 0.0;
  float kmax = uModo == 3 ? max(uKct, 1e-6) : max(max(uK.x, uK.y), max(uK.z, 1e-6));
  for (int i = 0; i < 2048; i++) {
    float t = tn + (float(i) + jit) * uPaso;
    if (t > tf) break;
    vec3 tc = aTex(uCam + dir * t);
    if (cortado(tc)) continue;
    vec4 s = texture(uVol, tc);
    float k = uModo == 3 ? kCt(tc) : dot(s.gba, uK);
    if (k < 1e-6) continue;
    float a = 1.0 - exp(-k * uPaso);
    // Sombreado: normal = -gradiente de la opacidad (en coordenadas del mundo)
    vec3 g = vec3(kEn(tc + vec3(uTexel.x,0,0)) - kEn(tc - vec3(uTexel.x,0,0)),
                  kEn(tc + vec3(0,uTexel.y,0)) - kEn(tc - vec3(0,uTexel.y,0)),
                  kEn(tc + vec3(0,0,uTexel.z)) - kEn(tc - vec3(0,0,uTexel.z))) * 0.5;
    vec3 gm = vec3(g.x, -g.z, g.y);
    float gn = length(gm);
    float lam = gn > 1e-6 ? max(dot(-gm / gn, uLuz), 0.0) : 0.0;
    float wsh = clamp(gn / (0.15 * kmax), 0.0, 1.0);
    float sombra = 1.0 - wsh + wsh * (0.40 + 0.85 * lam);
    float d = s.r * uDmax;
    if (uModo == 0) {
      vec3 c = texture(uLut, vec2(clamp((d - uVmin) / max(uVmax - uVmin, 1e-3), 0.0, 1.0), 0.5)).rgb;
      acum += T * a * c * sombra;
    } else if (uModo == 3) {
      acum += T * a * vec3(0.12 + 0.88 * xCt(tc)) * sombra;
    } else if (uModo == 2) {
      float mu = dot(s.gba, uMu) / max(s.g + s.b + s.a, 1e-3);
      float x = clamp((mu - uMmin) / max(uMmax - uMmin, 1e-4), 0.0, 1.0);
      acum += T * a * vec3(0.12 + 0.88 * x) * sombra;
    } else {
      float em = 1.0 - exp(-dot(s.gba, uE) * uPaso);
      I += T * em * d * sombra;
    }
    T *= 1.0 - a;
    if (T < 0.004) break;
  }
  if (uModo == 1) acum = I > 0.0 ? texture(uLut, vec2(clamp(I / uIref, 0.0, 1.0), 0.5)).rgb : vec3(0.0);
  color = vec4(acum, 1.0);
}`;

// ---------- Estado ----------
const PRESETS = {
  local:    { k: [0.004, 0.60, 0.20], vmin: 2.5, vmax: 11 },
  mu:       { k: [0.010, 0.60, 0.20] },
  articulo: { k: [0.012, 0.60, 0.60], e: [0.03, 0.60, 0.15], iref: 7.0 },
};
const S = {
  modo: 0, k: PRESETS.local.k.slice(), kArt: PRESETS.articulo.k.slice(), kMu: PRESETS.mu.k.slice(), e: PRESETS.articulo.e.slice(),
  mmin: 0, mmax: 1, cmin: 0.2, cmax: 0.4, kct: 0.5,
  vmin: PRESETS.local.vmin, vmax: PRESETS.local.vmax, iref: PRESETS.articulo.iref,
  corte: 0, cortePos: 0.5, paso: 0.6,
  yaw: 0, pitch: 25 * Math.PI / 180, dist: 0, escala: 1,
};

const lienzo = document.getElementById("lienzo");
const gl = lienzo.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
const $ = id => document.getElementById(id);

function compilar(tipo, src) {
  const sh = gl.createShader(tipo); gl.shaderSource(sh, src); gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
  return sh;
}

async function descomprimir(b64) {
  const bin = atob(b64), n = bin.length, bytes = new Uint8Array(n);
  for (let i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
  const flujo = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(flujo).arrayBuffer());
}

let prog, U = {}, radio = 1;
const DIST0 = 3.5;   // distancia inicial de la cámara, en radios del volumen
async function iniciar() {
  $("titulo").textContent = META.titulo;
  $("subtitulo").textContent = META.subtitulo;
  $("tamVoxel").textContent = META.voxel_mm.map(v => v.toFixed(2)).join(" × ") + " mm";
  if (!gl) { $("cargando").textContent = "Este navegador no tiene WebGL2. Pruebe con Chrome, Edge o Firefox actualizados."; return; }
  if (typeof DecompressionStream === "undefined") { $("cargando").textContent = "Este navegador es demasiado antiguo (falta DecompressionStream)."; return; }

  prog = gl.createProgram();
  gl.attachShader(prog, compilar(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compilar(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  for (const n of ["uCt","uCtMax","uKct","uVol","uLut","uInvVP","uCam","uHalf","uK","uE","uLuz","uTexel","uMu","uDmax","uVmin","uVmax","uPaso","uIref","uCortePos","uMmin","uMmax","uModo","uCorte"])
    U[n] = gl.getUniformLocation(prog, n);

  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "aPos");
  gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

  const datos = await descomprimir(DATOS);
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, META.nx, META.ny, META.nz, 0, gl.RGBA, gl.UNSIGNED_BYTE, datos);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);

  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) { lut[4*i] = LUT[3*i]; lut[4*i+1] = LUT[3*i+1]; lut[4*i+2] = LUT[3*i+2]; lut[4*i+3] = 255; }
  const tl = gl.createTexture(); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tl);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, lut);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.uniform1i(U.uVol, 0); gl.uniform1i(U.uLut, 1); gl.uniform1i(U.uCt, 2);
  // CT simulado: segunda textura 3D (un canal); si no hay, una textura vacía de 1 vóxel
  const tct = gl.createTexture(); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_3D, tct);
  if (META.ct) {
    const ct = await descomprimir(DATOS_CT);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, META.nx, META.ny, META.nz, 0, gl.RED, gl.UNSIGNED_BYTE, ct);
    gl.uniform1f(U.uCtMax, META.ct.max);
    S.cmin = META.ct.cmin; S.cmax = META.ct.cmax;
  } else {
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, 1, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(1));
    for (const b of document.querySelectorAll(".soloCt")) b.remove();
  }
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
  gl.activeTexture(gl.TEXTURE0);

  // Mundo: (Lx, Lz vertical, Ly profundidad)
  gl.uniform3f(U.uHalf, META.Lx / 2, META.Lz / 2, META.Ly / 2);
  gl.uniform3f(U.uTexel, 1 / META.nx, 1 / META.ny, 1 / META.nz);
  gl.uniform1f(U.uDmax, META.dmax);
  gl.uniform3fv(U.uMu, META.mu);
  S.mmin = Math.round((META.mu[0] - 0.05) * 200) / 200;  S.mmax = Math.round((META.mu[2] + 0.02) * 200) / 200;
  PRESETS.mu.mmin = S.mmin; PRESETS.mu.mmax = S.mmax;
  radio = 0.5 * Math.hypot(META.Lx, META.Ly, META.Lz);
  S.dist = DIST0 * radio;

  dibujarBarra(); conectarControles(); aplicarVista("completa");
  $("cargando").remove();
  window.__visorListo = true;
}

// ---------- Dibujo ----------
let pendiente = false, temporizador = null, ultimaInteraccion = 0;
function pedirDibujo(interactivo) {
  S.escala = interactivo ? 0.5 : 1;
  if (interactivo) {
    clearTimeout(temporizador);
    temporizador = setTimeout(() => pedirDibujo(false), 180);
  }
  if (!pendiente) { pendiente = true; requestAnimationFrame(dibujar); }
}
function dibujar() {
  pendiente = false;
  const dpr = Math.min(window.devicePixelRatio || 1, 2) * S.escala;
  const w = Math.max(1, Math.round(lienzo.clientWidth * dpr)), h = Math.max(1, Math.round(lienzo.clientHeight * dpr));
  if (lienzo.width !== w || lienzo.height !== h) { lienzo.width = w; lienzo.height = h; }
  gl.viewport(0, 0, w, h);

  const cp = Math.cos(S.pitch), ojo = [S.dist * Math.sin(S.yaw) * cp, S.dist * Math.sin(S.pitch), -S.dist * Math.cos(S.yaw) * cp];
  const vista = mirarA(ojo, [0, 0, 0], [0, 1, 0]);
  const proy = perspectiva(30 * Math.PI / 180, w / h, Math.max(1, S.dist - 2 * radio), S.dist + 2 * radio);
  // Centrar la mama en el espacio libre entre el panel y la barra de color (solo en pantallas anchas)
  const anchoCss = lienzo.clientWidth, altoCss = lienzo.clientHeight;
  if (anchoCss > 760) {
    const izq = $("panel").getBoundingClientRect().right, der = $("barra").getBoundingClientRect().left;
    proy[8] = -((izq + der) / 2 - anchoCss / 2) * 2 / anchoCss;
  }
  proy[9] = -(-14) * 2 / altoCss;      // un poco hacia abajo, lejos del título
  gl.uniformMatrix4fv(U.uInvVP, false, invertir(mult(proy, vista)));
  gl.uniform3fv(U.uCam, ojo);
  // Luz: desde arriba a la izquierda de la cámara
  const adelante = norm(resta([0, 0, 0], ojo)), der = norm(cruz(adelante, [0, 1, 0])), arr = cruz(der, adelante);
  const luz = norm([-adelante[0] - 0.6 * der[0] + 1.0 * arr[0], -adelante[1] - 0.6 * der[1] + 1.0 * arr[1], -adelante[2] - 0.6 * der[2] + 1.0 * arr[2]]);
  gl.uniform3fv(U.uLuz, luz);

  const vox = Math.min(...META.voxel_mm);
  gl.uniform1f(U.uPaso, vox * S.paso * (S.escala < 1 ? 1.6 : 1));
  gl.uniform1i(U.uModo, S.modo);
  gl.uniform3fv(U.uK, kActual());
  gl.uniform1f(U.uMmin, S.modo === 3 ? S.cmin : S.mmin); gl.uniform1f(U.uMmax, S.modo === 3 ? S.cmax : S.mmax);
  gl.uniform1f(U.uKct, S.kct);
  gl.uniform3fv(U.uE, S.e);
  gl.uniform1f(U.uVmin, S.vmin); gl.uniform1f(U.uVmax, S.vmax); gl.uniform1f(U.uIref, S.iref);
  gl.uniform1i(U.uCorte, S.corte); gl.uniform1f(U.uCortePos, S.cortePos);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function kActual() { return S.modo === 0 ? S.k : S.modo === 2 ? S.kMu : S.kArt; }
function dibujarBarra() {
  const c = $("lut"), ctx = c.getContext("2d"), img = ctx.createImageData(1, 256);
  for (let i = 0; i < 256; i++) {
    const j = 255 - i, g = Math.round(255 * (0.12 + 0.88 * j / 255));
    img.data.set(S.modo >= 2 ? [g, g, g, 255] : [LUT[3*j], LUT[3*j+1], LUT[3*j+2], 255], 4 * i);
  }
  ctx.putImageData(img, 0, 0);
}
function actualizarMarcas() {
  const m = $("marcas"); m.innerHTML = "";
  const [a, b] = S.modo === 0 ? [S.vmin, S.vmax] : S.modo === 2 ? [S.mmin, S.mmax] : S.modo === 3 ? [S.cmin, S.cmax] : [0, S.iref];
  const r = b - a, paso = r > 6 ? 2 : r > 2.5 ? 1 : r > 1.2 ? 0.5 : r > 0.25 ? 0.05 : 0.02;
  for (let v = Math.ceil(a / paso) * paso; v <= b + 1e-6; v += paso) {
    const s = document.createElement("span");
    s.style.bottom = (100 * (v - a) / (b - a)) + "%";
    s.textContent = "– " + (S.modo >= 2 ? v.toFixed(2) : Number.isInteger(v) ? v : v.toFixed(1));
    m.appendChild(s);
  }
  $("etiquetaBarra").textContent = S.modo === 0 ? "Dosis absorbida (mGy)"
    : S.modo === 2 ? "μ a " + META.energia_kev + " keV (1/cm)" : S.modo === 3 ? "μ reconstruido (1/cm)" : "Brillo acumulado (u.a.)";
  $("notaModo").textContent = S.modo === 0
    ? "El color es la dosis del tejido en cada punto."
    : S.modo === 3
    ? "Lo que vería el escáner: μ reconstruido (FDK) de proyecciones simuladas con MC-GPU, con ruido, dispersión y endurecimiento del haz. La opacidad sale del propio valor de μ, sin usar las etiquetas."
    : S.modo === 2
    ? "Imagen anatómica ideal: cada tejido con su coeficiente de atenuación (adiposo " + META.mu[0].toFixed(3) + ", glandular " + META.mu[1].toFixed(3) + ", piel " + META.mu[2].toFixed(3) + " 1/cm). Sin ruido ni artefactos."
    : "Como la figura del artículo: el brillo se suma a lo largo de la vista (dosis × espesor). No es una escala de dosis.";
  dibujarBarra();
}

// ---------- Controles ----------
function sincronizarControles() {
  const k = kActual();
  $("ka").value = k[0]; $("kg").value = k[1]; $("ks").value = k[2];
  $("vmin").value = S.vmin; $("vmax").value = S.vmax; $("iref").value = S.iref;
  $("ejeCorte").value = String(S.corte); $("posCorte").value = S.cortePos;
  $("modoLocal").classList.toggle("activo", S.modo === 0); $("modoArt").classList.toggle("activo", S.modo === 1);
  $("modoMu").classList.toggle("activo", S.modo === 2);
  if ($("modoCt")) $("modoCt").classList.toggle("activo", S.modo === 3);
  $("escalaLocal").hidden = S.modo !== 0; $("escalaArt").hidden = S.modo !== 1; $("escalaMu").hidden = S.modo < 2;
  $("opacidadCt").hidden = S.modo !== 3; $("opacidadTejidos").hidden = S.modo === 3;
  const [w0, w1] = S.modo === 3 ? [S.cmin, S.cmax] : [S.mmin, S.mmax];
  $("mmin").value = w0; $("mmax").value = w1;
  $("ommin").textContent = (+w0).toFixed(3); $("ommax").textContent = (+w1).toFixed(3);
  $("kct").value = S.kct; $("okct").textContent = (+S.kct).toFixed(2);
  for (const id of ["ka", "kg", "ks"]) $("o" + id).textContent = (+$(id).value).toFixed(3);
  $("ovmin").textContent = (+S.vmin).toFixed(1); $("ovmax").textContent = (+S.vmax).toFixed(1);
  $("oiref").textContent = (+S.iref).toFixed(1);
  $("oposCorte").textContent = Math.round(S.cortePos * 100) + " %";
  $("posCorte").disabled = S.corte === 0;
  actualizarMarcas();
}
function aplicarVista(v) {
  for (const b of document.querySelectorAll("#vistas button")) b.classList.toggle("activo", b.dataset.vista === v);
  S.modo = 0; S.k = PRESETS.local.k.slice(); S.vmin = PRESETS.local.vmin; S.vmax = PRESETS.local.vmax;
  S.corte = 0; S.cortePos = 0.5;
  if (v === "corte") S.corte = 3;
  if (v === "glandula") { S.k = [0, 0.6, 0]; }
  if (v === "coronal") { S.corte = 1; S.cortePos = 0.35; S.k = [0.004, 0.6, 0.2]; }
  if (v === "ct") { S.modo = 3; S.kct = 0.5; S.cmin = META.ct.cmin; S.cmax = META.ct.cmax; S.corte = 3; }
  if (v === "anatomia") { S.modo = 2; S.kMu = PRESETS.mu.k.slice(); S.mmin = PRESETS.mu.mmin; S.mmax = PRESETS.mu.mmax; S.corte = 3; }
  if (v === "articulo") { S.modo = 1; S.kArt = PRESETS.articulo.k.slice(); S.e = PRESETS.articulo.e.slice(); S.iref = PRESETS.articulo.iref; }
  sincronizarControles(); pedirDibujo(false);
}
function conectarControles() {
  for (const b of document.querySelectorAll("#vistas button")) b.onclick = () => aplicarVista(b.dataset.vista);
  const quitarVista = () => { for (const b of document.querySelectorAll("#vistas button")) b.classList.remove("activo"); };
  $("modoLocal").onclick = () => { S.modo = 0; quitarVista(); sincronizarControles(); pedirDibujo(false); };
  $("modoArt").onclick = () => { S.modo = 1; quitarVista(); sincronizarControles(); pedirDibujo(false); };
  $("modoMu").onclick = () => { S.modo = 2; quitarVista(); sincronizarControles(); pedirDibujo(false); };
  if ($("modoCt")) $("modoCt").onclick = () => { S.modo = 3; quitarVista(); sincronizarControles(); pedirDibujo(false); };
  $("mmin").oninput = () => {
    if (S.modo === 3) S.cmin = Math.min(+$("mmin").value, S.cmax - 0.01); else S.mmin = Math.min(+$("mmin").value, S.mmax - 0.01);
    sincronizarControles(); pedirDibujo(true); };
  $("mmax").oninput = () => {
    if (S.modo === 3) S.cmax = Math.max(+$("mmax").value, S.cmin + 0.01); else S.mmax = Math.max(+$("mmax").value, S.mmin + 0.01);
    sincronizarControles(); pedirDibujo(true); };
  $("kct").oninput = () => { S.kct = +$("kct").value; quitarVista(); sincronizarControles(); pedirDibujo(true); };
  ["ka", "kg", "ks"].forEach((id, i) => $(id).oninput = () => {
    kActual()[i] = +$(id).value; quitarVista(); sincronizarControles(); pedirDibujo(true); });
  $("vmin").oninput = () => { S.vmin = Math.min(+$("vmin").value, S.vmax - 0.2); sincronizarControles(); pedirDibujo(true); };
  $("vmax").oninput = () => { S.vmax = Math.max(+$("vmax").value, S.vmin + 0.2); sincronizarControles(); pedirDibujo(true); };
  $("iref").oninput = () => { S.iref = +$("iref").value; sincronizarControles(); pedirDibujo(true); };
  $("ejeCorte").onchange = () => { S.corte = +$("ejeCorte").value; quitarVista(); sincronizarControles(); pedirDibujo(false); };
  $("posCorte").oninput = () => { S.cortePos = +$("posCorte").value; sincronizarControles(); pedirDibujo(true); };
  $("calidad").onchange = () => { S.paso = +$("calidad").value; pedirDibujo(false); };
  $("reiniciar").onclick = reiniciarCamara;
  $("guardar").onclick = () => { dibujar(); const a = document.createElement("a");
    a.download = "phantom4_visor3d.png"; a.href = lienzo.toDataURL("image/png"); a.click(); };
  $("plegar").onclick = () => $("panel").classList.toggle("plegado");
  if (window.matchMedia("(max-width: 760px)").matches) $("panel").classList.add("plegado");

  // Rotar, acercar (mouse, rueda, dedos)
  const punteros = new Map(); let distPellizco = 0;
  lienzo.addEventListener("pointerdown", e => { lienzo.setPointerCapture(e.pointerId); punteros.set(e.pointerId, [e.clientX, e.clientY]); lienzo.classList.add("arrastrando"); });
  lienzo.addEventListener("pointermove", e => {
    if (!punteros.has(e.pointerId)) return;
    const prev = punteros.get(e.pointerId); punteros.set(e.pointerId, [e.clientX, e.clientY]);
    if (punteros.size === 1) {
      S.yaw -= (e.clientX - prev[0]) * 0.008;
      S.pitch = Math.max(-1.55, Math.min(1.55, S.pitch + (e.clientY - prev[1]) * 0.008));
    } else if (punteros.size === 2) {
      const [p, q] = [...punteros.values()], d = Math.hypot(p[0] - q[0], p[1] - q[1]);
      if (distPellizco) zoom(distPellizco / d);
      distPellizco = d;
    }
    pedirDibujo(true);
  });
  const soltar = e => { punteros.delete(e.pointerId); distPellizco = 0; if (!punteros.size) lienzo.classList.remove("arrastrando"); };
  lienzo.addEventListener("pointerup", soltar); lienzo.addEventListener("pointercancel", soltar);
  lienzo.addEventListener("wheel", e => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.0012)); pedirDibujo(true); }, { passive: false });
  lienzo.addEventListener("dblclick", reiniciarCamara);
  window.addEventListener("resize", () => pedirDibujo(false));
}
function zoom(f) { S.dist = Math.max(1.05 * radio, Math.min(6 * radio, S.dist * f)); }
function reiniciarCamara() { S.yaw = 0; S.pitch = 25 * Math.PI / 180; S.dist = DIST0 * radio; pedirDibujo(false); }

iniciar().catch(err => { $("cargando").textContent = "Error al iniciar el visor: " + err.message; console.error(err); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
