# GPU Monte Carlo dosimetry of dedicated breast CT on an HPC cluster

Voxel-level 3D dose map of a patient-derived breast phantom in a cone-beam breast CT scanner, simulated with the GPU Monte Carlo code **MC-GPU v1.3** on the **Kabré** supercomputer (CeNAT, Costa Rica). The project reproduces the dosimetry of Phantom 4 in scanner 3 from Mettivier et al. (2024) and extends it with a simulated CT acquisition, an FDK reconstruction parallelized with OpenMP, and an interactive WebGL 3D viewer.

It was developed during the **Costa Rica HPC School 2026** mini-hackathon (December 2026).

![Dose maps](figures/phantom4_dosis_cortes.png)

**[Open the interactive 3D viewer](https://dilan-vf.github.io/mcgpu-breast-ct-dosimetry/)**: dose, anatomy and simulated CT; runs in the browser with WebGL2, no installation needed.

## Highlights

- **Physics:** photon transport (photoelectric, Compton, Rayleigh; PENELOPE 2006 models) through a 410 × 410 × 411 voxel breast with skin, adipose and glandular tissue, from a 49 kV W spectrum (HVL 1.41 mm Al) over 300 projections.
- **Scale:** 6 × 10¹² simulated histories in 10 independent batches, run as Slurm job arrays on Tesla V100 and NVIDIA L40S nodes.
- **Validation:** mean skin dose and mean breast dose agree with the published values to within 1 %.
- **HPC:** GPU throughput comparison (V100 vs L40S), batch-based statistical uncertainty, and strong-scaling measurement of an OpenMP backprojection (16.4× on 20 cores).
- **Visualization:** a self-contained HTML viewer that ray-marches the 3D dose volume on the user's GPU.

## Results

All doses are normalized to a mean glandular dose (MGD) of 5 mGy, as in the reference article.

| Quantity | This work | Mettivier et al. 2024 (Phantom 4, scanner 3) |
| --- | --- | --- |
| Mean skin dose (MSD) | 9.02 mGy (+80 % vs MGD) | 9.09 mGy (+82 %), Table S5 |
| Mean breast dose (MBD) | 4.87 mGy (−2.5 %) | 4.83 mGy (−3 %), Table S4 |
| MGD per photon per projection | 1.92 × 10⁻¹⁰ mGy | 1.8–2.45 × 10⁻¹⁰ mGy (Phantoms 1, 2, 3, 10) |
| Glandular dose coefficient of variation | 22.5 % | 19.1 % (scanner 3 average) |

- Glandular dose rises from the chest wall to the nipple: 3.42 → 4.49 → 5.25 → 6.09 → 7.42 mGy.
- Statistical uncertainty per voxel (1σ, from the 10 batches): 0.91 % glandular, 1.00 % adipose, 0.64 % skin.

![3D dose rendering](figures/phantom4_vista3d.png)

### Performance

![Performance](figures/performance.png)

| Batch of 6 × 10¹¹ histories | Tesla V100-PCIe-32GB | NVIDIA L40S (48 GB) | L40S / V100 |
| --- | --- | --- | --- |
| Throughput | 1.134 × 10⁹ histories/s | 2.064 × 10⁹ histories/s | 1.82 |
| Transport time | 529.2 ± 0.8 s | 290.9 ± 0.1 s | 1.82 |
| Initialization + output | 23.4 s | 15.3 s | 1.53 |
| Full Slurm job | 9 min 56 s | 5 min 50 s | 1.70 |

The L40S is only 1.82× faster despite having several times more FP32 throughput. A likely reason, not yet confirmed by profiling: the MC-GPU kernel samples Compton and Rayleigh scattering and rotates directions in double precision, which is much slower than single precision on the L40S.

### Simulated breast CT

The same scanner geometry was used to simulate 300 projections at clinical dose (5.33 × 10¹² histories) plus an air scan, and the volume was reconstructed with FDK (cosine weighting, ramp filter with Hann window, voxel-driven backprojection in C with OpenMP).

![Simulated CT](figures/phantom4_ct_cortes.png)

- Reconstructed μ: adipose 0.261, glandular 0.309, skin 0.360 cm⁻¹ (ideal at 25 keV: 0.357 / 0.493 / 0.534 cm⁻¹), which shows beam hardening; glandular–adipose CNR 6.0.
- Backprojection strong scaling on a 20-core Xeon Silver 4316 node: 55.8 s → 3.4 s with 20 threads (16.4×); Amdahl fit gives a parallel fraction p ≈ 0.989.

## Pipeline

| Step | Script | Runs on |
| --- | --- | --- |
| 1. Find Phantom 4 in the Zenodo dataset and extract its labels | `01_identificar_phantom.py` | laptop |
| 2. Convert labels to the MC-GPU (penEasy) voxel format | `02_etiquetas_a_mcgpu.py` | laptop |
| 3. Generate the 49 kV W spectrum matched to HVL 1.41 mm Al (SpekPy) | `03_espectro_49kV.py` | laptop |
| 4. Write MC-GPU input files (scanner 3 geometry, half-cone beam) | `04_generar_input.py` | laptop |
| 5. Compile MC-GPU and run the batches as a job array | `kabre/compilar_mcgpu.sh`, `kabre/lotes.slurm` | GPU nodes |
| 6. Average batches, uncertainty, normalization, figures | `05_figura_dosis.py`, `kabre/analisis.slurm` | CPU node |
| 7. 3D rendering and interactive viewer | `06_vista3d.py`, `07_visor3d.py` | CPU node / laptop |
| 8. Simulated CT projections | `08_ct_entradas.py`, `kabre/ct.slurm` | GPU nodes |
| 9. FDK reconstruction with OpenMP | `09_reconstruir_ct.py`, `kabre/fdk_retro.c`, `kabre/reconstruir_ct.slurm` | CPU node |

Code comments and command-line help are in Spanish.

## How to reproduce

Requirements: Python 3.7+ with the packages in `requirements.txt`; on the cluster, CUDA 12.4 and GCC 12.4 (CUDA 13 no longer compiles MC-GPU v1.3 for the V100).

```bash
pip install -r requirements.txt

# Phantom dataset (262 MB, CC BY 4.0): https://zenodo.org/records/4529852
# File uncompressed_dicom.zip, MD5 4c27cc48e4ca84dc1e41f77b27fff158
python 01_identificar_phantom.py uncompressed_dicom.zip --extraer 64 --salida phantom4
python 02_etiquetas_a_mcgpu.py phantom4
python 03_espectro_49kV.py
python 04_generar_input.py phantom4 --historias 2e9 --semilla 1001   # one input per batch

# On the cluster (Slurm), from the repository folder
bash kabre/compilar_mcgpu.sh
sbatch -p nukwa-v100 --array=1-4  kabre/lotes.slurm
sbatch -p nukwa-l40s --array=5-10 kabre/lotes.slurm
sbatch kabre/analisis.slurm
```

The repository already includes the converted phantom (`phantom4.vox.gz`), the spectrum and the exact input files used (`runs/dose/` and `runs/ct/`); copy those inputs to the repository root to run them. Partition names and modules in `kabre/` are specific to Kabré.

## Run logs

`logs/` holds the original Slurm output of every run on Kabré, and `logs/sacct_trabajos.txt` the job accounting exported with `sacct` (node, start, end and elapsed time; cluster local time).

| Log files | What they contain |
| --- | --- |
| `mcgpu-prueba_652146.log`, `mcgpu-prueba_652147.log` | Short test runs on the V100 and the L40S |
| `mcgpu-lote_652476_1..4.log` | Dose batches 1–4 (Tesla V100) |
| `mcgpu-lote_652477_5..10.log` | Dose batches 5–10 (NVIDIA L40S) |
| `mcgpu-analisis_652552.log` | Batch averaging, uncertainty and the dose statistics reported above |
| `vista3d_*.log` | 3D renderings |
| `mcgpu-ct_653323_*.log`, `mcgpu-ct_653324_*.log` | Simulated CT projections (L40S: tasks 1–6 and the air scan, 11; V100: tasks 7–10) |
| `ct-recon_653773.log`, `ct-recon_653774.log` | FDK reconstruction and OpenMP thread sweep, with 20 and 40 logical CPUs |

The performance table can be regenerated from them with `bash kabre/resumen_tiempos.sh logs/mcgpu-lote_*.log`.

## Implementation notes

- **Histories per projection.** The first number in an MC-GPU v1.3 input file is simulated in every projection.
- **Half-cone beam.** MC-GPU v1.3 only emits a symmetric cone, so the source is placed in the chest-wall plane with a detector of twice the height. Half the photons reproduce the clinical beam and the other half leave the volume, so dose per clinical photon is twice the dose per simulated history.
- **Uncertainty.** The `*_PercentRelError2sigma.raw` file of v1.3 underestimates the noise about 20 times; uncertainty is computed from the spread between independent batches instead.
- **Not modeled:** the anode heel effect, which the reference article also left out.

## Repository layout

```
├── 0*_*.py, mcgpu_comun.py      pipeline scripts and shared helpers
├── kabre/                        Slurm scripts, build script, OpenMP backprojector (C)
│   ├── MCGPU_v1.3/               MC-GPU source (public domain, FDA)
│   └── cuda_samples_common/      CUDA sample headers (BSD-3-Clause, NVIDIA)
├── materiales/                   material files for air, adipose, glandular tissue and skin
├── runs/                         exact MC-GPU inputs used for the dose and CT runs
├── results/                      CT reconstruction summary and OpenMP scaling data
├── logs/                         Slurm output of every run and sacct job accounting
├── figures/                      figures shown in this README
├── docs/index.html               interactive 3D viewer (GitHub Pages)
└── pruebas/                      end-to-end test with a synthetic phantom
```

## References

- G. Mettivier et al., "Virtual dosimetry study with three cone-beam breast computed tomography scanners using a fast GPU-based Monte Carlo code," *Phys. Med. Biol.* 69, 045028 (2024). https://doi.org/10.1088/1361-6560/ad2012
- A. Badal and A. Badano, "Accelerating Monte Carlo simulations of photon transport in a voxelized geometry using a massively parallel graphics processing unit," *Med. Phys.* 36, 4878–4880 (2009). Code: https://github.com/DIDSR/MCGPU
- Breast phantoms: Zenodo record 4529852 (CC BY 4.0). https://zenodo.org/records/4529852
- Material files from VICTRE_MCGPU: https://github.com/DIDSR/VICTRE_MCGPU

## Acknowledgments

Computations were performed on the Kabré supercomputer of the Costa Rica National High Technology Center (CeNAT). Developed during the Costa Rica HPC School 2026.

## License

The code written for this project is released under the MIT License (see `LICENSE`). Third-party components keep their own terms; see `THIRD_PARTY_NOTICES.md`.

## Author

Dilan Vega Fernández, physicist (Universidad de Costa Rica). ORCID: [0009-0001-5359-5410](https://orcid.org/0009-0001-5359-5410)
