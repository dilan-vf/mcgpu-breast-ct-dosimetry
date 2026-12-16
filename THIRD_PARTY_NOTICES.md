# Third-party components

This repository redistributes the following components. Each keeps its own terms.

## MC-GPU v1.3 (`kabre/MCGPU_v1.3/`)

Source: https://github.com/DIDSR/MCGPU (commit recorded in `kabre/MCGPU_v1.3/COMMIT.txt`).
Developed by Andreu Badal at the U.S. Food and Drug Administration. It is in the public domain (Title 17, Section 105 of the United States Code); see the Disclaimer in `kabre/MCGPU_v1.3/README.md`.
The source files are included unmodified. This project only adds a build script (`kabre/compilar_mcgpu.sh`) and input files. Use of this code does not imply endorsement by the FDA.

## CUDA sample headers (`kabre/cuda_samples_common/`)

`helper_*.h` and `exception.h` from NVIDIA cuda-samples (version in `VERSION.txt`), distributed under the BSD-3-Clause license included in `kabre/cuda_samples_common/LICENSE`.

## Material files (`materiales/`, `pruebas/Aluminum__5-120keV.mcgpu.gz`)

From VICTRE_MCGPU (https://github.com/DIDSR/VICTRE_MCGPU), U.S. FDA, public domain.

## Breast phantom (`phantom4.vox.gz`)

`phantom4.vox.gz` is derived from breast 64 of the dataset in Zenodo record 4529852 (https://zenodo.org/records/4529852), licensed under Creative Commons Attribution 4.0 (CC BY 4.0). Changes: the first 25 chest-wall slices were removed, the volume was cropped to 410 × 410 × 411 voxels, and the tissue labels were converted to the MC-GPU voxel format (see `phantom4_meta.json`).
