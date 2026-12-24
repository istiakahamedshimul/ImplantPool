# Third-party notices

## Code

**embeddings-noise-eliminators**, https://github.com/iupui-soic/embeddings-noise-eliminators
By R. Muthyala, Z. Yin, A. Jilla, F. Li, T. Dapamede, B. Khosravi, M. Chavoshi, J. Gichoya and S. Purkayastha.
Published under the Apache License 2.0. A copy of the license is in `LICENSES/Apache-2.0_embeddings-noise-eliminators.txt`. That repository has no NOTICE file.

Parts of this repository were adapted from it and **changed**:

| Original file | Where it is used here | What was changed |
| --- | --- | --- |
| `common/perturbations.py` | `implant_pool.py`, class `LesionImplant`, and the same code in the notebooks | The calling style and the seeding from the file name were kept. New: lesion-like shapes, the rough lung map, and the blur placed at the same position and size as an implant (blur control). |
| `common/bbox_pool.py` | `implant_pool.py`, function `extract_all_implant`; box-to-patch rule in the notebooks | Pooling inside a given box was replaced by heads that need no box. |
| `common/probing.py` | probes in the notebooks | Shortened; F1 score and file saving removed. The settings were kept in notebook 0. Notebooks 1 to 3 choose the strength of regularization on validation patients. |
| `common/stats.py` | DeLong test and Benjamini-Hochberg step in notebook 0 | Written with SciPy ranks; same estimators. |
| `scripts/run_chestxdet10_smalllesion.py` | box-level sampling in notebook 0 | Location-matched negatives were added. |

Published values of Muthyala et al. are typed into notebook 0 for comparison and are marked there as published.

## Model weights (downloaded at run time, not included)

- **DINOv2 ViT-B/14**, https://huggingface.co/facebook/dinov2-base. Oquab et al., 2024.
- **RAD-DINO**, https://huggingface.co/microsoft/rad-dino. Pérez-García et al., Nature Machine Intelligence, 2025.

Check the license on each model page before you use the weights.

## Data (not included)

- **ChestX-Det10**: Liu et al., arXiv 2006.10550.
- **NIH ChestX-ray14**: Wang et al., CVPR 2017. The images were provided by the NIH Clinical Center.
- **VinDr-CXR**: Nguyen et al., Scientific Data, 2022.

Each data set has its own terms of use.
