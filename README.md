# ImplantPool

Code of the study on finding small lesions in chest X-rays with a frozen image encoder and without radiologists' boxes.

Frozen encoders such as DINOv2 lose small lesions when a whole X-ray is summed up in one vector. ImplantPool brings part of that signal back:

1. Simple lesion-like shapes (**implants**) are pasted into training X-rays that carry none of the findings.
2. Six small pooling heads are trained on the frozen patch tokens, with the implants and with ordinary yes/no image labels.
3. The place of every implant is known, so the heads are also taught where to look.
4. At test time, the scores of the six heads and of the published global-token probe are averaged. No box and no implant is needed.

The findings are calcification, nodule and mass. The encoders are DINOv2 ViT-B/14 (primary) and RAD-DINO. The encoder is never trained.

This repository holds code only: no outputs, no X-rays, no patient data and no model weights. **It is research code and must not be used for patients.**

## What is here

| Path | What it does |
| --- | --- |
| `implant_pool.py` | The method: implants, pooling heads and place loss. The same file is written by the notebooks when they run. |
| `notebooks/0_patient_map_and_first_experiment.ipynb` | Finds the patient behind each ChestX-Det10 image. Also holds our earlier experiment. |
| `notebooks/1_development.ipynb` | Trains all arms on the development images, applies the pass rule, saves and locks the models. |
| `notebooks/2_locked_test.ipynb` | Scores the 1,612 locked images with the saved models. |
| `notebooks/3_external_test_vindr.ipynb` | Scores 3,548 VinDr-CXR images with the saved models. |
| `notebooks/4_stronger_control.ipynb` | Stronger controls on the development images: bright bars and dark round shapes as visible as the implants, and an arm without implants that gets as many training steps. Tests whether the implants must look like lesions. |
| `notebooks/earlier_version/` | The first version of the method, which missed its own rule. Kept for transparency. |
| `paper/` | Scripts that turn the saved results into the tables and figures of the paper. |
| `requirements.txt` | Package versions of our runs. |
| `LICENSE` | License of this repository (Apache License 2.0). |
| `THIRD_PARTY_NOTICES.md` | Credit and license of the code this work builds on. |

The code cells of notebooks 0 to 3 are exactly the ones that produced the results of the paper. Only the outputs were removed, and a short note was added at the top of each notebook. Notebook 4 is shared without outputs; its rules are written in its first cell.

### Names in the code and in the paper

| In the paper | In the notebooks and tables |
| --- | --- |
| ImplantPool | version 2, `avg\|imp+place` |
| Implants only | `avg\|imp` |
| No implants (comparator) | `avg\|plain` |
| Blur control | `avg\|blur+place`, "control implants" |
| Bright bars, dark round shapes (stronger controls) | `bar+place`, `dark+place` (notebook 4) |
| No implants, matched steps | `plain+steps` (notebook 4) |
| Global-token probe | `cls`, "CLS (published)" |
| Patch-mean probe | `patch_mean` |
| Internal test | the locked test, stage `confirm` |
| External test | the outside test, stage `external` |

## Data

You need to download the data yourself and accept the terms of each data set. Nothing of it is in this repository.

| Data set | Official source | Copy that our notebooks read on Kaggle | Needed for |
| --- | --- | --- | --- |
| ChestX-Det10 | https://github.com/Deepwise-AILab/ChestX-Det10-Dataset | `mathurinache/chestxdetdataset` | all notebooks |
| NIH ChestX-ray14 | https://nihcc.app.box.com/v/ChestXray-NIHCC | `nih-chest-xrays/data` | notebook 0 (patient numbers) |
| VinDr-CXR | https://doi.org/10.13026/3akn-b287 | `awsaf49/vinbigdata-1024-image-dataset` | notebook 3 |

The two annotation files of ChestX-Det10 and the encoder weights (`facebook/dinov2-base` and `microsoft/rad-dino` on Hugging Face) are downloaded by the notebooks.

The Kaggle copy of VinDr-CXR comes from the VinBigData competition, whose rules do not allow the images to be passed on. Notebook 3 draws some of them in its figures, so do not publish its outputs.

## How to run it on Kaggle

We ran everything on Kaggle with two T4 GPUs. For each notebook:

1. Choose **Create > New Notebook**, then **File > Import Notebook**, and upload the `.ipynb` file.
2. In the settings, choose the accelerator **GPU T4 x2** and switch the internet on.
3. Use **Add Input** to attach what the table below lists.
4. For a first check, set `MODE = "smoke"` in the first code cell and run all cells. This uses a few images only, and its numbers mean nothing.
5. Set `MODE = "full"` again and choose **Save Version > Save & Run All**. The saved version keeps the output that the next notebook needs.

| Run in this order | Attach | Time in our runs |
| --- | --- | --- |
| `0_patient_map_and_first_experiment.ipynb` | `mathurinache/chestxdetdataset`, `nih-chest-xrays/data`; for its own VinDr-CXR part also `awsaf49/vinbigdata-1024-image-dataset` | about 2 hours |
| `1_development.ipynb` | `mathurinache/chestxdetdataset`, output of notebook 0 | about 90 minutes |
| `2_locked_test.ipynb` | `mathurinache/chestxdetdataset`, output of notebook 1 | about 5 minutes |
| `3_external_test_vindr.ipynb` | `mathurinache/chestxdetdataset`, output of notebook 1, `awsaf49/vinbigdata-1024-image-dataset` | about 10 minutes |
| `4_stronger_control.ipynb` (optional) | `mathurinache/chestxdetdataset`, output of notebook 1 | stops itself after at most 11 hours (`SESSION_HOURS`) |

Good to know:

- Use the same `MODE` in notebooks 1, 2 and 3. A smoke test cannot read the models of a full run.
- A smoke run of notebook 1 usually misses the pass rule, because it is far too small. Notebooks 2 and 3 then stop on purpose. To try them in smoke mode, set `CONFIRM_ANYWAY = True` there. Leave it `False` in a full run.
- You can skip notebook 0 and attach `nih-chest-xrays/data` to notebook 1 instead. Notebook 1 then finds the patients itself, which takes about 20 minutes more. Notebooks 2 and 3 read the patient map from the output of notebook 1.
- Notebook 4 uses `MODE = "quick"` for its first check instead of `"smoke"`. It reads only the development images and never opens the locked images or VinDr-CXR. It writes to `implant_pool_controls_full/`.
- Do not attach VinDr-CXR to notebook 2. It has its own test in notebook 3.
- Notebook 2 stops if notebook 1 did not pass its rule, if the models were changed, or if the locked images differ.
- If a full run stops because time is up, attach its output and run the notebook again with the same settings. It continues where it stopped.
- Saved models are Python pickle files. Load only files that you made yourself.
- GPU calculations are not identical on every machine, so small differences in the last digits are expected.

### On your own computer

The notebooks are written for Kaggle but do not depend on it. Install the packages with `pip install -r requirements.txt` and a PyTorch build that fits your GPU. Put the data sets and the outputs of earlier notebooks into one folder, and set two environment variables before you start Jupyter:

```bash
export SL_INPUT=/path/to/inputs    # data sets and outputs of earlier notebooks
export SL_WORK=/path/to/results    # where outputs are written
jupyter lab
```

We tested this route only with the small smoke run on made-up images, not with a full run.

## Tables and figures of the paper

Download the output folders of notebooks 1, 2 and 3 into one folder, for example `results/`:

```
results/implant_pool2_full_develop/
results/implant_pool2_full_confirm/
results/implant_pool2_full_external/
```

Then run:

```bash
python paper/make_tables.py results paper_tables
python paper/make_figures.py results paper_figures
python paper/make_picture_figures.py results paper_figures
```

The numbers of tables and figures below follow the current manuscript. The scripts were written for an earlier draft, so some of their file names still carry the older number; the last column gives the file to look for.

| In the paper | Made by | From | File written |
| --- | --- | --- | --- |
| Tables 1 to 3 | written by hand | the settings in Tables 2 and 3 are in `implant_pool.py` (`KINDS`), in notebook 1 (`ARMS`) and, for the three added arms, in notebook 4 (`NEW_ARMS`, `control_shapes.py`) | none |
| Table 4, size limits and counts | notebooks | `T01_cohort` and `T04_splits` (notebook 1), `T20_locked_test` (notebook 2), `T30_outside_data` (notebook 3) | none |
| Table 5, development set | `make_tables.py` | `T10_comparisons` (notebook 1) | `table05_development` |
| Table 6, both tests | `make_tables.py` | `T20_locked_test` (notebook 2), `T32_vindr` (notebook 3) | `table06_tests` |
| Table 7, other methods | `make_tables.py` | `T20_locked_test`, `T32_vindr` | `table07_other_methods` |
| Table 8, four training arms | `make_tables.py` | `T11_all_methods_development`, `T20_locked_test`, `T32_vindr` | `table08_training_arms` |
| Table 9, all training arms, development set | notebook 4 | `C5_comparisons` and `C6_auc_by_arm` (notebook 4) | none |
| Table 10, large lesions | `make_tables.py` | `T20_locked_test`, `T32_vindr` | `table09_large_lesions` |
| Table 11, sensitivity at 90% specificity | `make_tables.py` | `T20_locked_test`, `T32_vindr` | `table10_sensitivity` |
| Figures 1, 2 and 4 | drawn by a program | diagrams of the method and the study plan; not part of this repository | none |
| Figure 3, implants in real X-rays | `make_picture_figures.py` | figure `F05` of notebook 1 | `figure03_implant_examples` |
| Figures 5 to 7 and A.15, development set | `make_figures.py` | `T10_comparisons`, `T11_all_methods_development` | `figure05_development_gains`, `figure06_development_methods_dinov2`, `figure07_single_heads`, `figureA14_development_methods_raddino` |
| Figure 8, both tests | `make_figures.py` | `T20_locked_test`, `T32_vindr` | `figure08_two_tests` |
| Figure 9, ROC curves | `make_figures.py` | saved scores of the locked images (notebook 2) | `figure09_locked_roc` |
| Figure 10, all training arms, development set | notebook 4 | figure `G2_auc_by_arm` and table `C6_auc_by_arm` (notebook 4) | none |
| Figure 11, gain by lesion size | `make_figures.py` | `T32_vindr` | `figure10_gain_by_size` |
| Figure 12, where the heads look | `make_figures.py` | `T14_pointing` (notebook 1) | `figure11_pointing` |
| Figure 13, attention maps | `make_picture_figures.py` | figure `F22` of notebook 2 | `figure12_locked_maps` |
| Figure 14, overlap with real lesions | `make_figures.py` | `T13_implant_overlap` (notebook 1) | `figure13_overlap` |
| Section 5.10, exploratory check | `exploratory_check.py` | pasted into a new cell at the end of notebook 3 | none |

`make_picture_figures.py` also needs `pdfimages` and `pdftoppm` from poppler-utils.

## Rules we followed

- The pass rules were written before each test and are printed in the notebooks.
- The locked images and VinDr-CXR were scored once with the final models. Nothing was changed afterwards.
- A second external test (JSRT) was planned and dropped before any score was computed.
- The boxes of ChestX-Det10 were used only to sort lesions by size, to compare implants with real lesions and to check where the heads look. They were not used to train a head or to choose a setting.

If you develop the method further, use new test data. The locked images can no longer give an untouched test of a method that was shaped with these results.

## Credit and license

ImplantPool extends [embeddings-noise-eliminators](https://github.com/iupui-soic/embeddings-noise-eliminators) by Muthyala et al. (arXiv 2606.11606), which is published under the Apache License 2.0. Details are in `THIRD_PARTY_NOTICES.md`.

The new code in this repository is © 2026 Md Istiak Ahamed and is published under the Apache License 2.0; see `LICENSE`. The parts adapted from embeddings-noise-eliminators stay under their original Apache License 2.0, as listed in `THIRD_PARTY_NOTICES.md`.

## Citation

*To be added by the authors when the paper is published.* Please also cite Muthyala et al. (arXiv 2606.11606) and the data sets.
