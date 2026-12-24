"""Finds the saved outputs of the notebooks. Used by the other scripts in this folder.

Put the output folders of the three runs side by side in one folder, for example `results/`:

    results/implant_pool2_full_develop/     from notebooks/1_development.ipynb
    results/implant_pool2_full_confirm/     from notebooks/2_locked_test.ipynb
    results/implant_pool2_full_external/    from notebooks/3_external_test_vindr.ipynb
"""

import json
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FOLDERS = dict(development="implant_pool2_full_develop", locked="implant_pool2_full_confirm", external="implant_pool2_full_external")
FINDINGS = ["Calcification", "Nodule", "Mass"]
HEADS = ["topk_1", "topk_4", "topk_16", "topk_64", "abmil", "glori"]
ENCODERS = {"dinov2": "DINOv2-B/14", "raddino": "RAD-DINO"}
ANNOTATIONS = "https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det10-Dataset/master/{}.json"

# how the paper's names are written in the tables
IMPLANTPOOL, IMPLANTS_ONLY, NO_IMPLANTS, BLUR = "avg|imp+place", "avg|imp", "avg|plain", "avg|blur+place"
MAIN_DEVELOPMENT, MAIN_TEST = "mean of Calcification and Nodule", "mean of the two main findings"


def folder(results, run):
    p = Path(results) / FOLDERS[run]
    if not p.is_dir():
        raise SystemExit(f"{p} was not found. Download the output of that notebook first (see README.md).")
    return p


def table(results, run, name):
    return pd.read_csv(folder(results, run) / "tables" / f"{name}.csv")


def one(d, **k):
    """The single row that matches."""
    for a, b in k.items():
        d = d[d[a] == b]
    assert len(d) == 1, (k, len(d))
    return d.iloc[0]


def annotations(results):
    """The two annotation files of ChestX-Det10, downloaded once from the official repository."""
    out = {}
    for s in ("train", "test"):
        p = Path(results) / f"chestxdet10_{s}.json"
        if not p.exists():
            p.write_bytes(urllib.request.urlopen(ANNOTATIONS.format(s), timeout=60).read())
        out[s] = json.loads(p.read_text())
    return out


def median_area(entry, finding):
    a = [(b[2] - b[0]) * (b[3] - b[1]) for f, b in zip(entry["syms"], entry["boxes"]) if f == finding and b[2] > b[0] and b[3] > b[1]]
    return float(np.median(a)) if a else np.nan


def locked_scores(results, encoder="dinov2"):
    """Saved scores of the locked images with their labels and lesion sizes. Nothing is computed anew by a model."""
    ann = annotations(results)
    size = {f: {e["file_name"]: median_area(e, f) for s in ann for e in ann[s]} for f in FINDINGS}
    cut = {f: float(np.nanmedian([median_area(e, f) for e in ann["train"]])) for f in FINDINGS}  # official training split only
    run = folder(results, "locked")
    m = pd.read_csv(run / "tables" / "chestxdet10_to_nih_patient_map.csv", dtype=str)
    m = m[(m.split == "test") | m.patient.isin(set(m.patient[m.split == "test"]))].reset_index(drop=True)
    saved = sorted(run.glob(f"checkpoints/*/confirm_{encoder}.pkl"))
    if len(saved) != 1:
        raise SystemExit(f"expected one confirm_{encoder}.pkl under {run / 'checkpoints'}, found {len(saved)}")
    with open(saved[0], "rb") as fh:  # written by your own run; never open a pickle file from someone else
        scores = pickle.load(fh)[0]
    assert len(m) == len(scores["cls"]), "the locked images do not match the saved scores"
    d = m[["file", "split", "patient"]].copy()
    for f in FINDINGS:
        a = d.file.map(size[f])
        d[f] = a.notna().astype(int)
        d[f"{f}_size"] = np.where(a.isna(), "", np.where(a < cut[f], "small", "large"))
    for name, v in scores.items():
        for c, f in enumerate(FINDINGS):
            d[f"{name} [{f}]"] = v[:, c].astype(float)
    return d
