"""Figures 3 and 12 of the paper: implants in real X-rays, and attention maps on locked images.

    python paper/make_picture_figures.py results paper_figures

The pictures are cut out of the figures that the notebooks saved (F05 and F22) and only laid out again. They show X-rays
of NIH ChestX-ray14, so check its terms before you share them. Needs pdfimages and pdftoppm (poppler-utils).
"""

import glob
import subprocess
import sys
import tempfile
from pathlib import Path
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from outputs import folder

RESULTS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
TMP = tempfile.mkdtemp()
_installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Liberation Sans", "Arial", "DejaVu Sans") if f in _installed)
mpl.rcParams.update({"font.family": FONT, "font.size": 8, "pdf.fonttype": 42, "text.color": "#22303C"})


def page(pdf, dpi):
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(pdf), TMP + "/pg"], check=True)
    return Image.open(sorted(glob.glob(TMP + "/pg*.png"))[0]).convert("RGB")


# implants: the embedded pictures themselves
subprocess.run(["pdfimages", "-png", str(folder(RESULTS, "development") / "figures" / "F05_implant_examples.pdf"), TMP + "/f5"], check=True)
ims = [np.asarray(Image.open(f"{TMP}/f5-{i:03d}.png").convert("L")) for i in range(18)]
mm = [[12, 7, 10], [6, 9, 11], [49, 61, 56]]  # diameters printed in F05 for implant seed 43
names = ["Calcification", "Nodule", "Mass"]
W = 6.5
L = 0.24
g = 0.03
G = 0.13
top = 0.4
s = (W - L - 3 * g - 2 * G) / 6
H = top + 3 * s + 2 * 0.07
f = plt.figure(figsize=(W, H))
for r in range(3):
    y = H - top - s - r * (s + 0.07)
    f.text(0.09 / W, (y + s / 2) / H, names[r], rotation=90, va="center", ha="center", fontsize=8.5, fontweight="bold")
    for c in range(6):
        x = L + c * s + (c // 2) * (g + G) + (c % 2) * g
        a = f.add_axes([x / W, y / H, s / W, s / H])
        a.imshow(ims[r * 6 + c], cmap="gray", vmin=0, vmax=255, interpolation="none")
        a.axis("off")
        if r == 0:
            f.text((x + s / 2) / W, (H - top + 0.05) / H, "With implant" if c % 2 else "Original", ha="center", va="bottom", fontsize=8)
        if r == 0 and c % 2 == 0:
            f.text((x + s + g / 2) / W, (H - 0.02) / H, f"Example {c//2+1}", ha="center", va="top", fontsize=8.5, fontweight="bold")
        if c % 2:
            a.text(
                0.96,
                0.04,
                f"{mm[r][c//2]} mm",
                transform=a.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.5,
                color="white",
                bbox=dict(fc="black", ec="none", alpha=0.62, pad=1.5),
            )
f.savefig(OUT / "figure03_implant_examples.pdf", dpi=300)
f.savefig(OUT / "figure03_implant_examples.png", dpi=200)
plt.close(f)
# attention maps: panels cut from the original page, with their own colours and frames
im = np.asarray(page(folder(RESULTS, "locked") / "figures" / "F22_locked_maps.pdf", 300))
nonw = im.min(2) < 250
cols = nonw[int(im.shape[0] * 0.2) : int(im.shape[0] * 0.45)].mean(0) > 0.5
rows = nonw[:, :].mean(1) > 0.6


def runs(b):
    d = np.diff(np.r_[0, b.astype(int), 0])
    return [(i, j) for i, j in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if j - i > 200]


X, Y = runs(cols), runs(rows)
assert len(X) == 4 and len(Y) == 2
g = 0.05
top = 0.02
bot = 0.33
s = (W - L - 3 * g) / 4
H = top + 2 * s + g + bot
f = plt.figure(figsize=(W, H))
for r in range(2):
    y = H - top - s - r * (s + g)
    f.text(0.09 / W, (y + s / 2) / H, ("Small calcifications", "Small nodules")[r], rotation=90, va="center", ha="center", fontsize=8.5, fontweight="bold")
    for c in range(4):
        a = f.add_axes([(L + c * (s + g)) / W, y / H, s / W, s / H])
        a.imshow(im[Y[r][0] : Y[r][1], X[c][0] : X[c][1]], interpolation="none", aspect="auto")
        a.axis("off")
a = f.add_axes([2.55 / W, 0.12 / H, 1.25 / W, 0.09 / H])
base = np.full((1, 256, 3), 0.55)
col = mpl.colormaps["magma"](np.linspace(0, 1, 256))[None, :, :3]
a.imshow(0.55 * col + 0.45 * base, aspect="auto")
a.axis("off")
f.text(2.48 / W, 0.165 / H, "Attention: low", ha="right", va="center", fontsize=8)
f.text(3.87 / W, 0.165 / H, "high", ha="left", va="center", fontsize=8)
f.add_artist(mpl.patches.Rectangle((4.55 / W, 0.1 / H), 0.13 / W, 0.13 / H, fill=False, ec="#00c98c", lw=1.4))
f.text(4.76 / W, 0.165 / H, "Radiologist's box", ha="left", va="center", fontsize=8)
f.savefig(OUT / "figure12_locked_maps.pdf", dpi=300)
f.savefig(OUT / "figure12_locked_maps.png", dpi=200)
