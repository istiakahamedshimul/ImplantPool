"""Charts of the paper (Figures 5 to 11, 13 and A.14), drawn from the saved tables of the runs only.

    python paper/make_figures.py results paper_figures

No analysis happens here: every value is read from a table. The ROC curves are drawn from the saved scores of the
locked images, and the script stops if their AUC differs from the saved table.
"""

import json
import sys
from pathlib import Path
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from outputs import locked_scores, one, table

RESULTS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
_installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Liberation Sans", "Arial", "DejaVu Sans") if f in _installed)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#8A97A3",
        "xtick.color": "#22303C",
        "ytick.color": "#22303C",
        "text.color": "#22303C",
        "axes.labelcolor": "#22303C",
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "xtick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
    }
)
W = 6.5
GRID = "#E3E8EC"
INK = "#22303C"
MUTE = "#55636F"
C = {"ours": "#D9661F", "imp": "#2A6FC4", "none": "#5F6B76", "blur": "#12A07F", "pub": "#22303C", "single": "#5F6B76"}
MK = {"ours": "o", "imp": "s", "none": "o", "blur": "^", "pub": "D", "single": "o"}
ENC = (("DINOv2-B/14", "DINOv2"), ("RAD-DINO", "RAD-DINO"))
USED = {}


def grid(a, ax="x"):
    a.grid(True, axis=ax, color=GRID, lw=0.6)


def num(v, s=False):
    t = f"{abs(v):.3f}"
    return ("\u2212" if v < 0 and float(t) > 0 else "+" if s and float(t) > 0 else "") + t


def dot(a, x, lo, hi, y, k, hollow=False, ms=5.5):
    a.plot([lo, hi], [y, y], color=C[k], lw=1.5, solid_capstyle="butt", zorder=3)
    a.plot(
        [x],
        [y],
        marker=MK[k],
        ms=ms + (1 if k == "ours" else 0),
        color=C[k],
        mfc="white" if hollow else C[k],
        mec=C[k] if hollow else "white",
        mew=1.2 if hollow else 0.7,
        zorder=4,
        ls="",
    )


def save(f, n):
    f.savefig(f"{OUT}/{n}.pdf")
    f.savefig(f"{OUT}/{n}.png", dpi=200)
    plt.close(f)


def rec(n, k, *v):
    USED.setdefault(n, {})[k] = [float(x) for x in v]


M0 = "mean of Calcification and Nodule"
M = "mean of the two main findings"
D = table(RESULTS, "development", "T10_comparisons")
A = table(RESULTS, "development", "T11_all_methods_development")
L = table(RESULTS, "locked", "T20_locked_test")
L = L[L.images == "locked images"]
V = table(RESULTS, "external", "T32_vindr")


def band(a, y, c="#FCF0E4"):
    a.axhspan(y - 0.5, y + 0.5, color=c, lw=0, zorder=0)


# --- development: gains
rows = [
    ("ImplantPool vs. no implants (rule 1)", "version 2 minus the same average without implants", "ours"),
    ("ImplantPool vs. blur control (rule 2)", "version 2 minus the same average with control implants", "ours"),
    ("ImplantPool vs. best single method", "version 2 minus the best single method without implants (nested)", "ours"),
    ("ImplantPool vs. global-token probe", "version 2 minus CLS (published)", "ours"),
    ("Implants only vs. no implants", "implants, place not taught, minus no implants", "imp"),
    ("ImplantPool vs. implants only", "teaching the place, on top of the implants", "ours"),
]
f, ax = plt.subplots(1, 2, figsize=(W, 2.25), sharey=True, sharex=True)
for a, (e, t) in zip(ax, ENC):
    for i, (lab, c, k) in enumerate(rows):
        r = one(D, encoder=e, comparison=c, finding=M0, lesions="small")
        y = -i - (0.45 if i > 3 else 0)
        dot(a, r.gain, r.ci_low, r.ci_high, y, k)
        a.text(0.262, y, num(r.gain, 1), va="center", ha="right", fontsize=7.5)
        rec("figure05_development_gains", e + "|" + lab, r.gain, r.ci_low, r.ci_high)
    a.axvline(0, color=MUTE, lw=0.8, zorder=2)
    a.set_title(t)
    a.set_xlim(-0.01, 0.265)
    a.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    grid(a)
    a.set_xlabel("Gain in AUC")
ax[0].set_yticks([-i - (0.45 if i > 3 else 0) for i in range(6)], [r[0] for r in rows])
ax[0].set_ylim(-6, 0.6)
f.tight_layout(pad=0.3, w_pad=1.2)
save(f, "figure05_development_gains")

# --- development: every method
meth = [
    ("ImplantPool", "avg|imp+place", "ours", 0),
    ("Implants only", "avg|imp", "imp", 0),
    ("No implants", "avg|plain", "none", 0),
    ("Blur control", "avg|blur+place", "blur", 0),
    None,
    ("Global-token probe", "cls", "pub", 1),
    ("Patch-mean probe", "patch_mean", "pub", 1),
    None,
] + [
    (n + " head", i + "|plain", "single", 1)
    for n, i in (("Top-1", "topk_1"), ("Top-4", "topk_4"), ("Top-16", "topk_16"), ("Top-64", "topk_64"), ("ABMIL", "abmil"), ("GLoRI-style", "glori"))
]


def allm(e, name):
    f, ax = plt.subplots(1, 2, figsize=(W, 3.35), sharey=True, sharex=True)
    for a, (fi, t) in zip(ax, (("Calcification", "Small calcifications"), ("Nodule", "Small nodules"))):
        y = 0
        tk = []
        for m in meth:
            if m is None:
                y -= 0.45
                continue
            r = one(A, encoder=e, method_id=m[1], finding=fi, lesions="small")
            if m[2] == "ours":
                band(a, y)
            dot(a, r.auc, r.ci_low, r.ci_high, y, m[2], m[3])
            a.text(1.005, y, num(r.auc), va="center", ha="right", fontsize=7.5)
            tk.append((y, m[0]))
            rec(name, fi + "|" + m[0], r.auc, r.ci_low, r.ci_high)
            y -= 1
        a.axvline(0.5, color=MUTE, lw=0.8, zorder=2)
        a.set_title(t)
        grid(a)
        a.set_xlabel("AUC")
        a.set_xlim(0.44, 1.01)
        a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax[0].set_yticks([t[0] for t in tk], [t[1] for t in tk])
    ax[0].set_ylim(y + 0.4, 0.65)
    f.tight_layout(pad=0.3, w_pad=1.2)
    save(f, name)


allm("DINOv2-B/14", "figure06_development_methods_dinov2")
allm("RAD-DINO", "figureA14_development_methods_raddino")

# --- development: single heads by arm
arms = (("ImplantPool", "imp+place", "ours"), ("Implants only", "imp", "imp"), ("No implants", "plain", "none"), ("Blur control", "blur+place", "blur"))
f, ax = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
hd = (("Top-1", "topk_1"), ("Top-4", "topk_4"), ("Top-16", "topk_16"), ("Top-64", "topk_64"), ("ABMIL", "abmil"), ("GLoRI-\nstyle", "glori"))
for a, (e, t) in zip(ax, ENC):
    for i, (n, h) in enumerate(hd):
        v = []
        for j, (lab, s, k) in enumerate(arms):
            r = one(A, encoder=e, method_id=f"{h}|{s}", finding=M0, lesions="small")
            v.append(r.auc)
            a.plot(i + (j - 1.5) * 0.17, r.auc, marker=MK[k], ms=6.2 if k == "ours" else 5.4, color=C[k], mec="white", mew=0.6, ls="", zorder=4)
            rec("figure07_single_heads", f"{e}|{h}|{s}", r.auc)
        if i % 2 == 0:
            a.axvspan(i - 0.5, i + 0.5, color="#F5F7F9", lw=0, zorder=0)
    a.set_xticks(range(6), [x[0] for x in hd])
    a.set_xlim(-0.5, 5.5)
    a.set_ylim(0.5, 0.85)
    a.set_yticks([0.5, 0.6, 0.7, 0.8])
    a.set_title(t)
    grid(a, "y")
    a.tick_params(axis="x", length=0)
    a.tick_params(axis="y", labelsize=7.5)
ax[0].set_ylabel("Mean AUC, small lesions")
f.legend(
    handles=[Line2D([], [], marker=MK[k], color=C[k], ls="", ms=6, mec="white", label=l) for l, _, k in arms],
    loc="lower center",
    ncol=4,
    frameon=False,
    handletextpad=0.2,
    columnspacing=1.8,
)
f.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.095, 1, 1))
save(f, "figure07_single_heads")

# --- the two tests, same rows everywhere
T = [
    ("ImplantPool", "avg|imp+place", "ours", 0),
    ("Implants only", "avg|imp", "imp", 0),
    ("No implants", "avg|plain", "none", 0),
    ("Blur control", "avg|blur+place", "blur", 0),
    ("Best single head", "S", "single", 1),
    ("Patch-mean probe", "patch_mean", "pub", 1),
    ("Global-token probe", "cls", "pub", 1),
]
f, ax = plt.subplots(2, 2, figsize=(W, 4.15), sharey=True, sharex=True)
for q, (d, lab) in enumerate(((L, "(a) Internal test"), (V, "(b) External test, VinDr-CXR"))):
    for a, (e, t) in zip(ax[q], ENC):
        for i, (n, m, k, h) in enumerate(T):
            r = one(d, encoder=e, method_id=("topk_16|plain" if e.startswith("DINO") else "topk_1|plain") if m == "S" else m, finding=M, lesions="small")
            if k == "ours":
                band(a, -i)
            dot(a, r.auc, r.ci_low, r.ci_high, -i, k, h)
            a.text(0.955, -i, num(r.auc), va="center", ha="right", fontsize=7.5, fontweight="bold" if k == "ours" else "normal")
            rec("figure08_two_tests", f"{lab}|{e}|{n}", r.auc, r.ci_low, r.ci_high)
        a.set_title(t, pad=4)
        grid(a)
        a.set_xlim(0.52, 0.96)
        a.set_xticks([0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9])
        a.xaxis.set_major_formatter(lambda x, _: f"{x:.2f}")
        a.tick_params(axis="x", labelbottom=True)
    ax[q, 0].set_yticks([-i for i in range(7)], [x[0] for x in T])
    ax[q, 0].set_ylim(-6.6, 0.6)
for a in ax[1]:
    a.set_xlabel("Mean AUC, small lesions")
f.tight_layout(pad=0.3, w_pad=1.2, h_pad=2.6, rect=(0, 0, 1, 0.955))
for q, lab in enumerate(("(a) Internal test: locked patients", "(b) External test: VinDr-CXR")):
    f.text(0.004, ax[q, 0].get_position().y1 + 0.052, lab, fontsize=9, fontweight="bold", va="bottom")
save(f, "figure08_two_tests")


# --- ROC, locked set, DINOv2
def roc(y, s):
    o = np.argsort(-s, kind="stable")
    y = y[o]
    s = s[o]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    k = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.r_[0, tp[k]] / y.sum()
    fp = np.r_[0, fp[k]] / (1 - y).sum()
    return fp, tp, float(np.trapezoid(tp, fp))


S = locked_scores(RESULTS, "dinov2")
f, ax = plt.subplots(1, 2, figsize=(6.1, 3.25), sharey=True, layout="constrained")
for a, (fi, t) in zip(ax, (("Calcification", "Small calcifications"), ("Nodule", "Small nodules"))):
    q = S[(S[fi] == 0) | (S[fi + "_size"] == "small")]
    y = q[fi].to_numpy()
    hs = []
    a.plot([0, 1], [0, 1], color="#8A97A3", lw=0.8, ls=(0, (5, 3)), zorder=1)
    for n, i, k, ls in (
        ("ImplantPool", "avg|imp+place", "ours", "-"),
        ("No implants", "avg|plain", "none", "-"),
        ("Global-token probe", "cls", "imp", (0, (4, 1.3))),
    ):
        x, z, u = roc(y, q[f"{i} [{fi}]"].to_numpy())
        r = one(L, encoder="DINOv2-B/14", method_id=i, finding=fi, lesions="small")
        assert abs(u - r.auc) < 5e-4, (u, r.auc)
        rec("figure09_locked_roc", fi + "|" + n, u)
        c = "#22303C" if i == "cls" else C[k]
        a.plot(x, z, color=c, lw=2 if k == "ours" else 1.5, ls=ls, zorder=4 if k == "ours" else 3)
        hs.append(Line2D([], [], color=c, lw=2 if k == "ours" else 1.5, ls=ls, label=f"{n}, {u:.3f}"))
    a.legend(
        handles=hs,
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        edgecolor="none",
        title="AUC",
        title_fontsize=7.5,
        alignment="left",
        handlelength=1.9,
        borderpad=0.2,
    )
    a.set_title(t)
    a.set_aspect("equal")
    a.set_xlim(-0.01, 1.01)
    a.set_ylim(-0.01, 1.01)
    a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    grid(a, "both")
    a.set_xlabel("1 \u2212 specificity")
    a.tick_params(axis="y", labelsize=7.5)
ax[0].set_ylabel("Sensitivity")
f.get_layout_engine().set(w_pad=0.04, h_pad=0.07, wspace=0.04)
save(f, "figure09_locked_roc")

# --- VinDr: gain by lesion size
f, ax = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True, sharex=True)
G = (("Calcification", "Calcification"), ("Nodule or mass", "Nodule"), ("Mean of both", M))
for a, (e, t) in zip(ax, ENC):
    for i, (n, fi) in enumerate(G):
        for j, (z, sz) in enumerate((("small", "Small"), ("large", "Large"))):
            r = one(V, encoder=e, method_id="avg|plain", finding=fi, lesions=z)
            y = -i - (j - 0.5) * 0.38
            c = "#D9661F"
            a.plot([r.gain_low, r.gain_high], [y, y], color=c, lw=1.5, zorder=3)
            a.plot(
                r.gain_of_version_2,
                y,
                marker="o",
                ms=6.2 if z == "small" else 5.6,
                color=c,
                mfc=c if z == "small" else "white",
                mec="white" if z == "small" else c,
                mew=0.7 if z == "small" else 1.3,
                ls="",
                zorder=4,
            )
            a.text(0.31, y, num(r.gain_of_version_2, 1), va="center", ha="right", fontsize=7.5)
            rec("figure10_gain_by_size", f"{e}|{n}|{z}", r.gain_of_version_2, r.gain_low, r.gain_high)
    a.axvline(0, color=MUTE, lw=0.9, zorder=2)
    a.set_title(t)
    grid(a)
    a.set_xlim(-0.23, 0.315)
    a.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    a.xaxis.set_major_formatter(lambda x, _: num(x)[:-1] if x else "0")
    a.set_xlabel("Gain in AUC")
ax[0].set_yticks([0, -1, -2], [g[0] for g in G])
ax[0].set_ylim(-2.5, 0.5)
f.legend(
    handles=[
        Line2D([], [], marker="o", color="#D9661F", lw=1.5, ms=6, mec="white", label="Small lesions"),
        Line2D([], [], marker="o", color="#D9661F", mfc="white", mec="#D9661F", mew=1.3, lw=1.5, ms=5.6, label="Large lesions"),
    ],
    loc="lower center",
    ncol=2,
    frameon=False,
)
f.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.1, 1, 1))
save(f, "figure10_gain_by_size")

# --- pointing
PT = table(RESULTS, "development", "T14_pointing")
f, ax = plt.subplots(1, 2, figsize=(W, 2.55), sharey=True)
F3 = ("Calcification", "Nodule", "Mass")
wd = 0.19
tr = (
    ("No implants", "no implants", "none"),
    ("Blur control", "control implants (blur)", "blur"),
    ("Implants only", "implants, place not taught", "imp"),
    ("ImplantPool", "implants, place taught", "ours"),
)
for a, (e, t) in zip(ax, ENC):
    for i, fi in enumerate(F3):
        ch = PT[(PT.encoder == e) & (PT.finding == fi) & (PT.lesions == "small") & PT["head"].str.startswith("chance")].iloc[0].hit_rate
        rec("figure11_pointing", f"{e}|{fi}|chance", 100 * ch)
        for j, (lab, s, k) in enumerate(tr):
            h = 100 * one(PT, encoder=e, finding=fi, lesions="small", head="ABMIL", training=s).hit_rate
            x = i + (j - 1.5) * (wd + 0.025)
            a.bar(x, h, wd, color=C[k], zorder=3)
            a.text(x, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)
            rec("figure11_pointing", f"{e}|{fi}|{lab}", h)
        a.plot([i - 0.45, i + 0.45], [100 * ch] * 2, color=INK, lw=1.1, ls=(0, (3, 2)), zorder=5)
    a.set_xticks(range(3), ["Small\ncalcifications", "Small\nnodules", "Small\nmasses"])
    a.tick_params(axis="x", length=0, labelsize=8)
    a.set_title(t)
    a.set_ylim(0, 88)
    a.set_yticks([0, 20, 40, 60, 80])
    grid(a, "y")
    a.tick_params(axis="y", labelsize=7.5)
ax[0].set_ylabel("Hits inside the box (%)")
f.legend(
    handles=[Patch(color=C[k], label=l) for l, _, k in tr] + [Line2D([], [], color=INK, lw=1.1, ls=(0, (3, 2)), label="Chance")],
    loc="lower center",
    ncol=5,
    frameon=False,
    handlelength=1.3,
    columnspacing=1.5,
)
f.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.09, 1, 1))
save(f, "figure11_pointing")

# --- overlap
O = table(RESULTS, "development", "T13_implant_overlap")
f, ax = plt.subplots(1, 2, figsize=(W, 2.25), sharey=True)
for a, (e, t) in zip(ax, ENC):
    for i, fi in enumerate(F3):
        for j, (lab, s, c) in enumerate((("Lesion implant", "lesion implant", C["ours"]), ("Blur control", "control: published blur", C["blur"]))):
            h = one(O, encoder=e, finding=fi, lesions="small", implant=s).overlap_corrected
            x = i + (j - 0.5) * 0.32
            a.bar(x, h, 0.29, color=c, zorder=3)
            a.text(x, max(h, 0) + 0.02, ("\u2212" if round(h, 2) < 0 else "") + f"{abs(h):.2f}", ha="center", va="bottom", fontsize=7.5)
            rec("figure13_overlap", f"{e}|{fi}|{lab}", h)
    a.axhline(0, color=MUTE, lw=0.8, zorder=4)
    a.set_xticks(range(3), ["Small\ncalcifications", "Small\nnodules", "Small\nmasses"])
    a.tick_params(axis="x", length=0, labelsize=8)
    a.set_title(t)
    a.set_ylim(-0.06, 1)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1])
    grid(a, "y")
    a.tick_params(axis="y", labelsize=7.5)
ax[0].set_ylabel("Overlap with real lesions")
f.legend(
    handles=[Patch(color=C["ours"], label="Lesion implant"), Patch(color=C["blur"], label="Blur control")],
    loc="lower center",
    ncol=2,
    frameon=False,
    handlelength=1.3,
)
f.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.105, 1, 1))
save(f, "figure13_overlap")
json.dump(USED, open(OUT / "values_drawn.json", "w"), indent=1)
