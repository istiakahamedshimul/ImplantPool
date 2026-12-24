"""Tables 5 to 10 of the paper, as LaTeX rows, from the saved tables of the runs.

python paper/make_tables.py results paper_tables
"""

import sys
from pathlib import Path

from outputs import BLUR, IMPLANTPOOL, IMPLANTS_ONLY, MAIN_DEVELOPMENT, MAIN_TEST, NO_IMPLANTS, one, table

RESULTS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
D = table(RESULTS, "development", "T10_comparisons")
A = table(RESULTS, "development", "T11_all_methods_development")
L = table(RESULTS, "locked", "T20_locked_test")
L = L[L.images == "locked images"]
V = table(RESULTS, "external", "T32_vindr")
ENC = ("DINOv2-B/14", "RAD-DINO")


def num(x):
    return ("$-$" if x < 0 else "") + f"{abs(x):.3f}"


def signed(x):
    return ("$-$" if round(x, 3) < 0 else "+" if round(x, 3) > 0 else "") + f"{abs(x):.3f}"


def gain(r, bold=False):
    s = f"{signed(r.gain_of_version_2)} ({num(r.gain_low)} to {num(r.gain_high)})"
    return rf"\textbf{{{s}}}" if bold else s


def row(d, encoder, finding, lesions, method):
    return one(d, encoder=encoder, finding=finding, lesions=lesions, method_id=method)


def line(first, cells, end=""):
    return first + " & " + " & ".join(cells) + r" \\" + end


def save(name, lines):
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"\n% {name}\n" + "\n".join(lines))


# Table 5: development set
rows = []
for label, comparison in (
    ("No implants (rule 1)", "version 2 minus the same average without implants"),
    ("Blur control (rule 2)", "version 2 minus the same average with control implants"),
    ("Best single method, nested", "version 2 minus the best single method without implants (nested)"),
    ("Global-token probe", "version 2 minus CLS (published)"),
):
    r = [one(D, encoder=e, comparison=comparison, finding=MAIN_DEVELOPMENT, lesions="small") for e in ENC]
    rows.append(line(label, [f"{num(x.auc_second)} & {signed(x.gain)} ({num(x.ci_low)} to {num(x.ci_high)})" for x in r]))
save("table05_development", rows)


# Table 6: internal and external test, small lesions
def tests(d, names):
    out = []
    for label, finding, primary in names:
        cells = []
        for e in ENC:
            base, ours = row(d, e, finding, "small", NO_IMPLANTS), row(d, e, finding, "small", IMPLANTPOOL)
            cells += [num(base.auc), num(ours.auc), gain(base, primary and e == ENC[0])]
        out.append(line(label, cells, r" \addlinespace" if primary else ""))
    return out


primary = (r"\textbf{Primary measure}", MAIN_TEST, True)
save(
    "table06_tests",
    [r"\multicolumn{7}{@{}l}{\textit{Locked set, 1,612 images}} \\"]
    + tests(L, (primary, ("Calcification (40)", "Calcification", False), ("Nodule (102)", "Nodule", False), ("Mass (46)", "Mass", False)))
    + [r"\midrule", r"\multicolumn{7}{@{}l}{\textit{VinDr-CXR, 3,548 images}} \\"]
    + tests(V, (primary, ("Calcification (88)", "Calcification", False), ("Nodule or mass (202)", "Nodule", False))),
)

# Table 7: other methods. The best single head was chosen on the development set.
BEST = {ENC[0]: "topk_16|plain", ENC[1]: "topk_1|plain"}
rows = []
for title, d in (("Locked set", L), ("VinDr-CXR", V)):
    rows += ([r"\midrule"] if rows else []) + [rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
    for label, method in (("Blur control", BLUR), ("Global-token probe", "cls"), ("Patch-mean probe", "patch_mean"), ("Best single head, no implants", None)):
        r = [row(d, e, MAIN_TEST, "small", method or BEST[e]) for e in ENC]
        rows.append(line(label, [f"{num(x.auc)} & {gain(x)}" for x in r]))
save("table07_other_methods", rows)

# Table 8: the four training arms
rows = []
for label, method in (("No implants", NO_IMPLANTS), ("Blur control", BLUR), ("Implants only", IMPLANTS_ONLY), ("ImplantPool", IMPLANTPOOL)):
    cells = []
    for e in ENC:
        cells += [num(row(A, e, MAIN_DEVELOPMENT, "small", method).auc)] + [num(row(d, e, MAIN_TEST, "small", method).auc) for d in (L, V)]
    rows.append(line(label, cells))
save("table08_training_arms", rows)

# Table 9: large lesions
rows = []
for test, label, finding, d in (
    ("Locked", "calcification (62)", "Calcification", L),
    ("", "nodule (105)", "Nodule", L),
    ("", "mean of both", MAIN_TEST, L),
    ("VinDr-CXR", "calcification (89)", "Calcification", V),
    ("", "nodule or mass (203)", "Nodule", V),
    ("", "mean of both", MAIN_TEST, V),
):
    if test == "VinDr-CXR":
        rows.append(r"\midrule")
    r = [row(d, e, finding, "large", NO_IMPLANTS) for e in ENC]
    rows.append(line(f"{test} & {label}", [f"{num(x.auc)} & {gain(x)}" for x in r]))
save("table09_large_lesions", rows)

# Table 10: sensitivity at 90% specificity
rows = []
for label, finding, d in (
    ("Locked, calcification", "Calcification", L),
    ("Locked, nodule", "Nodule", L),
    ("VinDr-CXR, calcification", "Calcification", V),
    ("VinDr-CXR, nodule or mass", "Nodule", V),
):
    rows.append(line(label, [f"{row(d, e, finding, 'small', m).sensitivity_at_90_specificity:.3f}" for e in ENC for m in ("cls", NO_IMPLANTS, IMPLANTPOOL)]))
save("table10_sensitivity", rows)
