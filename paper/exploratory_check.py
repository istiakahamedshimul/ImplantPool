"""Section 5.9 of the paper: the external test again, with only those negative images that carry another finding.

This check was not planned. It was made after the external result was known, and it uses the saved scores only.

How to use it: open notebooks/3_external_test_vindr.ipynb, let it finish, paste this file into a new cell at the end and
run that cell. It needs the variables of that notebook. In a full run it stops if the numbers of negative images differ
from the paper (1,028 for calcification, 816 for nodule or mass).
"""

_v = EXT["vindr"]["ok"]
_r = pd.read_csv(EXT["vindr"]["source"], usecols=["image_id", "class_name"])
# a reader marked something else than "No finding"
_other = _v.image_id.isin(set(_r.image_id[_r.class_name != "No finding"].astype(str))).values
_t = _v.copy()
for _k in MAIN_CLS:  # -1 leaves an image out, as for images marked by one reader only
    _t[_k] = np.where((_v[_k] == 0) & ~_other, -1, _v[_k])
    print(f"{_k}: {int((_t[_k] == 1).sum())} positive, {int((_t[_k] == 0).sum())} negative images with another finding")
if not SMOKE:
    assert [int((_t[_k] == 0).sum()) for _k in MAIN_CLS] == [1028, 816], "these are not the negatives of the paper"
_rows = [
    compare(
        EXT["vindr"]["S"][e],
        _t,
        _t.image_id.values,
        BLOB[e]["pick"],
        EXT["vindr"]["classes"],
        ENCODERS[e]["label"],
        "VinDr-CXR, negatives with another finding only",
    )[0]
    for e in EXT["vindr"]["S"]
]
save_table(
    pd.concat(_rows),
    "T36_vindr_exploratory_abnormal_negatives_only",
    "Exploratory, made after the result was known: only negatives with another finding.",
    show=False,
)
_m = pd.concat(_rows)
_m = _m[(_m.finding == "mean of the two main findings") & (_m.lesions == "small") & (_m.method_id == "avg|plain")]
display(_m[["encoder", "auc", "gain_of_version_2", "gain_low", "gain_high"]].round(3))
