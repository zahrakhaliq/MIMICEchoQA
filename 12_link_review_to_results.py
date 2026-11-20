"""Link your manual-review ratings to the model results (run AFTER the review is finished; laptop only).

Writes AGGREGATE tables only (no questions, answers or ids). Groups with fewer than --min_n cases are suppressed.
It answers: do the models do worse/better on cases you rated as 'finding not visible', 'poor frame quality', etc.?
This is descriptive: 70 cases are too few for formal tests. Do not use it to choose which cases to review.

Usage (from echo_project\\perm_runs, same folders as 10_analyze_perm.py):
  python ..\\12_link_review_to_results.py --form ..\\review_form.csv --index ..\\results\\dataset_index.parquet --map ..\\results\\perm_indexes\\perm_option_map.csv --pred_dir ..\\predictions --perm_dir . --out_dir review_linkage
"""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["finding_visible", "frame_quality", "coverage", "question_clip_match", "reference_ok"]
NORM = {"y": "Yes", "yes": "Yes", "m": "Maybe", "maybe": "Maybe", "n": "No", "no": "No", "g": "Good", "good": "Good",
        "ok": "OK", "o": "OK", "p": "Poor", "poor": "Poor", "partial": "Partial", "a": "Partial", "d": "Doubt", "doubt": "Doubt"}

ap = argparse.ArgumentParser()
ap.add_argument("--form", default="..\\review_form.csv"); ap.add_argument("--index", required=True); ap.add_argument("--map", required=True)
ap.add_argument("--pred_dir", default="..\\predictions"); ap.add_argument("--perm_dir", default=".")
ap.add_argument("--analysis_script", default=None, help="path to 10_analyze_perm.py (default: next to this script)")
ap.add_argument("--min_n", type=int, default=5); ap.add_argument("--out_dir", default="review_linkage")
for m in ["qwen", "llava"]:
    ap.add_argument(f"--orig_{m}", default=None); ap.add_argument(f"--rev_{m}", default=None)
a = ap.parse_args()

script = a.analysis_script or str(Path(__file__).resolve().parent / "10_analyze_perm.py")
spec = importlib.util.spec_from_file_location("an10", script); an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)

form = pd.read_csv(a.form, dtype=str).fillna("")
if "messages_id" not in form.columns: sys.exit("review form has no messages_id column")
for c in COLS:
    if c not in form.columns: sys.exit(f"review form is missing column {c}")
    form[c] = form[c].str.strip().map(lambda x: NORM.get(x.lower(), x) if x else "")
done = form[COLS].apply(lambda r: all(x != "" for x in r), axis=1)
print(f"review rows: {len(form)} | fully rated: {int(done.sum())}")
if int(done.sum()) < len(form):
    print("WARNING: review is not complete; results below use only fully rated rows and are NOT the planned sample.")
form = form[done].copy()

idx = pd.read_parquet(a.index); idx["messages_id"] = idx["messages_id"].astype(str)
if "video_exists" in idx: idx = idx[idx["video_exists"]]
idx = idx.drop_duplicates("messages_id").reset_index(drop=True)
idx["n_opt"] = idx[[f"option_{l}" for l in an.L]].apply(lambda r: sum(1 for x in r if an.clean(x)), axis=1)
nopt = idx.set_index("messages_id")["n_opt"].to_dict()
pm = pd.read_csv(a.map, dtype={"file": str, "messages_id": str, "perm": str})
pmap = {(f, m): p for f, m, p in zip(pm["file"], pm["messages_id"], pm["perm"])}
long, _, problems = an.build_long(a, idx, nopt, pmap)
for p in problems: print("PROBLEM:", p)
long = long[long.condition.isin(["A", "C"])]
q = long.groupby(["model", "condition", "messages_id"])["correct"].mean().unstack("condition").reset_index()
q = q.dropna(subset=["A", "C"]); q["delta_C_minus_A"] = q["C"] - q["A"]
q["messages_id"] = q["messages_id"].astype(str)
d = q.merge(form[["messages_id"] + COLS], on="messages_id", how="inner")
print("review cases found in results:", d.messages_id.nunique(), "of", form.messages_id.nunique())

rows = []
def add(model, col, lev, sub):
    n = sub.messages_id.nunique()
    r = {"model": model, "rating": col, "level": lev, "n_cases": n}
    if n < a.min_n: r.update(acc_A_pct=np.nan, acc_C_pct=np.nan, C_minus_A_pp=np.nan, note=f"suppressed (<{a.min_n})")
    else: r.update(acc_A_pct=100*sub.A.mean(), acc_C_pct=100*sub.C.mean(), C_minus_A_pp=100*sub.delta_C_minus_A.mean(), note="")
    rows.append(r)
for model, g in d.groupby("model"):
    add(model, "ALL reviewed cases", "all", g)
    for c in COLS:
        for lev, sub in g.groupby(c): add(model, c, lev, sub)
    clean_ok = g[(g.question_clip_match == "Yes") & (g.reference_ok == "Yes")]
    add(model, "sensitivity: clip matches question AND reference ok", "only these", clean_ok)
    add(model, "sensitivity: finding visible = Yes", "only these", g[g.finding_visible == "Yes"])
t = pd.DataFrame(rows).round(1)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); t.to_csv(out / "review_linkage.csv", index=False)
# representativeness: reviewed cases vs all 622 (order-averaged accuracy)
allq = q.groupby("model")[["A", "C"]].mean().mul(100).round(1).reset_index().rename(columns={"A": "all_622_acc_A", "C": "all_622_acc_C"})
rev = d.groupby("model")[["A", "C"]].mean().mul(100).round(1).reset_index().rename(columns={"A": "reviewed_acc_A", "C": "reviewed_acc_C"})
rep = allq.merge(rev, on="model"); rep.to_csv(out / "reviewed_vs_all.csv", index=False)
print("\n== Reviewed cases vs all questions (order-averaged accuracy, %) =="); print(rep.to_string(index=False))
print("\n== Accuracy by your ratings (order-averaged, %; descriptive only) =="); print(t.to_string(index=False))
print(f"\nSaved review_linkage.csv and reviewed_vs_all.csv to {out} (aggregate only).")
