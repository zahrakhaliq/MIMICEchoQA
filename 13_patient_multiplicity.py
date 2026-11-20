"""Aggregate-only counts for Table 1 (safe to share: no patient IDs are printed or saved).
Run from echo_project:  python 13_patient_multiplicity.py --index results/dataset_index.parquet
"""
import argparse, collections
import pandas as pd
L = ["A", "B", "C", "D"]
ap = argparse.ArgumentParser()
ap.add_argument("--index", default="results/dataset_index.parquet")
a = ap.parse_args()
df = pd.read_parquet(a.index)
if "video_exists" in df.columns:
    df = df[df["video_exists"]]
pcol = next((c for c in ["subject_id", "patient_id", "subject", "patient"] if c in df.columns), None)
if pcol is None:
    raise SystemExit("No patient column found. Columns: " + ", ".join(df.columns))
def n_opts(r):
    return sum(1 for l in L if str(r.get(f"option_{l}") or "").strip() not in ("", "nan", "None"))
df["k"] = df.apply(n_opts, axis=1)
df["qtype"] = df["k"].map({2: "2-option", 3: "3-option", 4: "4-option"})
print(f"records: {len(df)} | unique patients: {df[pcol].nunique()}")
rpp = df.groupby(pcol).size()
print("\nRecords per patient (number of patients):")
for k, v in sorted(collections.Counter(rpp).items()):
    print(f"  {k} record(s): {v} patients")
print(f"  patients with more than one record: {(rpp > 1).sum()}; extra records beyond one per patient: {(rpp - 1).sum()}")
print("\nPatients contributing to each question type (columns of Table 1):")
for t in ["2-option", "3-option", "4-option"]:
    print(f"  {t}: {df[df.qtype == t][pcol].nunique()} patients")
tp = df.groupby(pcol)["qtype"].nunique()
print(f"  sum of the three counts = {sum(df[df.qtype == t][pcol].nunique() for t in ['2-option','3-option','4-option'])}")
print(f"  patients with questions of more than one type: {(tp > 1).sum()}")
combo = df.groupby(pcol)["qtype"].apply(lambda s: " + ".join(sorted(set(s))))
print("\nPatients by combination of question types:")
for k, v in combo.value_counts().items():
    print(f"  {k}: {v}")
