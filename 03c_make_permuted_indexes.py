"""Build one reordered question index per option ordering (runs on your laptop; no model needed).

Purpose: Dr. Ye asked for ALL orderings of the answer options for three/four-option questions
(24 for four options, 6 for the single three-option question), identical across conditions.
Two orderings are already done: the original order and the full reversal.

How an ordering is defined: perm = (p0, p1, p2, p3) means "the option shown at position A is the
ORIGINAL option number p0, at B the original option p1, ...". Original option numbers are 0=A,1=B,2=C,3=D.
  perm 0123 = original order      perm 3210 = full reversal (already run)
For each file the correct letter is remapped so that it still points to the same answer TEXT.

Usage (from echo_project):
  python 03c_make_permuted_indexes.py --index results/dataset_index.parquet --out_dir results/perm_indexes
  python 03c_make_permuted_indexes.py ... --check_reversed results/dataset_index_reversed.parquet
Outputs in out_dir: dataset_index_perm_<id>.parquet (one per NEW ordering), perm_manifest.csv, perm_option_map.csv
"""
import argparse, hashlib, itertools, sys
from pathlib import Path
import pandas as pd

L = ["A", "B", "C", "D"]

def clean(x):
    return "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip()

def n_opts(row):
    return sum(1 for l in L if clean(row.get(f"option_{l}")))

def permute_row(row, perm):
    """Return a copy of row with options shown in the order given by perm (tuple of original indices)."""
    new = row.copy()
    old_correct = L.index(row["correct_option"])
    for i, l in enumerate(L):
        new[f"option_{l}"] = row[f"option_{L[perm[i]]}"] if i < len(perm) else row[f"option_{l}"]
    new["correct_option"] = L[perm.index(old_correct)]
    return new

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="results/dataset_index.parquet")
    ap.add_argument("--out_dir", default="results/perm_indexes")
    ap.add_argument("--check_reversed", default=None, help="existing dataset_index_reversed.parquet to cross-check")
    a = ap.parse_args()

    df = pd.read_parquet(a.index)
    df = df[df["video_exists"]].sort_values("messages_id").reset_index(drop=True)
    df["n_opts_calc"] = df.apply(n_opts, axis=1)
    for _, r in df.iterrows():          # options must be contiguous from A
        k = r["n_opts_calc"]
        assert all(clean(r[f"option_{l}"]) for l in L[:k]) and not any(clean(r[f"option_{l}"]) for l in L[k:]), r["messages_id"]
    four = df[df["n_opts_calc"] == 4].copy()
    three = df[df["n_opts_calc"] == 3].copy()
    print(f"records: {len(df)} | 4-option: {len(four)} | 3-option: {len(three)} | 2-option (not permuted): {(df['n_opts_calc']==2).sum()}")

    perms4 = list(itertools.permutations(range(4)))          # 24
    perms3 = list(itertools.permutations(range(3)))          # 6
    done4 = {(0, 1, 2, 3), (3, 2, 1, 0)}
    done3 = {(0, 1, 2), (2, 1, 0)}
    new4 = [p for p in perms4 if p not in done4]             # 22
    new3 = [p for p in perms3 if p not in done3]             # 4
    # The few 3-option perms are attached to the first len(new3) four-option files, so they cost no extra model loads.
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    man, omap = [], []
    for k, p4 in enumerate(new4):
        pid4 = "".join(map(str, p4))
        parts = []
        for _, r in four.iterrows():
            nr = permute_row(r, p4); nr["perm_id"] = f"perm_{pid4}"; nr["orig_correct_option"] = r["correct_option"]
            parts.append(nr)
            omap.append({"file": f"dataset_index_perm_{pid4}.parquet", "messages_id": r["messages_id"], "perm": pid4,
                         "n_options": 4, **{f"shown_{L[i]}_is_original": L[p4[i]] for i in range(4)}})
        if k < len(new3):
            p3 = new3[k]; pid3 = "".join(map(str, p3))
            for _, r in three.iterrows():
                nr = permute_row(r, p3); nr["perm_id"] = f"perm_{pid3}"; nr["orig_correct_option"] = r["correct_option"]
                parts.append(nr)
                omap.append({"file": f"dataset_index_perm_{pid4}.parquet", "messages_id": r["messages_id"], "perm": pid3,
                             "n_options": 3, **{f"shown_{L[i]}_is_original": L[p3[i]] for i in range(3)}})
        o = pd.DataFrame(parts).drop(columns=["n_opts_calc"]).reset_index(drop=True)
        f = out / f"dataset_index_perm_{pid4}.parquet"
        o.to_parquet(f, index=False)
        man.append({"file": f.name, "perm_4opt": pid4, "perm_3opt": "".join(map(str, new3[k])) if k < len(new3) else "",
                    "n_records": len(o), "sha256": sha(f)})
    # verification of correct-answer text
    base = df.set_index("messages_id")
    bad = 0
    for m in man:
        o = pd.read_parquet(out / m["file"])
        for _, r in o.iterrows():
            b = base.loc[r["messages_id"]]
            if clean(r[f"option_{r['correct_option']}"]) != clean(b[f"option_{b['correct_option']}"]):
                bad += 1
            if sorted(clean(r[f"option_{l}"]) for l in L if clean(r[f"option_{l}"])) != sorted(clean(b[f"option_{l}"]) for l in L if clean(b[f"option_{l}"])):
                bad += 1
    print(f"verification: {bad} problems (must be 0)")
    pd.DataFrame(man).to_csv(out / "perm_manifest.csv", index=False)
    pd.DataFrame(omap).to_csv(out / "perm_option_map.csv", index=False)
    print(f"wrote {len(man)} index files to {out}  (22 four-option orderings; 4 three-option orderings ride along in the first 4 files)")

    if a.check_reversed:
        rv = pd.read_parquet(a.check_reversed).set_index("messages_id")
        mism = 0
        for _, r in df[df["n_opts_calc"] >= 3].iterrows():
            k = r["n_opts_calc"]; p = tuple(range(k - 1, -1, -1))
            nr = permute_row(r, p)
            x = rv.loc[r["messages_id"]]
            if any(clean(nr[f"option_{l}"]) != clean(x[f"option_{l}"]) for l in L) or nr["correct_option"] != x["correct_option"]:
                mism += 1
        print(f"cross-check vs existing reversed index: {mism} mismatches (0 means my reversal = your earlier reversal)")
    if bad:
        sys.exit(1)

if __name__ == "__main__":
    main()