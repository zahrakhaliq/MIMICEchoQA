"""
03a_make_mismatch_pairs.py  --  Step 6 helper (Condition D, mismatched frames)

Rule: for each record, select a DIFFERENT patient's clip. Preference order (prespecified, no use of
answers or predictions):
  1. exact_view             same annotated view
  2. same_group_same_mode   same view group (e.g. PLAX, A4C, subcostal) AND same imaging mode (Doppler vs 2D)
  3. same_group             same view group, other imaging mode
  4. view_family            same family (apical, parasternal, subcostal, suprasternal)
Fixed random seed; all unmatched cases are documented. Question, options and reference label stay with
the original record.

Run on your laptop (needs only results/dataset_index.parquet):
  python 03a_make_mismatch_pairs.py --index results/dataset_index.parquet --out_dir results --seed 20261012

Outputs:
  mismatch_pairs.csv        messages_id, donor_messages_id, match_level, view, donor_view, view_family, view_group
  mismatch_unmatched.csv    records with no eligible donor (should be empty)
  mismatch_summary.txt      counts, so the Methods can state exactly what was done
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Keywords checked in order on the lower-cased view string. First match defines the family.
VIEW_FAMILIES = [
    ("subcostal", ["subcostal", "subxiphoid", "sc4c", "sc_4c", "ivc"]),
    ("suprasternal", ["suprasternal", "ssn"]),
    ("apical", ["apical", "a4c", "a2c", "a3c", "a5c", "4ch", "2ch", "3ch", "5ch", "four chamber",
                "two chamber", "three chamber", "five chamber", "4-chamber", "2-chamber"]),
    ("parasternal", ["parasternal", "plax", "psax", "lax", "sax", "long axis", "short axis"]),
]

# Finer groups, used only when no other-patient clip has the exact same view.
VIEW_GROUPS = [
    ("subcostal", ["subcostal", "subxiphoid", "sc4c", "sc_4c", "ivc"]),
    ("suprasternal", ["suprasternal", "ssn"]),
    ("a2c", ["a2c", "2ch", "two chamber", "2-chamber"]),
    ("a3c", ["a3c", "3ch", "three chamber"]),
    ("a4c", ["a4c", "4ch", "four chamber", "4-chamber"]),
    ("a5c", ["a5c", "5ch", "five chamber"]),
    ("plax", ["plax", "parasternal long", "long axis"]),
    ("psax", ["psax", "parasternal short", "short axis"]),
]


def view_family(v):
    s = str(v).lower()
    for fam, keys in VIEW_FAMILIES:
        if any(k in s for k in keys):
            return fam
    return "other"


def view_group(v, family):
    s = str(v).lower()
    for grp, keys in VIEW_GROUPS:
        if any(k in s for k in keys):
            return grp
    return family


def is_doppler(v):
    return str(v).lower().startswith("doppler")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="results/dataset_index.parquet")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--seed", type=int, default=20261012)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.index)
    df = df[df["video_exists"]].sort_values("messages_id").reset_index(drop=True)   # fixed order
    if "view" not in df.columns:
        raise SystemExit("No 'view' column in the index; cannot match views.")
    df["view_family"] = df["view"].apply(view_family)
    df["view_group"] = [view_group(v, f) for v, f in zip(df["view"], df["view_family"])]
    df["doppler"] = df["view"].apply(is_doppler)

    print("View values (exact), family, group, Doppler:")
    print(df.groupby(["view", "view_family", "view_group", "doppler"]).size().to_string())

    rng = np.random.default_rng(args.seed)
    rows, unmatched = [], []
    for _, r in df.iterrows():
        other = df[df["patient_id"] != r["patient_id"]]            # different patient (never the same person)
        tiers = [
            ("exact_view", other[other["view"] == r["view"]]),
            ("same_group_same_mode", other[(other["view_group"] == r["view_group"])
                                           & (other["doppler"] == r["doppler"])]),
            ("same_group", other[other["view_group"] == r["view_group"]]),
            ("view_family", other[other["view_family"] == r["view_family"]]),
        ]
        pool, level = None, "none"
        for name, cand in tiers:
            if len(cand):
                pool, level = cand, name
                break
        if pool is None:
            unmatched.append({"messages_id": r["messages_id"], "view": r["view"],
                              "reason": "no other-patient clip in same view, group or family"})
            rows.append({"messages_id": r["messages_id"], "donor_messages_id": "", "match_level": "none",
                         "view": r["view"], "donor_view": "", "view_family": r["view_family"],
                         "view_group": r["view_group"]})
            continue
        d = pool.iloc[int(rng.integers(len(pool)))]
        rows.append({"messages_id": r["messages_id"], "donor_messages_id": d["messages_id"],
                     "match_level": level, "view": r["view"], "donor_view": d["view"],
                     "view_family": r["view_family"], "view_group": r["view_group"]})

    pairs = pd.DataFrame(rows)
    pairs.to_csv(out_dir / "mismatch_pairs.csv", index=False)
    pd.DataFrame(unmatched, columns=["messages_id", "view", "reason"]).to_csv(
        out_dir / "mismatch_unmatched.csv", index=False)

    # sanity checks
    ok = pairs[pairs["donor_messages_id"] != ""]
    pid = dict(zip(df["messages_id"], df["patient_id"]))
    same_patient = sum(pid[a] == pid[b] for a, b in zip(ok["messages_id"], ok["donor_messages_id"]))
    lines = [f"seed: {args.seed}",
             f"records: {len(pairs)}",
             f"exact_view matches: {(pairs['match_level'] == 'exact_view').sum()}",
             f"same_group_same_mode matches: {(pairs['match_level'] == 'same_group_same_mode').sum()}",
             f"same_group matches: {(pairs['match_level'] == 'same_group').sum()}",
             f"view_family matches: {(pairs['match_level'] == 'view_family').sum()}",
             f"unmatched: {(pairs['match_level'] == 'none').sum()}",
             f"pairs where donor is the same patient (must be 0): {same_patient}",
             f"distinct donors used: {ok['donor_messages_id'].nunique()}"]
    (out_dir / "mismatch_summary.txt").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))
    print("Saved mismatch_pairs.csv, mismatch_unmatched.csv, mismatch_summary.txt")


if __name__ == "__main__":
    main()