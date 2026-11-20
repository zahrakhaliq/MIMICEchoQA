"""
01_prepare_data.py  --  Step 1 of the MIMICEchoQA analysis plan
Builds and validates the study index.

Outputs (written to --out_dir):
  dataset_index.parquet          model-safe fields + resolved video path + label
  restricted_fields.parquet      report / exact_sentence / answer (NEVER give to a model)
  missing_video_log.csv          records whose video file could not be found
  dataset_summary.csv            counts by structure and view
  validation_report.txt          all checks in one place

Example (PowerShell, from your project folder):
  python 01_prepare_data.py ^
      --json "C:\\path\\to\\MIMICEchoQA\\MIMICEchoQA.json" ^
      --video_root "C:\\path\\to\\folder\\that\\contains\\mimic-iv-echo" ^
      --out_dir results
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

OPTION_COLS = ["option_A", "option_B", "option_C", "option_D"]
RESTRICTED = ["report", "exact_sentence", "answer"]   # never passed to a model
REQUIRED = ["messages_id", "videos", "question", "correct_option"] + OPTION_COLS

report_lines = []


def log(msg=""):
    print(msg)
    report_lines.append(str(msg))


def patient_id(path_str):
    """Extract subject id like p13265185 from the video path (for duplicate checks)."""
    m = re.search(r"(p\d{8})", str(path_str))
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Path to MIMICEchoQA.json")
    ap.add_argument("--video_root", required=True,
                    help="Folder that contains the 'mimic-iv-echo' folder (videos)")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    json_path = Path(args.json)
    video_root = Path(args.video_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- load ----------
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    df = pd.DataFrame(records)
    log(f"Loaded {len(df)} records from {json_path.name}")
    log(f"Columns found: {list(df.columns)}")

    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        log(f"ERROR: required columns missing: {missing_cols}")
        raise SystemExit(1)

    # ---------- videos: exactly one per record ----------
    n_videos = df["videos"].apply(lambda v: len(v) if isinstance(v, list) else -1)
    bad_len = df[n_videos != 1]
    log(f"Records with exactly one video: {(n_videos == 1).sum()} / {len(df)}")
    if len(bad_len):
        log(f"WARNING: {len(bad_len)} records do not have exactly one video "
            f"(ids: {bad_len['messages_id'].tolist()[:10]} ...)")
    df["video_rel"] = df["videos"].apply(lambda v: v[0] if isinstance(v, list) and v else None)

    # ---------- resolve video files ----------
    # 1) try root / relative path; 2) fall back to matching by file name.
    log("Indexing .mp4 files under video_root (can take a moment)...")
    by_name = {}
    for p in video_root.rglob("*.mp4"):
        by_name.setdefault(p.name, []).append(p)
    log(f"Found {sum(len(v) for v in by_name.values())} .mp4 files under {video_root}")

    def resolve(rel):
        if not isinstance(rel, str) or not rel:
            return None
        direct = video_root / rel
        if direct.exists():
            return str(direct)
        # common layout: JSON path starts with 'mimic-iv-echo/' but that folder is absent
        parts = Path(rel).parts
        if parts and parts[0] == "mimic-iv-echo":
            alt = video_root.joinpath(*parts[1:])
            if alt.exists():
                return str(alt)
        cands = by_name.get(Path(rel).name, [])
        # prefer a candidate whose path ends with the same subject/study folders
        tail = Path(rel).parts[-3:]
        for c in cands:
            if c.parts[-3:] == tail:
                return str(c)
        return str(cands[0]) if len(cands) == 1 else None

    df["video_path"] = df["video_rel"].apply(resolve)
    df["video_exists"] = df["video_path"].apply(lambda p: isinstance(p, str) and Path(p).exists())

    # ---------- validation checks ----------
    log("\n--- VALIDATION ---")
    log(f"Unique messages_id: {df['messages_id'].nunique()} / {len(df)}")
    dup_ids = df[df["messages_id"].duplicated(keep=False)]
    log(f"Duplicated messages_id rows: {len(dup_ids)}")

    valid_label = df["correct_option"].isin(list("ABCD"))
    log(f"correct_option in {{A,B,C,D}}: {valid_label.sum()} / {len(df)}")

    has_opt = df[OPTION_COLS].apply(lambda col: col.fillna("").astype(str).str.strip().ne(""))
    df["n_options"] = has_opt.sum(axis=1)
    log(f"All four options present: {(df['n_options'] == 4).sum()} / {len(df)}")
    log(f"Number-of-options distribution: {df['n_options'].value_counts().sort_index().to_dict()}")
    few = df[df["n_options"] < 4]
    for _, r in few.head(5).iterrows():
        log(f"  e.g. fewer than 4 options -> Q: {r['question']} | options: {[r[c] for c in OPTION_COLS]}")

    df["patient_id"] = df["video_rel"].apply(patient_id)
    log(f"Unique patients: {df['patient_id'].nunique()} / {len(df)}")
    pc = df["patient_id"].value_counts()
    repeated = pc[pc > 1]
    log(f"Patients appearing more than once: {len(repeated)} (max records per patient: {int(pc.max())})")
    if len(repeated):
        df[df["patient_id"].isin(repeated.index)][["messages_id", "patient_id", "video_rel"]] \
            .sort_values("patient_id").to_csv(out_dir / "repeated_patients.csv", index=False)
        log("Saved repeated_patients.csv")
    log(f"Unique video paths: {df['video_rel'].nunique()} / {len(df)}")

    log(f"Video files found on disk: {df['video_exists'].sum()} / {len(df)}")

    # ---------- missing-video log ----------
    missing = df[~df["video_exists"]][["messages_id", "video_rel"]].copy()
    missing["reason"] = "video file not found under video_root"
    missing.to_csv(out_dir / "missing_video_log.csv", index=False)
    log(f"Missing videos logged: {len(missing)} (see missing_video_log.csv)")

    # ---------- save model-safe index ----------
    keep = ["messages_id", "study", "view", "structure", "question"] + OPTION_COLS + \
           ["correct_option", "n_options", "video_rel", "video_path", "video_exists", "patient_id"]
    keep = [c for c in keep if c in df.columns]      # 'study'/'view'/'structure' may be absent
    absent = [c for c in ["study", "view", "structure"] if c not in df.columns]
    if absent:
        log(f"NOTE: these optional columns were not in the JSON: {absent}")
    df[keep].to_parquet(out_dir / "dataset_index.parquet", index=False)

    # ---------- restricted fields (separate file) ----------
    restricted_cols = ["messages_id"] + [c for c in RESTRICTED if c in df.columns]
    df[restricted_cols].to_parquet(out_dir / "restricted_fields.parquet", index=False)
    log(f"\nSaved dataset_index.parquet ({len(keep)} columns, model-safe)")
    log(f"Saved restricted_fields.parquet (columns: {restricted_cols[1:]}) -- keep away from models")

    # ---------- summary ----------
    rows = [("total_records", "", len(df)),
            ("videos_found", "", int(df["video_exists"].sum())),
            ("videos_missing", "", int((~df["video_exists"]).sum()))]
    for col in ["structure", "view"]:
        if col in df.columns:
            for k, v in df[col].value_counts(dropna=False).items():
                rows.append((col, k, int(v)))
    pd.DataFrame(rows, columns=["item", "value", "count"]).to_csv(
        out_dir / "dataset_summary.csv", index=False)

    (out_dir / "validation_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    log("\nDone. Check validation_report.txt")


if __name__ == "__main__":
    main()
