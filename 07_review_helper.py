"""Manual review helper for the 70-case sample. Runs ONLY on your laptop.
  python 07_review_helper.py init      --sample results/review_sample_qwen.csv
  python 07_review_helper.py summarize --form  review_form.csv
'init' adds empty review columns (writes review_form.csv; the original is untouched).
'summarize' prints AGGREGATE counts only (safe to share); it never prints questions/answers.
"""
import argparse, sys
import pandas as pd

COLS = {
    "finding_visible":     ["Yes", "Maybe", "No"],
    "frame_quality":       ["Good", "OK", "Poor"],
    "coverage":            ["Yes", "Partial", "No"],
    "question_clip_match": ["Yes", "No"],
    "reference_ok":        ["Yes", "Doubt", "No"],
}
NORM = {"y": "Yes", "yes": "Yes", "m": "Maybe", "maybe": "Maybe", "n": "No", "no": "No",
        "g": "Good", "good": "Good", "ok": "OK", "o": "OK", "p": "Poor", "poor": "Poor",
        "partial": "Partial", "a": "Partial", "d": "Doubt", "doubt": "Doubt"}

def init(a):
    df = pd.read_csv(a.sample)
    for c in list(COLS) + ["notes"]:
        if c not in df.columns:
            df[c] = ""
    df.to_csv(a.out, index=False)
    print(f"Wrote {a.out} with {len(df)} rows. Fill these columns: {', '.join(list(COLS)+['notes'])}")
    print("Allowed values:", {k: v for k, v in COLS.items()})
    print("Do NOT look at the model prediction first; look at clip + question, then the reference.")

def summarize(a):
    df = pd.read_csv(a.form, dtype=str).fillna("")
    n = len(df)
    done = df[list(COLS)].apply(lambda r: all(x.strip() for x in r), axis=1)
    print(f"Rows: {n} | fully rated: {int(done.sum())} | incomplete: {n-int(done.sum())}")
    bad = False
    for c, allowed in COLS.items():
        s = df[c].str.strip().map(lambda x: NORM.get(x.lower(), x) if x else "")
        bad_vals = sorted(set(s[(s != "") & (~s.isin(allowed))]))
        if bad_vals:
            bad = True
            print(f"WARNING {c}: unrecognised values {bad_vals}")
        cnt = s[s != ""].value_counts()
        print(f"\n{c} (n rated={int(cnt.sum())})")
        for v in allowed:
            k = int(cnt.get(v, 0)); print(f"  {v:8s} {k:3d}  ({100*k/max(int(cnt.sum()),1):.0f}%)")
    print("\nnotes written:", int((df.get("notes", "").astype(str).str.strip() != "").sum()) if "notes" in df else 0)
    if bad: sys.exit("Fix the unrecognised values and rerun.")

p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
i = sp.add_parser("init"); i.add_argument("--sample", default="results/review_sample_qwen.csv"); i.add_argument("--out", default="review_form.csv")
s = sp.add_parser("summarize"); s.add_argument("--form", default="review_form.csv")
a = p.parse_args(); {"init": init, "summarize": summarize}[a.cmd](a)
