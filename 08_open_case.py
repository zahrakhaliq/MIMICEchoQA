"""Open the frames folder of one review case and show its question/options (laptop only).
  python 08_open_case.py 1            -> case 1 (= Excel row 2)
  python 08_open_case.py 1 --reveal   -> also show the reference answer (do this AFTER judging the clip)
Model predictions are never printed by this script (keep the review blind; also hide the pred_* columns in Excel).
"""
import argparse, os, sys
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("case", type=int, help="case number 1..N (Excel row = case + 1)")
p.add_argument("--form", default="review_form.csv")
p.add_argument("--frames", default="frames")
p.add_argument("--reveal", action="store_true")
a = p.parse_args()

df = pd.read_csv(a.form, dtype=str).fillna("")
low = {c.lower(): c for c in df.columns}
def col(*names):
    for n in names:
        if n in low: return low[n]
    return None
need = {"messages_id": col("messages_id"), "question": col("question")}
miss = [k for k, v in need.items() if v is None]
if miss:
    print("Columns in your file:", list(df.columns)); sys.exit(f"Missing required column(s): {miss}")
if not 1 <= a.case <= len(df):
    sys.exit(f"Case must be between 1 and {len(df)}")
r = df.iloc[a.case - 1]
g = lambda *n: (r[col(*n)] if col(*n) else "")
print(f"=== Case {a.case} of {len(df)} (Excel row {a.case + 1}) ===")
print(f"Structure/category: {g('structure','category')} | View: {g('view')} | Options: {g('n_options')}")
print(f"\nQuestion: {r[need['question']]}\n")
for L in "ABCD":
    c = col(f"option_{L.lower()}")
    if c and r[c].strip(): print(f"  {L}. {r[c]}")
if a.reveal:
    print(f"\nReference answer: {g('correct_option','correct_answer')}")
folder = os.path.abspath(os.path.join(a.frames, r[need["messages_id"]]))
if not os.path.isdir(folder):
    sys.exit(f"\nFrames folder not found: {folder}")
print(f"\nFrames folder: {len(os.listdir(folder))} files")
try:
    os.startfile(folder)
except AttributeError:
    print("(not Windows; folder not opened)", folder)
