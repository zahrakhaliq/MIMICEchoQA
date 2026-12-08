"""Frame-shuffling control within recurring question templates (Dr. Ye). Runs on YOUR laptop; writes AGGREGATE numbers only. No new model runs.
For a recurring question (same wording and options in >= K other patients), every patient in the template receives the identical prompt, so
'patient i's question with patient j's eight frames' is exactly patient j's existing eight-frame input. For question i, in each answer-option order,
we take every other patient j in the template whose DISPLAYED option sequence is identical, and score j's answer against i's reference answer.
Reported: i's own eight-frame accuracy, the donor-shuffled accuracy (mean over all donors and orders), their difference, and text-only (A) for reference.
Own and shuffled values are computed over the same question-order pairs.

Usage (echo_project folder; same arguments as 18_majority_split.py):
  python 19_donor_shuffle.py --index results\\dataset_index.parquet --map results\\perm_indexes\\perm_option_map.csv --pred_dir predictions --perm_dir perm_runs --orig_qwen predictions\\predictions_qwen.csv --rev_qwen predictions\\predictions_qwen_reversed_withD.csv --out_dir donor_shuffle
"""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
here = Path(__file__).resolve().parent
def load(name, f):
    s = importlib.util.spec_from_file_location(name, str(here / f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
M = load("m10", "10_analyze_perm.py"); C16 = load("c16", "16_answer_content_analysis.py")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--map", required=True)
    ap.add_argument("--pred_dir", default="predictions"); ap.add_argument("--perm_dir", default=".")
    for m in ["qwen", "llava"]: ap.add_argument(f"--orig_{m}", default=None); ap.add_argument(f"--rev_{m}", default=None)
    ap.add_argument("--min_other", type=int, default=5); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261102); ap.add_argument("--out_dir", default="donor_shuffle")
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(a.index); idx["messages_id"] = idx["messages_id"].astype(str)
    if "video_exists" in idx: idx = idx[idx["video_exists"]]
    idx = idx.drop_duplicates("messages_id").reset_index(drop=True)
    pcol = next((c for c in M.PAT_CANDIDATES if c in idx.columns), None)
    if pcol is None: sys.exit("no patient column")
    idx = C16.prep(idx); nopt = idx.set_index("messages_id")["n_opt"].to_dict()
    codes, names = pd.factorize(idx[pcol]); P = len(names); pat_of = dict(zip(idx.messages_id, codes))
    pm = pd.read_csv(a.map, dtype={"file": str, "messages_id": str, "perm": str}); pmap = {(f, m): p for f, m, p in zip(pm["file"], pm["messages_id"], pm["perm"])}
    long, counts, problems = M.build_long(a, idx, nopt, pmap)
    for p in problems: print("PROBLEM:", p)
    long = long[long.condition.isin(["A", "C"])].copy()
    bidx = np.random.default_rng(a.seed).integers(0, P, size=(a.boot, P))
    opts = {r.messages_id: [r[f"opt_{l}"] for l in "ABCD"[:r.n_opt]] for _, r in idx.iterrows()}
    ctext = dict(zip(idx.messages_id, idx.correct_text))
    idx["pat"] = idx.messages_id.map(pat_of); K = a.min_other
    tmpl = {}   # messages_id -> list of other-patient messages_id in the same template, only if >= K other patients
    for key, ii in idx.groupby(["qnorm", "optset"]).indices.items():
        sub = idx.iloc[ii]
        for i in ii:
            oth = sub[sub.pat != idx.iloc[i].pat]
            if len(oth) >= K: tmpl[idx.iloc[i].messages_id] = list(oth.messages_id)
    print("recurring questions:", len(tmpl))
    f = lambda t: f"{t[0]:.1f} ({t[1]:.1f} to {t[2]:.1f})"
    rows = []
    for model in ["qwen", "llava"]:
        L = long[long.model == model]
        # (cond, mid, perm) -> predicted answer text (or None if not parsed)
        pred = {}
        for cond in ("A", "C"):
            d = L[L.condition == cond]
            for mid, perm, po, ok in zip(d.messages_id, d.perm, d.pred_orig, d.parse_ok):
                pred[(cond, mid, perm)] = opts[mid][po] if ok and 0 <= po < len(opts[mid]) else None
        permsof = {}
        for (c, m, p) in pred: permsof.setdefault((c, m), set()).add(p)
        res = {}
        for cond in ("A", "C"):
            own, shuf, ids = [], [], []
            for mid, donors in tmpl.items():
                vo, vs = [], []
                for perm in sorted(permsof.get((cond, mid), ())):
                    disp = tuple(opts[mid][int(c)] for c in perm)
                    dv = [pred[(cond, j, perm)] for j in donors if (cond, j, perm) in pred and tuple(opts[j][int(c)] for c in perm) == disp]
                    if not dv: continue
                    own_t = pred[(cond, mid, perm)]
                    vo.append(float(own_t == ctext[mid])); vs.append(float(np.mean([t == ctext[mid] for t in dv])))
                if vo: ids.append(mid); own.append(np.mean(vo)); shuf.append(np.mean(vs))
            res[cond] = (ids, np.array(own), np.array(shuf))
        ids, own, shuf = res["C"]
        for sname, kopt in (("all recurring", None), ("4-option only", 4)):
            msk = np.array([kopt is None or nopt[m] == kopt for m in ids]); sel = [m for m, k in zip(ids, msk) if k]
            if len(sel) < 10: continue
            pats = np.array([pat_of[m] for m in sel]); o = own[msk]; s = shuf[msk]
            aid, aown, _ = res["A"]; am = {m: v for m, v in zip(aid, aown)}
            a_ = np.array([am[m] for m in sel if m in am]); apat = np.array([pat_of[m] for m in sel if m in am])
            rows.append({"stratum": sname, "model": model, "n_questions": len(sel),
                         "C_own_frames": f(M.ci_acc(o, pats, P, bidx)), "C_other_patients_frames": f(M.ci_acc(s, pats, P, bidx)),
                         "own_minus_other": f(M.ci_acc(o - s, pats, P, bidx)), "A_text_only": f(M.ci_acc(a_, apat, P, bidx)) if len(a_) else ""})
    t = pd.DataFrame(rows); t.to_csv(out / "donor_shuffle.csv", index=False); print(t.to_string(index=False)); print("Saved to", out)

if __name__ == "__main__": main()