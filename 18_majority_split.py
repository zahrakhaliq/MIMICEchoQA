"""Majority-matches vs majority-differs analysis (Dr. Ye comment). Runs on YOUR laptop, writes AGGREGATE numbers only.
Recurring questions = same wording and same option set in >= K OTHER patients (K=5, as in 16_answer_content_analysis.py).
'matches' = the most frequent correct answer among the other patients equals this question's reference answer.
'differs' = it does not (ties for the most frequent answer are excluded and counted).
Reports order-averaged accuracy in A (text only) and C (eight frames), and C minus A, per group, with patient-clustered 95% CIs,
plus the difference in C minus A between 'differs' and 'matches'.

Usage (from the echo_project folder, same arguments as 17_extra_analyses.py):
  python 18_majority_split.py --index results\\dataset_index.parquet --map results\\perm_indexes\\perm_option_map.csv --pred_dir predictions --perm_dir perm_runs --orig_qwen predictions\\predictions_qwen.csv --rev_qwen predictions\\predictions_qwen_reversed_withD.csv --out_dir majority_split
(add --orig_llava / --rev_llava if automatic detection fails). Needs 10_analyze_perm.py and 16_answer_content_analysis.py in the same folder.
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
    ap.add_argument("--seed", type=int, default=20261102); ap.add_argument("--out_dir", default="majority_split")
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
    qa = {(m, c): M.q_acc(long, m, c) for m in ["qwen", "llava"] for c in ["A", "C"]}
    bidx = np.random.default_rng(a.seed).integers(0, P, size=(a.boot, P))
    # majority among OTHER patients
    idx["pat"] = idx.messages_id.map(pat_of); K = a.min_other
    base = {}
    for key, ii in idx.groupby(["qnorm", "optset"]).indices.items():
        if len(ii) < K + 1: continue
        sub = idx.iloc[ii]
        for i in ii:
            oth = sub[sub.pat != idx.iloc[i].pat]
            if len(oth) < K: continue
            vc = oth.correct_text.value_counts(); top = vc[vc == vc.max()].index
            truth = idx.iloc[i].correct_text
            base[idx.iloc[i].messages_id] = "tie" if len(top) > 1 else ("matches" if truth in top else "differs")
    g = pd.Series(base); rep = []
    def say(*x):
        s = " ".join(str(i) for i in x); print(s); rep.append(s)
    say("recurring questions:", len(g), "| matches", int((g == "matches").sum()), "| differs", int((g == "differs").sum()), "| tie (excluded)", int((g == "tie").sum()))
    for k in (2, 3, 4): say(f"  {k}-option: matches", sum(1 for m, v in g.items() if v == "matches" and nopt[m] == k), "| differs", sum(1 for m, v in g.items() if v == "differs" and nopt[m] == k))
    def boot_diff(d, pats, mask):   # (mean d in group False) - (mean d in group True), patient-clustered
        S1 = np.bincount(pats[mask], weights=d[mask], minlength=P); N1 = np.bincount(pats[mask], minlength=P).astype(float)
        S0 = np.bincount(pats[~mask], weights=d[~mask], minlength=P); N0 = np.bincount(pats[~mask], minlength=P).astype(float)
        pt = S0.sum() / N0.sum() - S1.sum() / N1.sum()
        n1, n0 = N1[bidx].sum(1), N0[bidx].sum(1); ok = (n1 > 0) & (n0 > 0)
        bs = S0[bidx].sum(1)[ok] / n0[ok] - S1[bidx].sum(1)[ok] / n1[ok]
        return 100 * pt, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
    f = lambda t: f"{t[0]:.1f} ({t[1]:.1f} to {t[2]:.1f})"
    rows = []
    for sname, kopt in [("all recurring", None), ("4-option only", 4)]:
        ids = [m for m, v in g.items() if v != "tie" and (kopt is None or nopt[m] == kopt)]
        pats = np.array([pat_of[m] for m in ids]); match = np.array([g[m] == "matches" for m in ids])
        for model in ["qwen", "llava"]:
            A = qa[(model, "A")].reindex(ids).acc.values; Cc = qa[(model, "C")].reindex(ids).acc.values; D = Cc - A
            for gname, msk in [("matches", match), ("differs", ~match)]:
                if msk.sum() < 5: continue
                rows.append({"stratum": sname, "model": model, "group": gname, "n_questions": int(msk.sum()),
                             "A_text_only": f(M.ci_acc(A[msk], pats[msk], P, bidx)), "C_eight_frames": f(M.ci_acc(Cc[msk], pats[msk], P, bidx)),
                             "C_minus_A": f(M.ci_acc(D[msk], pats[msk], P, bidx))})
            if match.sum() >= 5 and (~match).sum() >= 5:
                rows.append({"stratum": sname, "model": model, "group": "differs minus matches (C minus A)", "n_questions": len(ids),
                             "A_text_only": "", "C_eight_frames": "", "C_minus_A": f(boot_diff(D, pats, match))})
    t = pd.DataFrame(rows); t.to_csv(out / "majority_split.csv", index=False); say(t.to_string(index=False))
    (out / "majority_split_report.txt").write_text("\n".join(rep), encoding="utf-8"); print("Saved to", out)

if __name__ == "__main__": main()
