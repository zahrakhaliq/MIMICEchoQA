"""Answer-content analyses requested in reviewer comment (runs on your laptop; prints and saves AGGREGATE numbers only).

Part 2  correct-answer text by question type (number of options) and ORIGINAL position (cells < 5 pooled).
Part 3  majority-answer-content baseline: for questions with the same wording and the same option set in >= K OTHER
        patients, predict the most frequent correct answer text among those other patients; compare with text-only
        (A) and eight-frame (C) accuracy of each model on the same questions.
Part 4  ordinal items (all options are severity words): accuracy in the ascending and descending severity order versus
        the mean over all orders, on the same items, for conditions A and C.

Usage (same folders as 10_analyze_perm.py; run from the folder that holds perm_qwen and perm_llava):
  python ..\\16_answer_content_analysis.py --index ..\\results\\dataset_index.parquet --map ..\\results\\perm_indexes\\perm_option_map.csv --pred_dir ..\\predictions --perm_dir . --analysis_script ..\\10_analyze_perm.py --out_dir content_analysis
Nothing record-level is written to --out_dir. The file unmatched_tokens_LOCAL_ONLY.csv contains option words: do not share it.
"""
import argparse, importlib.util, re, sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

L = ["A", "B", "C", "D"]
MIN_CELL = 5

# severity vocabulary (rank, ascending). Extend it with the words listed in unmatched_tokens_LOCAL_ONLY.csv if needed.
SEV = {"none": 0, "normal": 0, "absent": 0, "trace": 1, "trivial": 1, "mild": 2, "mild to moderate": 3, "mild-moderate": 3,
       "mild/moderate": 3, "mild-to-moderate": 3, "moderate": 4, "moderate to severe": 5, "moderate-severe": 5,
       "moderate/severe": 5, "moderate-to-severe": 5, "severe": 6, "very severe": 7}


def clean(x):
    return "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip()


def norm(x):
    return re.sub(r"\s+", " ", clean(x).lower()).strip(" .")


def load_module(path):
    spec = importlib.util.spec_from_file_location("perm10", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def supp(n):
    return "<%d" % MIN_CELL if 0 < n < MIN_CELL else str(n)


def prep(idx):
    idx = idx.copy()
    for l in L: idx[f"opt_{l}"] = idx[f"option_{l}"].map(norm)
    idx["n_opt"] = idx[[f"opt_{l}" for l in L]].apply(lambda r: sum(1 for x in r if x), axis=1)
    idx["correct_text"] = [r[f"opt_{r['correct_option']}"] for _, r in idx.iterrows()]
    idx["correct_pos"] = idx["correct_option"].map(clean).str.upper()
    idx["qnorm"] = idx["question"].map(norm)
    idx["optset"] = idx.apply(lambda r: "|".join(sorted(r[f"opt_{l}"] for l in L[:r["n_opt"]])), axis=1)
    return idx


# ------------------------------------------------------------ part 2
def part2(idx, say, out):
    rows = []
    for k, name in [(2, "2-option"), (3, "3-option"), (4, "4-option")]:
        d = idx[idx.n_opt == k]
        if d.empty: continue
        tot = d.groupby("correct_text").size()
        common = set(tot[tot >= MIN_CELL].index)
        d = d.assign(txt=np.where(d.correct_text.isin(common), d.correct_text, "other (answer text with fewer than %d questions)" % MIN_CELL))
        ct = pd.crosstab(d.txt, d.correct_pos).reindex(columns=L[:k], fill_value=0)
        ct["Total"] = ct.sum(axis=1)
        for t, r in ct.iterrows():
            rows.append({"question_type": name, "correct_answer_text": t, **{f"pos_{l}": supp(int(r[l])) for l in L[:k]}, "total": int(r["Total"])})
        rows.append({"question_type": name, "correct_answer_text": "ALL", **{f"pos_{l}": int((d.correct_pos == l).sum()) for l in L[:k]}, "total": len(d)})
    t = pd.DataFrame(rows)[["question_type", "correct_answer_text", "pos_A", "pos_B", "pos_C", "pos_D", "total"]].fillna("")
    t.to_csv(out / "correct_text_by_position.csv", index=False)
    say("\n== PART 2: correct answer text by question type and ORIGINAL position (cells < %d shown as <%d) ==" % (MIN_CELL, MIN_CELL))
    say(t.to_string(index=False))


# ------------------------------------------------------------ part 3
def part3(idx, qa, pat_of, P, bidx, ci_acc, say, out, K):
    idx = idx.copy(); idx["pat"] = idx.messages_id.map(pat_of)
    grp = idx.groupby(["qnorm", "optset"]).indices
    base = {}; gsize = {}
    for key, ii in grp.items():
        if len(ii) < K + 1: continue
        sub = idx.iloc[ii]
        for i in ii:
            oth = sub[sub.pat != idx.iloc[i].pat]
            if len(oth) < K: continue
            vc = oth.correct_text.value_counts(); top = vc[vc == vc.max()].index
            truth = idx.iloc[i].correct_text
            base[idx.iloc[i].messages_id] = (1.0 / len(top)) if truth in top else 0.0     # ties share the credit
            gsize[idx.iloc[i].messages_id] = len(oth)
    say("\n== PART 3: majority-answer-content baseline (other patients, same wording and option set, >= %d other patients) ==" % K)
    if not base:
        say("no recurring questions at this threshold"); return
    rec = pd.Series(base); say("recurring questions:", len(rec), "| distinct question groups:", len({(idx.set_index('messages_id').qnorm[m], idx.set_index('messages_id').optset[m]) for m in rec.index}),
                               "| other-patient group size: median", int(np.median(list(gsize.values()))), "range", min(gsize.values()), "-", max(gsize.values()))
    rows = []
    nopt = idx.set_index("messages_id").n_opt
    for sname, key in [("all", None), ("2-option", 2), ("4-option only", 4)]:
        ids = [m for m in rec.index if key is None or nopt[m] == key]
        if len(ids) < 10: continue
        p = np.array([pat_of[m] for m in ids]); b = rec.reindex(ids).values
        bl = ci_acc(b, p, P, bidx)
        for model in ["qwen", "llava"]:
            for cond in ["A", "C"]:
                q = qa[(model, cond)]
                if not set(ids) <= set(q.index): continue
                a = q.reindex(ids).acc.values
                m_ = ci_acc(a, p, P, bidx); df_ = ci_acc(a - b, p, P, bidx)
                rows.append({"stratum": sname, "n_questions": len(ids), "model": model, "condition": cond,
                             "model_acc": round(m_[0], 1), "model_ci": f"{m_[1]:.1f} to {m_[2]:.1f}",
                             "majority_baseline_acc": round(bl[0], 1), "baseline_ci": f"{bl[1]:.1f} to {bl[2]:.1f}",
                             "model_minus_baseline_pp": round(df_[0], 1), "diff_ci": f"{df_[1]:.1f} to {df_[2]:.1f}"})
    t = pd.DataFrame(rows); t.to_csv(out / "majority_baseline.csv", index=False); say(t.to_string(index=False))


# ------------------------------------------------------------ part 4
def part4(idx, long, pat_of, P, bidx, ci_acc, say, out):
    idx = idx.copy()
    unmatched = Counter(); ordinal = {}
    for _, r in idx.iterrows():
        opts = [r[f"opt_{l}"] for l in L[:r["n_opt"]]]
        if r["n_opt"] < 2: continue
        if all(o in SEV for o in opts):
            ranks = [SEV[o] for o in opts]
            if len(set(ranks)) == len(ranks): ordinal[r.messages_id] = ranks
        else:
            for o in opts:
                if o not in SEV: unmatched[o] += 1
    pd.DataFrame(sorted(unmatched.items(), key=lambda x: -x[1]), columns=["option_text", "n"]).to_csv(out / "unmatched_tokens_LOCAL_ONLY.csv", index=False)
    nopt = idx.set_index("messages_id").n_opt
    say("\n== PART 4: ordinal items (every option is a severity word) ==")
    say("ordinal items:", len(ordinal), "| 2-option", sum(nopt[m] == 2 for m in ordinal), "| 3-option", sum(nopt[m] == 3 for m in ordinal), "| 4-option", sum(nopt[m] == 4 for m in ordinal))
    if len(ordinal) < 10: say("too few ordinal items; extend SEV with the words in unmatched_tokens_LOCAL_ONLY.csv"); return
    asc = {m: "".join(str(i) for i in np.argsort(r, kind="stable")) for m, r in ordinal.items()}
    desc = {m: a[::-1] for m, a in asc.items()}
    rows = []
    for sname, key in [("all ordinal", None), ("2-option", 2), ("4-option only", 4)]:
        ids = [m for m in ordinal if key is None or nopt[m] == key]
        if len(ids) < 10: continue
        p = np.array([pat_of[m] for m in ids])
        for model in ["qwen", "llava"]:
            for cond in ["A", "C"]:
                d = long[(long.model == model) & (long.condition == cond) & long.messages_id.isin(ids)]
                g = d.groupby(["messages_id", "perm"]).correct.mean()
                mean_all = d.groupby("messages_id").correct.mean().reindex(ids)
                a_ = pd.Series([g.get((m, asc[m]), np.nan) for m in ids], index=ids)
                d_ = pd.Series([g.get((m, desc[m]), np.nan) for m in ids], index=ids)
                ok = a_.notna() & d_.notna() & mean_all.notna()
                if ok.sum() < 10: continue
                v = ok.values; pp = p[v]
                ra, rd, rm = (ci_acc(x[ok].values.astype(float), pp, P, bidx) for x in (a_, d_, mean_all))
                ad = ci_acc((a_ - mean_all)[ok].values.astype(float), pp, P, bidx)
                dd = ci_acc((d_ - mean_all)[ok].values.astype(float), pp, P, bidx)
                ads = ci_acc((a_ - d_)[ok].values.astype(float), pp, P, bidx)
                f = lambda t: f"{t[0]:.1f} ({t[1]:.1f} to {t[2]:.1f})"
                rows.append({"stratum": sname, "n_items": int(ok.sum()), "model": model, "condition": cond,
                             "ascending": f(ra), "descending": f(rd), "mean_all_orders": f(rm),
                             "asc_minus_mean": f(ad), "desc_minus_mean": f(dd), "asc_minus_desc": f(ads)})
    t = pd.DataFrame(rows); t.to_csv(out / "ordinal_orders.csv", index=False); say(t.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--map", required=True)
    ap.add_argument("--pred_dir", default="predictions"); ap.add_argument("--perm_dir", default=".")
    ap.add_argument("--analysis_script", default="10_analyze_perm.py")
    for m in ["qwen", "llava"]:
        ap.add_argument(f"--orig_{m}", default=None); ap.add_argument(f"--rev_{m}", default=None)
    ap.add_argument("--min_other", type=int, default=5); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261102); ap.add_argument("--out_dir", default="content_analysis")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rep = []
    def say(*x):
        s = " ".join(str(i) for i in x); print(s); rep.append(s)
    M = load_module(a.analysis_script)
    idx = pd.read_parquet(a.index); idx["messages_id"] = idx["messages_id"].astype(str)
    if "video_exists" in idx: idx = idx[idx["video_exists"]]
    idx = idx.drop_duplicates("messages_id").reset_index(drop=True)
    pcol = next((c for c in M.PAT_CANDIDATES if c in idx.columns), None)
    if pcol is None: sys.exit("no patient column")
    idx = prep(idx)
    nopt = idx.set_index("messages_id")["n_opt"].to_dict()
    codes, names = pd.factorize(idx[pcol]); P = len(names); pat_of = dict(zip(idx.messages_id, codes))
    pm = pd.read_csv(a.map, dtype={"file": str, "messages_id": str, "perm": str})
    pmap = {(f, m): p for f, m, p in zip(pm["file"], pm["messages_id"], pm["perm"])}
    long, counts, problems = M.build_long(a, idx, nopt, pmap)
    for p in problems: say("PROBLEM:", p)
    long = long[long.condition.isin(["A", "C"])].copy()
    qa = {(m, c): M.q_acc(long, m, c) for m in ["qwen", "llava"] for c in ["A", "C"]}
    bidx = np.random.default_rng(a.seed).integers(0, P, size=(a.boot, P))
    say(f"questions {len(idx)} | patients {P} | bootstrap {a.boot}, seed {a.seed}")
    # always-A check (four-option questions, original vs reversed order)
    f4 = idx[idx.n_opt == 4]
    say("\n4-option questions with the correct answer at position A: original order", int((f4.correct_pos == "A").sum()),
        "| reversed order", int((f4.correct_pos == "D").sum()), "| of", len(f4))
    part2(idx, say, out)
    part3(idx, qa, pat_of, P, bidx, M.ci_acc, say, out, a.min_other)
    part4(idx, long, pat_of, P, bidx, M.ci_acc, say, out)
    (out / "content_analysis_report.txt").write_text("\n".join(rep), encoding="utf-8")
    print("\nSaved to", out)


if __name__ == "__main__":
    main()
