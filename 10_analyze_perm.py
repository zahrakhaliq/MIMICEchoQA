"""Order-averaged analysis over ALL answer-option orderings (runs on your laptop; prints and saves AGGREGATE numbers only).

What it does
  1. Reads the original-order and reversed-order predictions plus the 22 new orderings (Qwen: A, C, D; LLaVA: A, C).
  2. Checks the data (same answer text in every ordering, parse counts, completeness).
  3. Scores every question as its average accuracy over its orderings (4-option: 24, 3-option: 6, 2-option: 2).
  4. Estimates uncertainty by resampling PATIENTS (a patient's questions and all their orderings stay together).
  5. Tests paired differences with a patient-level sign-flip test (cluster-aware) and applies Holm's correction.
  6. Writes tables (CSV), one figure per model and a text report to --out_dir.

Usage (from the folder that holds perm_qwen and perm_llava, e.g. echo_project\\perm_runs):
  python ..\\10_analyze_perm.py --index ..\\results\\dataset_index.parquet --map ..\\results\\perm_indexes\\perm_option_map.csv --pred_dir ..\\predictions --perm_dir .
Extra options: --orig_qwen PATH --rev_qwen PATH --orig_llava PATH --rev_llava PATH (if auto-detection asks), --boot 10000 --out_dir perm_analysis
Nothing record-level is written to --out_dir.
"""
import argparse, glob, json, os, re, sys
from pathlib import Path
import numpy as np
import zlib
import pandas as pd

L = ["A", "B", "C", "D"]
PAT_CANDIDATES = ["patient_id", "subject_id", "patient", "subject"]
KEEP_COND = ["A", "B", "C", "D"]
MODELS = ["qwen", "llava"]
STRATA = {"all": None, "2-option": "2", "3/4-option": "34", "4-option only": "4"}


def clean(x):
    return "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip()


# ------------------------------------------------------------------ loading
def autodetect(pred_dir, model):
    cands = sorted(glob.glob(os.path.join(pred_dir, f"*{model}*.csv")))
    cands = [c for c in cands if not re.search(r"perm|smoke|test|\.config", os.path.basename(c).lower())]
    rev = [c for c in cands if "rev" in os.path.basename(c).lower()]
    orig = [c for c in cands if c not in rev]
    return orig, rev


def load_pred(path):
    d = pd.read_csv(path, dtype={"messages_id": str})
    need = ["messages_id", "condition", "true_option", "prediction_parsed", "is_correct", "parse_status"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        sys.exit(f"{path}: missing columns {miss}")
    d = d.drop_duplicates(["messages_id", "condition"], keep="last").copy()
    d["pred"] = d["prediction_parsed"].map(clean).str.upper()
    d["true"] = d["true_option"].map(clean).str.upper()
    d["parse_ok"] = (d["parse_status"].map(clean) == "ok") & d["pred"].isin(L)
    d["is_correct_file"] = d["is_correct"].astype(str).str.lower().isin(["true", "1", "1.0"])
    d["correct"] = (d["pred"] == d["true"]) & d["parse_ok"]
    d["run_config_id"] = d["run_config_id"].astype(str) if "run_config_id" in d.columns else ""
    return d


def build_long(a, idx, nopt, pmap):
    parts, counts, problems = [], [], []
    for model in MODELS:
        o = getattr(a, f"orig_{model}"); r = getattr(a, f"rev_{model}")
        if not o or not r:
            ao, ar = autodetect(a.pred_dir, model)
            if len(ao) != 1 or len(ar) != 1:
                print(f"\nCould not pick the original/reversed files for {model} automatically.")
                print("  original candidates:", ao); print("  reversed candidates:", ar)
                sys.exit(f"Pass them explicitly: --orig_{model} PATH --rev_{model} PATH")
            o, r = o or ao[0], r or ar[0]
        print(f"{model}: original = {o}\n{model}: reversed = {r}")
        srcs = [("orig", o, None), ("rev", r, None)]
        for f in sorted(glob.glob(os.path.join(a.perm_dir, f"perm_{model}", f"predictions_{model}_perm_*.csv"))):
            m = re.search(r"_perm_(\d{4})\.csv$", f)
            if m:
                srcs.append((m.group(1), f, f"dataset_index_perm_{m.group(1)}.parquet"))
        for f in sorted(glob.glob(os.path.join(a.perm_dir, f"perm_{model}_B", f"predictions_{model}_perm_*.csv"))):
            m = re.search(r"_perm_(\d{4})\.csv$", f)
            if m:
                srcs.append((m.group(1), f, f"dataset_index_perm_{m.group(1)}.parquet"))
        for ordering, path, mapfile in srcs:
            d = load_pred(path)
            counts.append({"model": model, "source": ordering if ordering in ("orig", "rev") else "new",
                           "ordering": ordering, "outputs": len(d), "parse_ok": int(d["parse_ok"].sum()),
                           "conditions": ",".join(sorted(d["condition"].unique())),
                           "run_config": ",".join(sorted(set(d["run_config_id"])))})
            d["model"] = model; d["ordering"] = ordering
            if mapfile is None:
                k = d["messages_id"].map(nopt)
                if k.isna().any():
                    problems.append(f"{path}: {int(k.isna().sum())} messages_id not in index")
                    d = d[k.notna()].copy(); k = k[k.notna()]
                base = pd.Series(["0123"] * len(d), index=d.index)
                d["perm"] = [("0123"[:int(x)] if ordering == "orig" else "0123"[:int(x)][::-1]) for x in k]
            else:
                perms = [pmap.get((mapfile, mid)) for mid in d["messages_id"]]
                if any(p is None for p in perms):
                    problems.append(f"{path}: {sum(p is None for p in perms)} rows not found in perm_option_map")
                    keep = [p is not None for p in perms]
                    d = d[keep].copy(); perms = [p for p in perms if p is not None]
                d["perm"] = perms
            d["n_opt"] = d["messages_id"].map(nopt).astype(int)
            parts.append(d)
    long = pd.concat(parts, ignore_index=True)
    long["pred_orig"] = [int(p[ord(x) - 65]) if ok and ord(x) - 65 < len(p) else -1
                         for p, x, ok in zip(long["perm"], long["pred"], long["parse_ok"])]
    long["true_orig"] = [int(p[ord(x) - 65]) if x in L and ord(x) - 65 < len(p) else -1
                         for p, x in zip(long["perm"], long["true"])]
    return long, pd.DataFrame(counts), problems


# ------------------------------------------------------------------ statistics
def per_patient(vals, pat, P):
    return np.bincount(pat, weights=vals, minlength=P)


def ci_acc(vals, pat, P, bidx, scale=100.0):
    vals = np.asarray(vals, dtype=float); pat = np.asarray(pat, dtype=int)
    S = per_patient(vals, pat, P); N = np.bincount(pat, minlength=P).astype(float)
    point = S.sum() / N.sum()
    den = N[bidx].sum(1); num = S[bidx].sum(1)
    bs = num[den > 0] / den[den > 0]
    return scale * point, scale * np.percentile(bs, 2.5), scale * np.percentile(bs, 97.5)


def test_rng(seed, *key):
    # one fixed random stream per test, so p-values do not depend on run order
    return np.random.default_rng([int(seed), zlib.crc32('|'.join(map(str, key)).encode())])


def signflip_p(vals, pat, P, rng, R=20000, chunk=2000):
    vals = np.asarray(vals, dtype=float); pat = np.asarray(pat, dtype=int)
    S = per_patient(vals, pat, P)
    obs = abs(S.sum()); cnt = 0; done = 0
    while done < R:
        c = min(chunk, R - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(c, P))
        cnt += int((np.abs(signs @ S) >= obs - 1e-9).sum()); done += c
    return (cnt + 1) / (R + 1)


def holm(ps):
    ps = np.asarray(ps, dtype=float); m = len(ps)
    order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def stratum_mask(nopt_series, key):
    if key is None: return np.ones(len(nopt_series), bool)
    if key == "2": return (nopt_series == 2).values
    if key == "4": return (nopt_series == 4).values
    return (nopt_series >= 3).values


def q_acc(long, model, cond):
    d = long[(long.model == model) & (long.condition == cond)]
    g = d.groupby("messages_id").agg(acc=("correct", "mean"), n=("correct", "size"), n_opt=("n_opt", "first"))
    return g


def paired_q(long, model, c1, c2, col="correct"):
    d = long[(long.model == model) & long.condition.isin([c1, c2])].copy()
    d[col] = d[col].astype(float)
    w = d.pivot_table(index=["messages_id", "ordering"], columns="condition", values=col, aggfunc="first")
    if c1 not in w or c2 not in w: return None
    w = w.dropna(subset=[c1, c2]).astype(float)
    g = w.groupby(level=0).agg(a1=(c1, "mean"), a2=(c2, "mean"), n=(c1, "size"))
    g["a1"] = g["a1"].astype(float); g["a2"] = g["a2"].astype(float)
    g["n_opt"] = long.drop_duplicates("messages_id").set_index("messages_id")["n_opt"].reindex(g.index)
    return g


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--map", required=True)
    ap.add_argument("--pred_dir", default="predictions"); ap.add_argument("--perm_dir", default=".")
    for m in MODELS:
        ap.add_argument(f"--orig_{m}", default=None); ap.add_argument(f"--rev_{m}", default=None)
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--flips", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261102); ap.add_argument("--out_dir", default="perm_analysis")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rep = []
    def say(*x):
        s = " ".join(str(i) for i in x); print(s); rep.append(s)

    idx = pd.read_parquet(a.index)
    idx["messages_id"] = idx["messages_id"].astype(str)
    if "video_exists" in idx: idx = idx[idx["video_exists"]]
    idx = idx.drop_duplicates("messages_id").reset_index(drop=True)
    pcol = next((c for c in PAT_CANDIDATES if c in idx.columns), None)
    if pcol is None: sys.exit(f"No patient column among {PAT_CANDIDATES}; columns are {list(idx.columns)}")
    idx["n_opt"] = idx[[f"option_{l}" for l in L]].apply(lambda r: sum(1 for x in r if clean(x)), axis=1)
    nopt = idx.set_index("messages_id")["n_opt"].to_dict()
    pat_codes, pat_names = pd.factorize(idx[pcol]); P = len(pat_names)
    pat_of = dict(zip(idx["messages_id"], pat_codes))
    say(f"index: {len(idx)} questions | patients ({pcol}): {P} | 2-option {int((idx.n_opt==2).sum())} | 3-option {int((idx.n_opt==3).sum())} | 4-option {int((idx.n_opt==4).sum())}")

    pm = pd.read_csv(a.map, dtype={"file": str, "messages_id": str, "perm": str})
    pmap = {(f, m): p for f, m, p in zip(pm["file"], pm["messages_id"], pm["perm"])}

    long, counts, problems = build_long(a, idx, nopt, pmap)
    counts.to_csv(out / "output_counts_by_file.csv", index=False)
    say("\n== OUTPUT COUNTS (all conditions incl. B where present) ==")
    cs = counts.groupby(["model", "source"]).agg(files=("outputs", "size"), outputs=("outputs", "sum"), parse_ok=("parse_ok", "sum")).reset_index()
    say(cs.to_string(index=False))
    say("total outputs:", int(counts.outputs.sum()), "| parsed ok:", int(counts.parse_ok.sum()))
    say("run_config ids per model/source:"); say(counts.groupby(["model", "source"])["run_config"].agg(lambda s: len(set(",".join(s).split(",")))).to_string())

    cs.to_csv(out / "output_counts_by_stage.csv", index=False)
    long_all = long.copy()                                  # keeps condition B (original and reversed orders only)
    long = long[long.condition.isin(KEEP_COND)].copy()

    # ---- integrity
    say("\n== INTEGRITY CHECKS ==")
    for p in problems: say("PROBLEM:", p)
    say("rows where is_correct in file disagrees with pred==true:", int((long["correct"] != long["is_correct_file"]).sum()))
    t = long[long.true_orig >= 0].groupby("messages_id")["true_orig"].nunique()
    say("questions whose correct ANSWER (original index) changes between orderings (must be 0):", int((t > 1).sum()))
    say("rows with unparsed/invalid answers (counted as incorrect):", int((~long.parse_ok).sum()), "of", len(long))
    exp = {2: 2, 3: 6, 4: 24}
    comp = long.groupby(["model", "condition", "messages_id"]).agg(n=("correct", "size"), k=("n_opt", "first")).reset_index()
    comp["expected"] = comp["k"].map(exp)
    bad = comp[comp.n != comp.expected]
    say("question x condition x model cells with fewer/more orderings than expected:", len(bad), "of", len(comp))
    if len(bad): say(bad.groupby(["model", "condition", "k", "n"]).size().to_string())

    allord = set(long["ordering"].unique())
    for (model, cond), g in long.groupby(["model", "condition"]):
        miss = sorted(allord - set(g["ordering"].unique()))
        if miss: say(f"NOTE: {model} condition {cond} has no outputs for orderings: {miss} (comparisons with other conditions use only the orderings both have)")
    rng = np.random.default_rng(a.seed)
    bidx = rng.integers(0, P, size=(a.boot, P))

    # ---- accuracy by condition
    rows = []
    for model in MODELS:
        for cond in KEEP_COND:
            g = q_acc(long, model, cond)
            if g.empty: continue
            pat = g.index.map(pat_of).values.astype(int)
            for sname, skey in STRATA.items():
                m = stratum_mask(g["n_opt"], skey)
                if m.sum() == 0: continue
                est, lo, hi = ci_acc(g["acc"].values[m], pat[m], P, bidx)
                chance = 100 * float(np.mean(1.0 / g["n_opt"].values[m]))
                rows.append({"model": model, "condition": cond, "stratum": sname, "n_questions": int(m.sum()),
                             "n_outputs": int(g["n"].values[m].sum()), "order_avg_acc_pct": est, "ci_lo": lo, "ci_hi": hi, "chance_pct": chance})
    pd.DataFrame(rows).to_csv(out / "accuracy_order_averaged_unrounded.csv", index=False)
    acc = pd.DataFrame(rows).round(2); acc.to_csv(out / "accuracy_order_averaged.csv", index=False)
    say("\n== ORDER-AVERAGED ACCURACY (%, patient-clustered 95% CI; chance shown) =="); say(acc.to_string(index=False))

    # ---- paired comparisons
    comps = [("qwen", "A", "C"), ("llava", "A", "C"), ("qwen", "A", "B"), ("llava", "A", "B"), ("qwen", "B", "C"), ("llava", "B", "C"), ("qwen", "C", "D")]
    prow = []
    for model, c1, c2 in comps:
        g = paired_q(long, model, c1, c2)
        if g is None: continue
        pat = g.index.map(pat_of).values.astype(int)
        for sname, skey in STRATA.items():
            m = stratum_mask(g["n_opt"], skey)
            if m.sum() == 0: continue
            d = (g["a2"] - g["a1"]).values[m]
            est, lo, hi = ci_acc(d, pat[m], P, bidx)
            pv = signflip_p(d, pat[m], P, test_rng(a.seed, 'paired', model, c1, c2, sname), R=a.flips)
            fam = "primary" if (c1, c2, sname) == ("A", "C", "all") else ("exploratory" if c2 == "D" else ("condition B" if "B" in (c1, c2) else "secondary"))
            prow.append({"model": model, "comparison": f"{c2} vs {c1}", "stratum": sname, "n_questions": int(m.sum()),
                         "diff_pp": est, "ci_lo": lo, "ci_hi": hi, "p_cluster": pv, "family": fam})
    pdf = pd.DataFrame(prow)
    pdf["p_holm"] = np.nan
    for fam, g in pdf.groupby("family"): pdf.loc[g.index, "p_holm"] = holm(g["p_cluster"].values)
    pdf.to_csv(out / "paired_comparisons_unrounded.csv", index=False)
    pdf = pdf.round({"diff_pp": 2, "ci_lo": 2, "ci_hi": 2, "p_cluster": 4, "p_holm": 4}); pdf.to_csv(out / "paired_comparisons.csv", index=False)
    say("\n== PAIRED DIFFERENCES (percentage points; positive = second condition better) =="); say(pdf.to_string(index=False))
    say("p_cluster = patient-level sign-flip test; p_holm = Holm correction within each family (primary / secondary / exploratory).")

    # ---- accuracy by ordering
    orows = []
    for model in MODELS:
        for cond in KEEP_COND:
            d = long[(long.model == model) & (long.condition == cond)]
            for sname, skey in [("2-option", "2"), ("3/4-option", "34"), ("4-option only", "4")]:
                dd = d[d.n_opt == 2] if skey == "2" else (d[d.n_opt == 4] if skey == "4" else d[d.n_opt >= 3])
                for o, g in dd.groupby("ordering"):
                    orows.append({"model": model, "condition": cond, "stratum": sname, "ordering": o, "n": len(g), "acc_pct": 100 * g["correct"].mean()})
    odf = pd.DataFrame(orows).round(2); odf.to_csv(out / "accuracy_by_ordering.csv", index=False)
    sm = odf[odf.stratum == "3/4-option"].groupby(["model", "condition"]).agg(n_orderings=("acc_pct", "size"), mean=("acc_pct", "mean"), sd=("acc_pct", "std"), min=("acc_pct", "min"), max=("acc_pct", "max")).round(2)
    sm["range"] = (sm["max"] - sm["min"]).round(2)
    sm.to_csv(out / "accuracy_by_ordering_summary.csv")
    say("\n== 3/4-OPTION ACCURACY ACROSS ORDERINGS (orig, rev and 22 new) =="); say(sm.to_string())
    d2 = odf[odf.stratum == "2-option"]; say("\n2-option questions (only original and reversed order exist):"); say(d2.to_string(index=False))

    # ---- position bias (4-option questions)
    prow2 = []
    for model in MODELS:
        for cond in KEEP_COND:
            d = long[(long.model == model) & (long.condition == cond) & (long.n_opt == 4)]
            if d.empty: continue
            share = {f"pred_{l}_pct": 100 * (d["pred"] == l).mean() for l in L}
            by_true = {f"acc_when_correct_at_{l}": 100 * d[d.true == l]["correct"].mean() for l in L}
            prow2.append({"model": model, "condition": cond, "n_outputs": len(d), "unparsed_pct": 100 * (~d.parse_ok).mean(), **share, **by_true})
    pb = pd.DataFrame(prow2).round(1); pb.to_csv(out / "position_bias_4option.csv", index=False)
    say("\n== POSITION BIAS, 4-option questions (chance 25% per letter; each answer appears at each position equally often) =="); say(pb.to_string(index=False))

    # ---- consistency across orderings (3/4-option)
    crow = []
    for model in MODELS:
        for cond in KEEP_COND:
            d = long[(long.model == model) & (long.condition == cond) & (long.n_opt >= 3)]
            if d.empty: continue
            g = d.groupby("messages_id")
            acc = g["correct"].mean()
            def modal(s):
                s = s[s >= 0]
                return s.value_counts().iloc[0] / len(s) if len(s) else np.nan
            mod = g["pred_orig"].apply(modal)
            pat = acc.index.map(pat_of).values.astype(int)
            for nm, v in [("always_correct", (acc == 1).astype(float)), ("always_wrong", (acc == 0).astype(float)),
                          ("mixed", ((acc > 0) & (acc < 1)).astype(float)), ("same_answer_content_in_>=90pct_of_orderings", (mod >= 0.9).astype(float))]:
                est, lo, hi = ci_acc(v.values, pat, P, bidx)
                crow.append({"model": model, "condition": cond, "measure": nm, "pct_of_questions": est, "ci_lo": lo, "ci_hi": hi, "n_questions": len(acc)})
            crow.append({"model": model, "condition": cond, "measure": "mean_share_of_modal_answer", "pct_of_questions": 100 * float(mod.mean()), "ci_lo": np.nan, "ci_hi": np.nan, "n_questions": len(acc)})
    cdf = pd.DataFrame(crow).round(2); cdf.to_csv(out / "consistency_3_4option.csv", index=False)
    say("\n== CONSISTENCY ACROSS ORDERINGS, 3/4-option questions =="); say(cdf.to_string(index=False))

    # ---- donor (D vs C) answer change, Qwen
    d = long[(long.model == "qwen") & long.condition.isin(["C", "D"])]
    w = d.pivot_table(index=["messages_id", "ordering"], columns="condition", values="pred", aggfunc="first").dropna()
    if {"C", "D"} <= set(w.columns):
        w["chg"] = (w["C"] != w["D"]).astype(float)
        g = w.groupby(level=0)["chg"].mean().to_frame("chg")
        g["n_opt"] = g.index.map(nopt)
        pat = g.index.map(pat_of).values.astype(int)
        r = []
        for sname, skey in STRATA.items():
            m = stratum_mask(g["n_opt"], skey)
            est, lo, hi = ci_acc(g["chg"].values[m], pat[m], P, bidx)
            r.append({"stratum": sname, "n_questions": int(m.sum()), "answers_changed_pct": est, "ci_lo": lo, "ci_hi": hi})
        dd = pd.DataFrame(r).round(2); dd.to_csv(out / "donor_answer_change_qwen.csv", index=False)
        say("\n== QWEN: share of answers that changed when eight frames were replaced by another patient's (D vs C) =="); say(dd.to_string(index=False))

    # ---- transitions between conditions on identical question-order pairs
    trows = []
    for model, c1, c2 in [("qwen", "A", "C"), ("llava", "A", "C"), ("qwen", "C", "D")]:
        dd0 = long[(long.model == model) & long.condition.isin([c1, c2])]
        if dd0.empty: continue
        w = dd0.pivot_table(index=["messages_id", "ordering"], columns="condition", values=["pred", "correct"], aggfunc="first").dropna()
        if w.empty: continue
        p1, p2 = w[("pred", c1)], w[("pred", c2)]; k1, k2 = w[("correct", c1)].astype(bool), w[("correct", c2)].astype(bool)
        ind = pd.DataFrame({"wrong_to_right": (~k1 & k2), "right_to_wrong": (k1 & ~k2), "wrong_to_different_wrong": (~k1 & ~k2 & (p1 != p2)),
                            "right_to_right": (k1 & k2), "wrong_to_same_wrong": (~k1 & ~k2 & (p1 == p2))}).astype(float)
        ind["changed"] = ind.wrong_to_right + ind.right_to_wrong + ind.wrong_to_different_wrong
        ind["acc_first"] = k1.astype(float); ind["acc_second"] = k2.astype(float)
        g = ind.groupby(level=0).mean(); npairs = ind.groupby(level=0).size()
        g["n_opt"] = g.index.map(nopt); pat = g.index.map(pat_of).values.astype(int)
        for sname, skey in STRATA.items():
            if skey == "34": continue
            m = stratum_mask(g["n_opt"], skey)
            if m.sum() == 0: continue
            row = {"model": model, "from": c1, "to": c2, "stratum": sname, "n_questions": int(m.sum()), "n_question_order_pairs": int(npairs.values[m].sum())}
            for col in ["wrong_to_right", "right_to_wrong", "wrong_to_different_wrong", "wrong_to_same_wrong", "right_to_right", "changed", "acc_first", "acc_second"]:
                est, lo, hi = ci_acc(g[col].values[m], pat[m], P, bidx)
                row[col] = est; row[col + "_lo"] = lo; row[col + "_hi"] = hi
            row["net_change_pp"] = row["wrong_to_right"] - row["right_to_wrong"]
            trows.append(row)
    tdf = pd.DataFrame(trows); tdf.to_csv(out / "transitions_unrounded.csv", index=False)
    tdf.round(2).to_csv(out / "transitions.csv", index=False)
    say("\n== TRANSITIONS between conditions on identical question-order pairs (% of question-order pairs, averaged within question) =="); say(tdf.round(2).to_string(index=False))

    # ---- original, reversed and 2-order average, from the same analysis (one consistent output)
    sets = {"original order": ["orig"], "reversed order": ["rev"], "original+reversed average": ["orig", "rev"]}
    arows, crows = [], []
    for sname_set, ords in sets.items():
        sub = long_all[long_all.ordering.isin(ords)]
        for model in MODELS:
            for cond in ["A", "B", "C", "D"]:
                g = q_acc(sub, model, cond)
                if g.empty: continue
                pat = g.index.map(pat_of).values.astype(int)
                for st, key in STRATA.items():
                    m = stratum_mask(g["n_opt"], key)
                    if m.sum() == 0: continue
                    est, lo, hi = ci_acc(g["acc"].values[m], pat[m], P, bidx)
                    arows.append({"set": sname_set, "model": model, "condition": cond, "stratum": st, "n_questions": int(m.sum()),
                                  "acc_pct": est, "ci_lo": lo, "ci_hi": hi, "chance_pct": 100 * float(np.mean(1.0 / g["n_opt"].values[m]))})
            for c1, c2, nm in [("A", "C", "C vs A"), ("B", "C", "C vs B"), ("C", "D", "D vs C")]:
                g = paired_q(sub, model, c1, c2)
                if g is None or g.empty: continue
                pat = g.index.map(pat_of).values.astype(int)
                for st, key in STRATA.items():
                    m = stratum_mask(g["n_opt"], key)
                    if m.sum() == 0: continue
                    d = (g["a2"] - g["a1"]).values[m]
                    est, lo, hi = ci_acc(d, pat[m], P, bidx)
                    pv = signflip_p(d, pat[m], P, test_rng(a.seed, 'origrev', model, nm, st), R=a.flips)
                    fam = "prespecified" if (model == "qwen" and nm in ("C vs A", "C vs B") and st == "all") else \
                          ("replication" if (model == "llava" and nm in ("C vs A", "C vs B") and st == "all") else "descriptive")
                    crows.append({"set": sname_set, "model": model, "comparison": nm, "stratum": st, "n_questions": int(m.sum()),
                                  "diff_pp": est, "ci_lo": lo, "ci_hi": hi, "p_cluster": pv, "family": fam})
    pd.DataFrame(arows).to_csv(out / "orig_rev_accuracy_unrounded.csv", index=False)
    adf = pd.DataFrame(arows).round(2); adf.to_csv(out / "orig_rev_accuracy.csv", index=False)
    cdf2 = pd.DataFrame(crows); cdf2["p_holm"] = np.nan
    for (sset, fam), g in cdf2.groupby(["set", "family"]):
        if fam == "prespecified": cdf2.loc[g.index, "p_holm"] = holm(g["p_cluster"].values)
    cdf2.to_csv(out / "orig_rev_paired_unrounded.csv", index=False)
    cdf2 = cdf2.round({"diff_pp": 2, "ci_lo": 2, "ci_hi": 2, "p_cluster": 4, "p_holm": 4}); cdf2.to_csv(out / "orig_rev_paired.csv", index=False)
    say("\n== ORIGINAL ORDER, REVERSED ORDER AND THEIR AVERAGE (same patient-clustered method; condition B exists only in these orders) ==")
    say("Note: Qwen condition D was not run in reversed order, so for D the 'reversed' rows are absent and the 'average' equals the original order.")
    say(adf.to_string(index=False))
    say("\n-- paired differences (percentage points; Holm only within the prespecified pair per set) --")
    say(cdf2.to_string(index=False))

    # ---- figures
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        for model in MODELS:
            o = odf[(odf.model == model) & (odf.stratum == "3/4-option")]
            if o.empty: continue
            labs = sorted(o["ordering"].unique(), key=lambda s: (s in ("orig", "rev"), s))
            labs = [x for x in labs if x not in ("orig", "rev")] + ["orig", "rev"]
            fig, ax = plt.subplots(figsize=(10, 4))
            for cond, mk in zip(KEEP_COND, ["o", "s", "^"]):
                oc = o[o.condition == cond].set_index("ordering").reindex(labs)
                if oc["acc_pct"].notna().any(): ax.plot(range(len(labs)), oc["acc_pct"], mk + "-", label=f"condition {cond}", lw=1)
            ax.axhline(25, color="grey", ls="--", lw=1, label="chance (25%)")
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=90, fontsize=7)
            ax.set_ylabel("Accuracy (%)"); ax.set_title(f"{model}: 3/4-option accuracy by option ordering"); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(out / f"fig_accuracy_by_ordering_{model}.png", dpi=200); plt.close(fig)
    except Exception as e:
        say("figure skipped:", e)

    (out / "perm_report.txt").write_text("\n".join(rep), encoding="utf-8")
    (out / "analysis_config.json").write_text(json.dumps({"seed": a.seed, "bootstrap": a.boot, "sign_flips": a.flips, "patients": int(P), "patient_column": pcol}, indent=2))
    say(f"\nSaved tables, figures and perm_report.txt to {out}")


if __name__ == "__main__":
    main()
