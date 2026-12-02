"""Extra analyses requested by Dr. Ye (v31 comments 20, 28, 32, 33, 78). Runs on YOUR laptop, writes AGGREGATE numbers only.
Put this file in the same folder as 10_analyze_perm.py and run it with the SAME arguments you used for 10_analyze_perm.py, e.g. (Windows):
  python ..\\17_extra_analyses.py --index ..\\results\\dataset_index.parquet --map ..\\results\\perm_indexes\\perm_option_map.csv --pred_dir ..\\predictions --perm_dir . --out_dir extra_analysis
Optional: --qcol NAME (question column in the index; only needed if auto-detection fails).
Outputs (CSV + PNG) in --out_dir:
  E1_orig_vs_rev_effect.csv      C-A in original order, reversed order, and their difference, patient-clustered 95% CI (comment 20)
  E2_per_order_effect.csv/.png   C-A for every one of the 24 orders, 95% CI, same permutation id for every question (comments 20, 28)
  E3_independent_shuffle.csv     accuracy and C-A if each question got its own random order (comment 28)
  E4_yesno_by_condition.csv      predicted-yes rate, sensitivity, specificity for yes/no items (comment 32)
  E5_paired_D_C_A.csv            D-A, C-A, D-C paired differences for Qwen with patient-clustered CI (comment 33)
  E6_ordinal_order_match.csv     how often ascending/descending severity equals the original/reversed order (comment 78)
"""
import argparse, importlib.util, os, sys
from pathlib import Path
import numpy as np, pandas as pd
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("an", str(here / "10_analyze_perm.py")); an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
L = an.L
SEV = {"normal": 0, "none": 0, "trivial": 1, "trace": 1, "mild": 2, "mildly": 2, "moderate": 3, "moderately": 3, "severe": 4, "severely": 4, "mild/moderate": 2.5, "moderate/severe": 3.5}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--map", required=True)
    ap.add_argument("--pred_dir", default="predictions"); ap.add_argument("--perm_dir", default=".")
    for m in an.MODELS: ap.add_argument(f"--orig_{m}", default=None); ap.add_argument(f"--rev_{m}", default=None)
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--shuffles", type=int, default=10000); ap.add_argument("--out_dir", default="extra_analysis")
    ap.add_argument("--qcol", default=None)
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(a.index); idx["messages_id"] = idx["messages_id"].astype(str)
    if "video_exists" in idx: idx = idx[idx["video_exists"]]
    idx = idx.drop_duplicates("messages_id").reset_index(drop=True)
    pcol = next(c for c in an.PAT_CANDIDATES if c in idx.columns)
    idx["n_opt"] = idx[[f"option_{l}" for l in L]].apply(lambda r: sum(1 for x in r if an.clean(x)), axis=1)
    nopt = idx.set_index("messages_id")["n_opt"].to_dict()
    pat_codes, pat_names = pd.factorize(idx[pcol]); P = len(pat_names); pat_of = dict(zip(idx["messages_id"], pat_codes))
    opts = {m: [an.clean(r[f"option_{l}"]).lower() for l in L if an.clean(r[f"option_{l}"])] for m, r in zip(idx["messages_id"], idx.to_dict("records"))}
    pm = pd.read_csv(a.map, dtype={"file": str, "messages_id": str, "perm": str}); pmap = {(f, m): p for f, m, p in zip(pm["file"], pm["messages_id"], pm["perm"])}
    long, counts, problems = an.build_long(a, idx, nopt, pmap); long = long[long.condition.isin(an.KEEP_COND)].copy()
    rng = np.random.default_rng(a.seed); bidx = rng.integers(0, P, size=(a.boot, P))
    def ci(vals, pats): return an.ci_acc(vals, pats, P, bidx)
    # wide table: one row per (model, question, perm), columns = conditions
    W = long.pivot_table(index=["model", "messages_id", "perm"], columns="condition", values="correct", aggfunc="first").astype(float).reset_index()
    W["pat"] = W["messages_id"].map(pat_of); W["n_opt"] = W["messages_id"].map(nopt)
    # ---- E1 / E2
    r1, r2 = [], []
    for model in an.MODELS:
        w = W[(W.model == model) & (W.n_opt == 4) & W.A.notna() & W.C.notna()].copy(); w["d"] = w["C"] - w["A"]
        eff = {}
        for p in sorted(w.perm.unique()):
            g = w[w.perm == p]
            if len(g) != 320: print("NOTE", model, p, "has", len(g), "questions"); 
            m, lo, hi = ci(g["d"].values, g["pat"].values); r2.append(dict(model=model, perm=p, n=len(g), C_minus_A=m, lo=lo, hi=hi)); eff[p] = g.set_index("messages_id")["d"]
        o, r = eff["0123"], eff["3210"]; q = o.index.intersection(r.index)
        for name, v in (("original", o[q]), ("reversed", r[q]), ("reversed minus original", r[q] - o[q])):
            m, lo, hi = ci(v.values, np.array([pat_of[i] for i in q])); r1.append(dict(model=model, contrast="C minus A, 4-option", order=name, n=len(q), pp=m, lo=lo, hi=hi))
    pd.DataFrame(r1).round(3).to_csv(out / "E1_orig_vs_rev_effect.csv", index=False); e2 = pd.DataFrame(r2); e2.round(3).to_csv(out / "E2_per_order_effect.csv", index=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(9, 5), sharex=True)
        for ax, model, ttl in zip(axs, an.MODELS, ["Qwen2.5-VL-7B", "LLaVA-OneVision-7B"]):
            g = e2[e2.model == model].sort_values("C_minus_A").reset_index(drop=True)
            ax.errorbar(g.C_minus_A, range(len(g)), xerr=[g.C_minus_A - g.lo, g.hi - g.C_minus_A], fmt="o", ms=3, lw=0.8, color="#222")
            for i, p in enumerate(g.perm):
                if p in ("0123", "3210"): ax.annotate("orig" if p == "0123" else "rev", (g.hi[i], i), fontsize=7, xytext=(3, 0), textcoords="offset points", va="center")
            ax.axvline(0, color="k", lw=0.6); ax.set_title(ttl, fontsize=10); ax.set_xlabel("Eight frames minus text only (pp)"); ax.set_yticks([])
        axs[0].set_ylabel("24 answer-option orders (same permutation for every question)"); fig.tight_layout(); fig.savefig(out / "E2_per_order_effect.png", dpi=300)
    except Exception as e: print("plot skipped:", e)
    # ---- E3 independent per-question shuffling (4-option, all 24 orders needed)
    r3 = []
    for model in an.MODELS:
        w = W[(W.model == model) & (W.n_opt == 4)]
        for cond in ("A", "C"):
            pass
        pa = w.pivot_table(index="messages_id", columns="perm", values="A"); pc = w.pivot_table(index="messages_id", columns="perm", values="C")
        ok = pa.dropna().index.intersection(pc.dropna().index); pa, pc = pa.loc[ok].values, pc.loc[ok].values; Q, K = pa.shape
        if K != 24: print("NOTE: E3 needs 24 orders, found", K); 
        ii = rng.integers(0, K, size=(a.shuffles, Q)); qa = np.arange(Q)
        accA = pa[qa, ii].mean(1) * 100; accC = pc[qa, ii].mean(1) * 100; d = accC - accA
        for name, v in (("A text only", accA), ("C eight frames", accC), ("C minus A", d)):
            r3.append(dict(model=model, quantity=name, questions=Q, mean=v.mean(), p2_5=np.percentile(v, 2.5), p97_5=np.percentile(v, 97.5), min=v.min(), max=v.max()))
    pd.DataFrame(r3).round(2).to_csv(out / "E3_independent_shuffle.csv", index=False)
    # ---- E4 yes/no items
    yn = [m for m, o in opts.items() if sorted(o) == ["no", "yes"]]; print("yes/no items:", len(yn), "(manuscript says 296)")
    r4 = []
    lg = long[long.messages_id.isin(yn) & (long.pred_orig >= 0) & (long.true_orig >= 0)].copy()
    lg["pred_yes"] = [float(opts[m][p] == "yes") for m, p in zip(lg.messages_id, lg.pred_orig)]; lg["true_yes"] = [opts[m][t] == "yes" for m, t in zip(lg.messages_id, lg.true_orig)]
    for (model, cond), g in lg.groupby(["model", "condition"]):
        q = g.groupby("messages_id").agg(py=("pred_yes", "mean"), ty=("true_yes", "first")).reset_index(); q["pat"] = q.messages_id.map(pat_of)
        for name, v, sel in (("predicted-yes rate", q.py, q.index == q.index), ("sensitivity (truth yes)", q.py, q.ty.values), ("specificity (truth no)", 1 - q.py, ~q.ty.values)):
            s = q[sel] if name.startswith("predicted") else q[sel]
            vals = (v[sel]).values; m, lo, hi = ci(vals, s["pat"].values); r4.append(dict(model=model, condition=cond, measure=name, n=len(s), pct=m, lo=lo, hi=hi))
    pd.DataFrame(r4).round(1).to_csv(out / "E4_yesno_by_condition.csv", index=False)
    # ---- E5 paired D, C, A (Qwen)
    r5 = []
    for c1, c2 in (("D", "A"), ("C", "A"), ("D", "C")):
        g = an.paired_q(long, "qwen", c1, c2)
        if g is None: continue
        for nm, msk in (("all", g.n_opt > 0), ("2-option", g.n_opt == 2), ("4-option", g.n_opt == 4)):
            h = g[msk]; m, lo, hi = ci((h.a1 - h.a2).values, np.array([pat_of[i] for i in h.index])); r5.append(dict(model="qwen", contrast=f"{c1} minus {c2}", stratum=nm, n=len(h), pp=m, lo=lo, hi=hi))
    pd.DataFrame(r5).round(2).to_csv(out / "E5_paired_D_C_A.csv", index=False)
    # ---- E6 ordinal order match
    r6 = []; n_ord = 0
    for m, o in opts.items():
        if len(o) >= 2 and all(x in SEV for x in o) and len({SEV[x] for x in o}) == len(o):
            n_ord += 1; k = len(o); asc = "".join(str(i) for i in sorted(range(k), key=lambda i: SEV[o[i]])); orig = "0123"[:k]
            r6.append(dict(messages_id=m, k=k, asc_eq_orig=asc == orig, asc_eq_rev=asc == orig[::-1], desc_eq_orig=asc[::-1] == orig, desc_eq_rev=asc[::-1] == orig[::-1]))
    t = pd.DataFrame(r6); print("ordinal items found:", n_ord, "(manuscript says 256; if different, edit SEV at the top)")
    if len(t):
        rows = []
        for nm, h in (("all ordinal", t), ("four-option ordinal", t[t.k == 4])):
            rows.append(dict(set=nm, n=len(h), asc_equals_original=int(h.asc_eq_orig.sum()), asc_equals_reversed=int(h.asc_eq_rev.sum()), desc_equals_original=int(h.desc_eq_orig.sum()), desc_equals_reversed=int(h.desc_eq_rev.sum())))
        pd.DataFrame(rows).to_csv(out / "E6_ordinal_order_match.csv", index=False)
    print("done ->", out)
main()