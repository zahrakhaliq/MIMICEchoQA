"""Resolution sensitivity check (Qwen, condition C): frozen max_pixels 256*28*28 vs 512*28*28.
Aggregate output only. Usage:
python 14_resolution_check.py --index dataset_index.parquet --frozen_orig P --frozen_rev P --hi_orig P --hi_rev P --out_dir D
Each P = predictions CSV with condition C. Question accuracy = mean of original and reversed order."""
import argparse, sys, json
from pathlib import Path
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
for k in ["index","frozen_orig","frozen_rev","hi_orig","hi_rev","out_dir"]: ap.add_argument("--"+k, required=True)
ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=20261102)
a = ap.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
idx = pd.read_parquet(a.index) if a.index.endswith(".parquet") else pd.read_csv(a.index)
idx["messages_id"] = idx["messages_id"].astype(str)
pc = next(c for c in ["patient_id","subject_id","patient","subject"] if c in idx.columns)
nc = next((c for c in ["n_options","n_opt"] if c in idx.columns), None)
def load(p):
    d = pd.read_csv(p, dtype={"messages_id": str}); d = d[d.condition=="C"].drop_duplicates("messages_id", keep="last")
    pred = d.prediction_parsed.astype(str).str.strip().str.upper(); ok = d.parse_status.astype(str).str.strip().eq("ok")
    d = d.assign(pred=pred, correct=(pred==d.true_option.astype(str).str.strip().str.upper())&ok)
    return d.set_index("messages_id")
F = {"fo":load(a.frozen_orig),"fr":load(a.frozen_rev),"ho":load(a.hi_orig),"hr":load(a.hi_rev)}
ids = sorted(set.intersection(*[set(v.index) for v in F.values()]) & set(idx.messages_id))
print("questions in all four files:", len(ids), "of", len(idx))
q = idx.set_index("messages_id").loc[ids]
pat = pd.factorize(q[pc])[0]; P = pat.max()+1
nopt = q[nc].values if nc else F["fo"].loc[ids,"n_options"].values
acc_f = (F["fo"].loc[ids,"correct"].values.astype(float)+F["fr"].loc[ids,"correct"].values.astype(float))/2
acc_h = (F["ho"].loc[ids,"correct"].values.astype(float)+F["hr"].loc[ids,"correct"].values.astype(float))/2
chg = np.r_[ (F["fo"].loc[ids,"pred"].values!=F["ho"].loc[ids,"pred"].values).astype(float)[None],
             (F["fr"].loc[ids,"pred"].values!=F["hr"].loc[ids,"pred"].values).astype(float)[None]].mean(0)
rng = np.random.default_rng(a.seed)
members = [np.where(pat==p)[0] for p in range(P)]
def stat(sel, vec):
    return vec[sel].mean()*100 if len(sel) else np.nan
strata = {"all":np.ones(len(ids),bool),"2-option":nopt==2,"4-option only":nopt==4}
rows=[]
draws = [np.concatenate([members[i] for i in rng.integers(0,P,P)]) for _ in range(a.boot)]
for name,m in strata.items():
    for lab,vec in [("frozen (256*28*28)",acc_f),("higher (512*28*28)",acc_h),("difference (higher - frozen)",acc_h-acc_f),("answers changed",chg)]:
        v = vec*m  # mask by weighting
        def s(sel): 
            mm = m[sel]; return (vec[sel][mm].mean()*100) if mm.any() else np.nan
        est = s(np.arange(len(ids)))
        bs = np.array([s(d) for d in draws]); lo,hi = np.nanpercentile(bs,[2.5,97.5])
        rows.append({"stratum":name,"measure":lab,"n_questions":int(m.sum()),"estimate_pct":round(est,2),"ci_lo":round(lo,2),"ci_hi":round(hi,2)})
r = pd.DataFrame(rows); r.to_csv(out/"resolution_check.csv", index=False); print(r.to_string(index=False))
