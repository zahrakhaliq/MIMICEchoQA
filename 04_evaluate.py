"""
04_evaluate.py  --  evaluation for the MIMICEchoQA analysis plan (no model is run here)

Run only on the FINAL frozen predictions:
  python 04_evaluate.py
Quick test:
  python 04_evaluate.py --B 200 --out_dir eval_test

Inputs : predictions/predictions_qwen.csv, predictions/predictions_llava.csv,
         results/dataset_index.parquet, results/mismatch_pairs.csv
Outputs: eval_results/ (report.txt, accuracy_table.csv, comparison_table.csv, structure_table_<model>.csv,
         parse_status.csv, review_sample_qwen.csv, eval_config.json)

Plan (Dr. Ye's reply): patient-clustered paired bootstrap = primary CI (patients resampled with all their
records and all conditions); record-level bootstrap = sensitivity; exact McNemar + Holm = supplementary
(Holm over the two prespecified Qwen comparisons, C vs A and C vs B).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

COMPARISONS = {
    "qwen": [("A", "C"), ("B", "C"), ("A", "B"), ("C", "D"), ("A", "D")],   # (reference, other)
    "llava": [("A", "C"), ("B", "C"), ("A", "B")],
}
PRESPECIFIED = {("qwen", "A", "C"), ("qwen", "B", "C")}
N_REVIEW = [("A_right_C_wrong", 20), ("A_wrong_C_right", 20), ("A_wrong_C_wrong_answer_changed", 10),
            ("A_right_C_right", 10), ("C_right_D_different_answer", 10)]


# ------------------------------------------------------------------ helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2 * tail) / (2 ** n))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def bootstrap(df, conds, B, seed, clustered):
    """Returns point estimates (per condition) and B bootstrap accuracies (B x conditions).
    clustered=True resamples patients (with all their records); False resamples records."""
    if clustered:
        grp = df.groupby("patient_id")
        S = grp[conds].sum().to_numpy(dtype=float)
        N = grp.size().to_numpy(dtype=float)
    else:
        S = df[conds].to_numpy(dtype=float)
        N = np.ones(len(df))
    P = len(N)
    rng = np.random.default_rng(seed)
    accs = np.empty((B, len(conds)))
    step = 500
    for start in range(0, B, step):
        m = min(step, B - start)
        draw = rng.integers(0, P, size=(m, P))
        accs[start:start + m] = S[draw].sum(axis=1) / N[draw].sum(axis=1)[:, None]
    return S.sum(axis=0) / N.sum(), accs


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def family(model, c0, c1):
    if (model, c0, c1) in PRESPECIFIED:
        return "prespecified"
    return "replication" if model == "llava" else "exploratory"


def pct(x):
    return f"{100 * x:.1f}"


# ------------------------------------------------------------------ loading
def load_model(path, base):
    p = pd.read_csv(path, dtype={"messages_id": str, "donor_messages_id": str})
    p["prediction_parsed"] = p["prediction_parsed"].fillna("")
    # unparseable / out-of-range answers count as incorrect
    p["correct"] = ((p.parse_status == "ok") & (p.prediction_parsed == p.true_option)).astype(int)
    mismatch_flag = int((p.correct != p.is_correct).sum())
    conds = sorted(p.condition.unique())
    wide = p.pivot(index="messages_id", columns="condition", values="correct").reset_index()
    pred = p.pivot(index="messages_id", columns="condition", values="prediction_parsed").add_prefix("pred_").reset_index()
    df = base.merge(wide, on="messages_id").merge(pred, on="messages_id")
    if "D" in conds:
        donor = p[p.condition == "D"][["messages_id", "donor_messages_id"]]
        df = df.merge(donor, on="messages_id", how="left")
    chk = p.drop_duplicates("messages_id").merge(
        base[["messages_id", "correct_option", "n_options"]], on="messages_id", suffixes=("", "_idx"))
    label_mismatch = int(((chk.true_option != chk.correct_option) | (chk.n_options != chk.n_options_idx)).sum())
    return {"df": df, "conds": conds, "p": p, "is_correct_mismatch": mismatch_flag,
            "label_mismatch": label_mismatch}


# ------------------------------------------------------------------ analysis
def run_model(name, df, conds, B, seed):
    subsets = {"all": df,
               "two_option": df[df.n_options == 2],
               "three_or_four_option": df[df.n_options >= 3]}
    if "D" in conds:
        subsets["exact_view_only"] = df[df.match_level == "exact_view"]
    acc_rows, cmp_rows = [], []
    for sname, sub in subsets.items():
        if len(sub) == 0:
            continue
        _, ac_c = bootstrap(sub, conds, B, seed, True)
        _, ac_r = bootstrap(sub, conds, B, seed + 1, False)
        chance = float((1.0 / sub.n_options).mean())
        for j, c in enumerate(conds):
            lo, hi = ci(ac_c[:, j])
            lo2, hi2 = ci(ac_r[:, j])
            acc_rows.append({"model": name, "subset": sname, "condition": c, "n_records": len(sub),
                             "n_patients": sub.patient_id.nunique(), "n_correct": int(sub[c].sum()),
                             "accuracy": float(sub[c].mean()), "ci_lo_patient_boot": lo, "ci_hi_patient_boot": hi,
                             "ci_lo_record_boot": lo2, "ci_hi_record_boot": hi2, "chance": chance})
        for c0, c1 in COMPARISONS[name]:
            if c0 not in conds or c1 not in conds:
                continue
            if sname == "exact_view_only" and "D" not in (c0, c1):
                continue
            j0, j1 = conds.index(c0), conds.index(c1)
            d_c = ac_c[:, j1] - ac_c[:, j0]
            d_r = ac_r[:, j1] - ac_r[:, j0]
            x, y = sub[c0], sub[c1]
            b = int(((x == 1) & (y == 0)).sum())      # reference right -> other wrong
            c = int(((x == 0) & (y == 1)).sum())      # reference wrong -> other right
            lo, hi = ci(d_c)
            lo2, hi2 = ci(d_r)
            changed = float((sub[f"pred_{c0}"] != sub[f"pred_{c1}"]).mean())
            cmp_rows.append({"model": name, "subset": sname, "comparison": f"{c1} vs {c0}",
                             "family": family(name, c0, c1), "n_records": len(sub),
                             "acc_reference": float(x.mean()), "acc_other": float(y.mean()),
                             "diff_pp": 100 * float(y.mean() - x.mean()),
                             "ci_lo_patient_boot_pp": 100 * lo, "ci_hi_patient_boot_pp": 100 * hi,
                             "ci_lo_record_boot_pp": 100 * lo2, "ci_hi_record_boot_pp": 100 * hi2,
                             "reference_right_other_wrong": b, "reference_wrong_other_right": c,
                             "both_right": int(((x == 1) & (y == 1)).sum()),
                             "both_wrong": int(((x == 0) & (y == 0)).sum()),
                             "mcnemar_exact_p": mcnemar_exact(b, c), "holm_p": np.nan,
                             "pct_answers_changed": 100 * changed})
    # Holm over the prespecified comparisons on the full sample
    idxs = [i for i, r in enumerate(cmp_rows) if r["family"] == "prespecified" and r["subset"] == "all"]
    if idxs:
        adj = holm(np.array([cmp_rows[i]["mcnemar_exact_p"] for i in idxs]))
        for i, a in zip(idxs, adj):
            cmp_rows[i]["holm_p"] = float(a)
    return acc_rows, cmp_rows


def structure_table(df, conds):
    rows = []
    for s, g in df.groupby("structure"):
        r = {"structure": s, "n": len(g)}
        for c in conds:
            r[f"acc_{c}"] = round(float(g[c].mean()), 3)
        if "A" in conds and "C" in conds:
            r["C_minus_A"] = round(float(g["C"].mean() - g["A"].mean()), 3)
            r["A_right_C_wrong"] = int(((g.A == 1) & (g.C == 0)).sum())
            r["A_wrong_C_right"] = int(((g.A == 0) & (g.C == 1)).sum())
        rows.append(r)
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def review_sample(q, llava, seed):
    rng = np.random.default_rng(seed + 7)
    cats = {
        "A_right_C_wrong": q[(q.A == 1) & (q.C == 0)],
        "A_wrong_C_right": q[(q.A == 0) & (q.C == 1)],
        "A_wrong_C_wrong_answer_changed": q[(q.A == 0) & (q.C == 0) & (q.pred_A != q.pred_C)],
        "A_right_C_right": q[(q.A == 1) & (q.C == 1)],
        "C_right_D_different_answer": q[(q.C == 1) & (q.pred_C != q.pred_D)],
    }
    taken, parts = set(), []
    for cat, n in N_REVIEW:
        pool = cats[cat][~cats[cat].messages_id.isin(taken)]
        k = min(n, len(pool))
        pick = pool.iloc[rng.choice(len(pool), size=k, replace=False)] if k else pool.iloc[0:0]
        pick = pick.assign(category=cat)
        taken.update(pick.messages_id)
        parts.append(pick)
    s = pd.concat(parts)
    lv = llava[["messages_id", "pred_A", "pred_B", "pred_C"]].add_prefix("llava_").rename(
        columns={"llava_messages_id": "messages_id"})
    s = s.merge(lv, on="messages_id", how="left")
    s["reviewer_label"] = ""
    s["reviewer_notes"] = ""
    cols = ["category", "messages_id", "patient_id", "structure", "view", "n_options", "question",
            "option_A", "option_B", "option_C", "option_D", "correct_option",
            "pred_A", "pred_B", "pred_C", "pred_D", "donor_messages_id",
            "llava_pred_A", "llava_pred_B", "llava_pred_C", "video_rel", "reviewer_label", "reviewer_notes"]
    return s[cols]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", default="predictions")
    ap.add_argument("--index", default="results/dataset_index.parquet")
    ap.add_argument("--pairs", default="results/mismatch_pairs.csv")
    ap.add_argument("--out_dir", default="eval_results")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261021)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    index_df = pd.read_parquet(args.index)
    index_df["messages_id"] = index_df["messages_id"].astype(str)
    pairs = pd.read_csv(args.pairs, dtype=str)[["messages_id", "match_level"]]
    base = index_df.merge(pairs, on="messages_id", how="left")

    files = {"qwen": Path(args.pred_dir) / "predictions_qwen.csv",
             "llava": Path(args.pred_dir) / "predictions_llava.csv"}
    for f in files.values():
        if not f.exists():
            raise SystemExit(f"Missing file: {f}")
    models = {k: load_model(v, base) for k, v in files.items()}

    L = []
    # ---- sample description
    L.append("=== SAMPLE DESCRIPTION ===")
    pat = base.groupby("patient_id").size()
    L.append(f"records: {len(base)} | unique patients: {len(pat)} | patients with >1 record: "
             f"{int((pat > 1).sum())} (max {int(pat.max())} records)")
    L.append(f"records by number of options: {base.n_options.value_counts().sort_index().to_dict()}")
    chance_all = float((1.0 / base.n_options).mean())
    chance_two = float((1.0 / base[base.n_options == 2].n_options).mean())
    chance_multi = float((1.0 / base[base.n_options >= 3].n_options).mean())
    L.append(f"uniform-random chance: overall {pct(chance_all)}% | two-option {pct(chance_two)}% | "
             f"three/four-option {pct(chance_multi)}%")
    ext = base.video_rel.str.extract(r"(p\d{8})", expand=False)
    L.append(f"patient id vs patient id parsed from video path: {int((ext != base.patient_id).sum())} mismatches")
    three = base[base.n_options == 3]
    for _, r in three.iterrows():
        res = {m: {c: int(d['df'][d['df'].messages_id == r.messages_id][c].iloc[0]) for c in d['conds']}
               for m, d in models.items()}
        L.append(f"three-option record: {r.messages_id} | structure: {r.structure} | view: {r.view} | "
                 f"correct (1=yes) per model/condition: {res}")
    for m, d in models.items():
        L.append(f"{m}: is_correct column differs from recomputed correctness in {d['is_correct_mismatch']} rows; "
                 f"label/n_options mismatch vs index in {d['label_mismatch']} records")

    # ---- parse status
    ps = pd.concat([d["p"].assign(model=m) for m, d in models.items()])
    ps = ps.groupby(["model", "condition", "parse_status"]).size().reset_index(name="n")
    ps.to_csv(out / "parse_status.csv", index=False)
    L.append("\n=== PARSE STATUS (non-ok answers count as incorrect) ===")
    L.append(ps.to_string(index=False))

    # ---- accuracy and comparisons
    acc_all, cmp_all = [], []
    for m, d in models.items():
        a, c = run_model(m, d["df"], d["conds"], args.B, args.seed)
        acc_all += a
        cmp_all += c
        structure_table(d["df"], d["conds"]).to_csv(out / f"structure_table_{m}.csv", index=False)
    acc = pd.DataFrame(acc_all)
    cmp_ = pd.DataFrame(cmp_all)
    acc.to_csv(out / "accuracy_table.csv", index=False)
    cmp_.to_csv(out / "comparison_table.csv", index=False)

    L.append(f"\n=== ACCURACY (95% CI: patient-clustered bootstrap, B={args.B}) ===")
    for (m, s), g in acc.groupby(["model", "subset"], sort=False):
        L.append(f"[{m} | {s} | n={int(g.n_records.iloc[0])}, patients={int(g.n_patients.iloc[0])}, "
                 f"chance={pct(g.chance.iloc[0])}%]")
        for _, r in g.iterrows():
            L.append(f"  {r.condition}: {pct(r.accuracy)}%  (CI {pct(r.ci_lo_patient_boot)} to "
                     f"{pct(r.ci_hi_patient_boot)}; record-level CI {pct(r.ci_lo_record_boot)} to "
                     f"{pct(r.ci_hi_record_boot)})")

    L.append("\n=== PAIRED COMPARISONS (difference = other minus reference, in percentage points) ===")
    for _, r in cmp_.iterrows():
        holm_txt = "" if pd.isna(r.holm_p) else f", Holm p={r.holm_p:.4f}"
        L.append(f"{r.model} | {r.subset} | {r.comparison} [{r.family}]: {r.diff_pp:+.1f} pp "
                 f"(patient-clustered CI {r.ci_lo_patient_boot_pp:+.1f} to {r.ci_hi_patient_boot_pp:+.1f}; "
                 f"record-level CI {r.ci_lo_record_boot_pp:+.1f} to {r.ci_hi_record_boot_pp:+.1f}) | "
                 f"ref right->other wrong={r.reference_right_other_wrong}, ref wrong->other right="
                 f"{r.reference_wrong_other_right} | McNemar exact p={r.mcnemar_exact_p:.4f}{holm_txt} | "
                 f"answers changed {r.pct_answers_changed:.1f}%")

    # ---- review sample
    if "D" in models["qwen"]["conds"]:
        rs = review_sample(models["qwen"]["df"], models["llava"]["df"], args.seed)
        rs.to_csv(out / "review_sample_qwen.csv", index=False)
        L.append(f"\n=== REVIEW SAMPLE (Qwen) === {len(rs)} cases saved to review_sample_qwen.csv "
                 f"({rs.category.value_counts().to_dict()})")

    cfg = {"B": args.B, "seed_patient_bootstrap": args.seed, "seed_record_bootstrap": args.seed + 1,
           "numpy": np.__version__, "pandas": pd.__version__,
           "sha256": {str(k): sha256(v) for k, v in {**files, "index": Path(args.index),
                                                     "pairs": Path(args.pairs)}.items()}}
    (out / "eval_config.json").write_text(json.dumps(cfg, indent=2))
    text = "\n".join(L)
    (out / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved everything to {out}/")


if __name__ == "__main__":
    main()