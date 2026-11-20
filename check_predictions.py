import pandas as pd


def check(path, expected_conds, expected_rows, pairs_file=None):
    d = pd.read_csv(path, dtype={"messages_id": str, "donor_messages_id": str})
    print("=" * 70)
    print(path)
    print(f"rows: {len(d)} (expected {expected_rows})")
    print("per condition:", d.groupby("condition").size().to_dict())
    print("unique records:", d.messages_id.nunique(), "(expected 622)")
    print("duplicates (record, condition):", d.duplicated(["messages_id", "condition"]).sum())
    print("conditions present:", sorted(d.condition.unique()), "(expected", expected_conds, ")")
    per = d.groupby("messages_id").condition.nunique()
    print("records with all conditions:", int((per == len(expected_conds)).sum()), "of", len(per))
    print("config ids:", d.run_config_id.nunique(), "| revisions:", d.model_revision.unique().tolist())
    print("model:", d.model_name.unique().tolist())
    print("\nparse_status by condition:")
    print(d.groupby(["condition", "parse_status"]).size().to_string())
    one = d.drop_duplicates("messages_id")
    print("\nn_options (per record):", one.n_options.value_counts().sort_index().to_dict())
    print("D without donor:", int(((d.condition == "D") & d.donor_messages_id.isna()).sum()),
          "| non-D with donor:", int(((d.condition != "D") & d.donor_messages_id.notna()).sum()))
    if pairs_file:
        p = pd.read_csv(pairs_file, dtype=str)
        m = d[d.condition == "D"][["messages_id", "donor_messages_id"]].merge(
            p[["messages_id", "donor_messages_id"]], on="messages_id", suffixes=("_pred", "_pairs"))
        diff = int((m.donor_messages_id_pred != m.donor_messages_id_pairs).sum())
        print(f"D donors that differ from mismatch_pairs.csv: {diff} of {len(m)}")
    return d


q = check("predictions/predictions_qwen.csv", ["A", "B", "C", "D"], 2488,
          pairs_file="results/mismatch_pairs.csv")
l = check("predictions/predictions_llava.csv", ["A", "B", "C"], 1866)

print("=" * 70)
print("same records in both files:", set(q.messages_id) == set(l.messages_id))