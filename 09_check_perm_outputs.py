import glob, os
import pandas as pd

for m in ["qwen", "llava"]:
    files = sorted(glob.glob(os.path.join("perm_" + m, "predictions_" + m + "_perm_*.csv")))
    print("\n" + m, ":", len(files), "files")
    for f in files:
        d = pd.read_csv(f)
        cond = d["condition"].value_counts().to_dict() if "condition" in d else "no condition column"
        ps = d["parse_status"].value_counts().to_dict() if "parse_status" in d else "no parse_status column"
        print(os.path.basename(f), len(d), cond, ps)
    print("columns:", list(d.columns))