"""Run 03_run_inference.py once per option-ordering index, resuming safely (use on Kaggle).

Why a wrapper: 03_run_inference.py takes ONE index file per call. Dr. Ye asked for every ordering, so this
script calls it for each dataset_index_perm_*.parquet (22 files), one output CSV per ordering, and:
  - skips orderings already finished (a '<out>.done' marker is written only after a clean finish),
  - resumes a half-finished ordering (03_run_inference.py itself skips answers already saved),
  - stops cleanly before the Kaggle time limit (--max_hours) so you can start the next session,
  - never changes any frozen setting: prompt, decoding, resolution all come from 03_run_inference.py defaults.

Kaggle example (one session per model; conditions as approved by Dr. Ye):
  !python 03d_run_permutations.py --model qwen  --conditions A C D --index_dir /kaggle/input/<perm-dataset> --out_dir /kaggle/working/perm_qwen  --max_hours 10
  !python 03d_run_permutations.py --model llava --conditions A C   --index_dir /kaggle/input/<perm-dataset> --out_dir /kaggle/working/perm_llava --max_hours 10
Estimate the time first (laptop or Kaggle):
  python 03d_run_permutations.py --estimate_from predictions_qwen.csv --conditions A C D
Extra flags for 03_run_inference.py go after '--', e.g.  ... --max_hours 10 -- --dry_run
"""
import argparse, glob, os, subprocess, sys, time
from pathlib import Path


def estimate(path, conds, n_files=22, per_file=321):
    import pandas as pd
    d = pd.read_csv(path)
    n_prev = d["messages_id"].nunique()
    sec = 0.0
    for c in conds:
        s = d[d["condition"] == c]["latency_s"]
        if len(s) == 0:
            print(f"  (no earlier rows for condition {c}; cannot include it)"); continue
        mean_per_answer = s.sum() / len(s)
        sec += mean_per_answer * per_file * n_files
        print(f"  condition {c}: mean {s.mean():.2f}s, median {s.median():.2f}s per answer")
    print(f"Estimated GPU time for {n_files} orderings x ~{per_file} questions x conditions {conds}: {sec/3600:.1f} hours "
          f"(rough; model loading adds a few minutes per ordering)")


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--model", choices=["qwen", "llava"])
    ap.add_argument("--conditions", nargs="+", default=["A", "C"], choices=["A", "B", "C", "D"])
    ap.add_argument("--index_dir")
    ap.add_argument("--out_dir")
    ap.add_argument("--script", default="03_run_inference.py")
    ap.add_argument("--max_hours", type=float, default=10.0, help="do not start a new ordering if it may not finish in time")
    ap.add_argument("--estimate_from", default=None, help="an earlier predictions CSV; prints a time estimate and exits")
    ap.add_argument("--only", nargs="*", default=None, help="run only these ordering ids, e.g. 0132 0213")
    a, extra = ap.parse_known_args()
    extra = [e for e in extra if e != "--"]

    if a.estimate_from:
        estimate(a.estimate_from, a.conditions); return
    if not (a.model and a.index_dir and a.out_dir):
        sys.exit("--model, --index_dir and --out_dir are required (or use --estimate_from).")
    files = sorted(glob.glob(os.path.join(a.index_dir, "**", "dataset_index_perm_*.parquet"), recursive=True))
    if a.only:
        files = [f for f in files if any(f"perm_{o}.parquet" in f for o in a.only)]
    if not files:
        sys.exit(f"No dataset_index_perm_*.parquet found under {a.index_dir}")
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} ordering files | model {a.model} | conditions {a.conditions} | budget {a.max_hours} h")

    t_start = time.time(); last = 0.0; finished = 0; skipped = 0
    for k, f in enumerate(files, 1):
        pid = Path(f).stem.replace("dataset_index_perm_", "")
        out = os.path.join(a.out_dir, f"predictions_{a.model}_perm_{pid}.csv")
        if os.path.exists(out + ".done"):
            skipped += 1; continue
        elapsed = (time.time() - t_start) / 3600
        if last and elapsed + 1.15 * last / 3600 > a.max_hours:
            print(f"Stopping before ordering {pid}: {elapsed:.1f} h used, last ordering took {last/60:.0f} min. "
                  f"Start a new session and rerun the same command; finished orderings are skipped.")
            break
        print(f"\n=== [{k}/{len(files)}] ordering {pid} ===", flush=True)
        cmd = [sys.executable, a.script, "--mode", "run", "--model", a.model, "--index", f,
               "--conditions", *a.conditions, "--out", out, *extra]
        t0 = time.time()
        rc = subprocess.run(cmd).returncode
        last = time.time() - t0
        if rc != 0:
            sys.exit(f"03_run_inference.py failed (exit {rc}) on ordering {pid}. Fix/rerun; finished orderings are kept.")
        Path(out + ".done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        finished += 1
        print(f"ordering {pid} finished in {last/60:.1f} min", flush=True)
    todo = sum(1 for f in files if not os.path.exists(os.path.join(
        a.out_dir, f"predictions_{a.model}_perm_{Path(f).stem.replace('dataset_index_perm_', '')}.csv.done")))
    print(f"\nThis session: {finished} finished, {skipped} already done earlier, {todo} orderings still to do.")


if __name__ == "__main__":
    main()