"""
15_positive_control.py -- image-dependent positive control: "Is color Doppler visible?"

Purpose: show that the pipeline (frame extraction, preprocessing, prompt template, model call, scoring) transmits a
recognisable visual feature. Same models, same runner classes, same prompt template, same parsing as 03_run_inference.py.
Question (fixed): "Is color Doppler visible in the echocardiogram?"   A/B = Yes/No in BOTH orders (Yes first, No first).
Conditions: A = text only (identical prompt, no images; should be at chance), B = one frame (f4), C = eight frames.

STAGES
  chroma   (CPU, no model)  scan the extracted frames, measure how much saturated colour each clip contains and write
                            one row per clip (aggregate numbers only) + contact sheets of unclear clips for a manual look.
                            Use it to CHECK the labels you derive from the metadata (imaging mode), independent of the models.
  run      (GPU)            balanced sample from your labels file, both option orders, conditions A/B/C, one model.
  analyze  (CPU)            accuracy per model and condition with patient-clustered 95% CI (bootstrap, seed 20261102).

Kaggle:
  !python 15_positive_control.py --stage chroma --frames_root /kaggle/input --index <dataset_index.parquet>
  !python 15_positive_control.py --stage run --model qwen  --labels pc_labels.csv --index <dataset_index.parquet> --out /kaggle/working/pc_predictions_qwen.csv
  !python 15_positive_control.py --stage run --model llava --labels pc_labels.csv --index <dataset_index.parquet> --out /kaggle/working/pc_predictions_llava.csv
  !python 15_positive_control.py --stage analyze --pred /kaggle/working/pc_predictions_qwen.csv /kaggle/working/pc_predictions_llava.csv

pc_labels.csv columns: messages_id, label (yes/no = color Doppler visible), optional: source (how the label was obtained).
"""
import argparse, datetime, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("inf", HERE / "03_run_inference.py")
inf = importlib.util.module_from_spec(spec); spec.loader.exec_module(inf)

QUESTION = "Is color Doppler visible in the echocardiogram?"
ORDERS = {"yes_first": {"A": "Yes", "B": "No"}, "no_first": {"A": "No", "B": "Yes"}}
SEED_SAMPLE = 20261129
SEED_BOOT = 20261102


# ---------------------------------------------------------------- stage: chroma
def chroma_stage(a):
    from PIL import Image
    fm = inf.build_frame_map(a.frames_root)
    rows, unclear = [], []
    for mid, folder in sorted(fm.items()):
        fr = []
        for j in range(8):
            p = os.path.join(folder, f"f{j}.jpg")
            if not os.path.exists(p): continue
            im = Image.open(p).convert("RGB"); w, h = im.size
            hsv = np.asarray(im.convert("HSV")).astype(float) / 255.0
            rgb = np.asarray(im).astype(float) / 255.0
            sat, val = hsv[..., 1], hsv[..., 2]
            # saturated red/blue-like pixels (colour-flow overlay); grey-scale B-mode has ~none
            colour = (sat > 0.45) & (val > 0.25)
            fr.append(float(colour.mean()))
        if not fr: continue
        rows.append({"messages_id": mid, "width": w, "height": h, "n_frames": len(fr),
                     "colour_frac_max": max(fr), "colour_frac_median": float(np.median(fr))})
    d = pd.DataFrame(rows)
    out = Path(a.out or "pc_chroma.csv"); d.to_csv(out, index=False)
    print(f"{len(d)} clips scanned -> {out}")
    print("frame size summary (px):", d.groupby(["width", "height"]).size().to_dict())
    print("colour_frac_max quantiles:\n", d["colour_frac_max"].quantile([.05, .25, .5, .75, .9, .95, .99]).round(4).to_string())
    print("clips with colour_frac_max > 0.01 / 0.02 / 0.05:",
          [(d["colour_frac_max"] > t).sum() for t in (0.01, 0.02, 0.05)])
    # contact sheets of unclear clips (0.005-0.03) for a manual look (kept locally, never uploaded)
    unc = d[(d.colour_frac_max > 0.005) & (d.colour_frac_max < 0.03)].sample(frac=1, random_state=1).head(24)
    if len(unc):
        sheet = Image.new("RGB", (4 * 256, 6 * 256))
        for k, (_, r) in enumerate(unc.iterrows()):
            im = Image.open(os.path.join(fm[r.messages_id], "f4.jpg")).convert("RGB").resize((256, 256))
            sheet.paste(im, ((k % 4) * 256, (k // 4) * 256))
        sheet.save(out.with_suffix(".unclear_contact_sheet.jpg")); unc[["messages_id", "colour_frac_max"]].to_csv(out.with_suffix(".unclear_ids.csv"), index=False)
        print("wrote contact sheet of unclear clips (view it yourself; do not share)")


# ---------------------------------------------------------------- stage: run
def run_stage(a):
    lab = pd.read_csv(a.labels, dtype={"messages_id": str})
    lab["label"] = lab["label"].str.lower().str.strip()
    assert set(lab.label) <= {"yes", "no"}, "label must be yes or no"
    idx = pd.read_parquet(a.index); idx["messages_id"] = idx["messages_id"].astype(str)
    pid = "patient_id" if "patient_id" in idx.columns else None
    lab = lab.merge(idx[["messages_id"] + ([pid] if pid else [])], on="messages_id", how="left")
    n = min(a.n_per_class, int(lab.label.value_counts().min()))
    rng = np.random.default_rng(SEED_SAMPLE)
    samp = pd.concat([g.sample(n, random_state=int(rng.integers(1e9))) for _, g in lab.groupby("label")]).sort_values("messages_id")
    print(f"balanced sample: {n} yes + {n} no clips (of {lab.label.value_counts().to_dict()} available)")
    frame_map = inf.build_frame_map(a.frames_root)
    default_ids = {"qwen": inf.MODEL_ID_DEFAULT, "llava": "llava-hf/llava-onevision-qwen2-7b-ov-hf"}
    model_id = default_ids[a.model]
    if a.model == "llava":
        import transformers.integrations.sdpa_attention as _sa
        _sa.use_gqa_in_sdpa = lambda *x, **k: False
    if a.no_math_sdp and not a.dry_run:
        import torch
        torch.backends.cuda.enable_math_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(True)
        print("SDPA math kernel disabled (memory-efficient kernel only)")
    mm = None
    if a.model == "llava":
        import torch
        if torch.cuda.device_count() >= 2: mm = {0: "8GiB", 1: "14GiB"}
    if a.dry_run: runner = inf.DryRunner()
    elif a.model == "qwen": runner = inf.QwenRunner(model_id, a.revision, False, a.max_pixels, a.min_pixels, mm)
    else: runner = inf.LlavaRunner(model_id, a.revision, False, mm)
    cfg = {"model_id": model_id, "revision": runner.revision, "precision": runner.precision, "question": QUESTION,
           "orders": ORDERS, "conditions": a.conditions, "max_new_tokens": 16, "do_sample": False, "no_math_sdp": a.no_math_sdp,
           "max_pixels": a.max_pixels if a.model == "qwen" else None, "min_pixels": a.min_pixels if a.model == "qwen" else None,
           "frames": "B=f4, C=f0..f7 (same extraction as the main analysis)", "n_per_class": n, "seed_sample": SEED_SAMPLE,
           "versions": runner.versions}
    cfg["run_config_id"] = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]
    out = Path(a.out); out.with_suffix(".config.json").write_text(json.dumps(cfg, indent=2, default=str))
    samp.to_csv(out.with_suffix(".sample.csv"), index=False)
    # rendered prompts (identical wording for every condition; images are not part of the text)
    with open(out.with_suffix(".rendered_prompts.txt"), "w") as f:
        for o, opts in ORDERS.items():
            f.write(f"--- order {o} ---\n{inf.build_prompt(QUESTION, opts, 'adaptive')}\n\n")
        f.write("Images (conditions B, C) are passed as image placeholders BEFORE the text in one user turn; condition A has no images.\n")
    cols = ["messages_id", "patient_id", "label", "order", "condition", "true_option", "prediction_raw", "prediction_parsed", "correct", "parse_status", "run_config_id", "timestamp"]
    done = set()
    if out.exists():
        old = pd.read_csv(out, dtype={"messages_id": str}); done = set(zip(old.messages_id, old["order"], old.condition))
    else: pd.DataFrame(columns=cols).to_csv(out, index=False)
    for i, r in enumerate(samp.itertuples(), 1):
        mid = str(r.messages_id)
        if mid not in frame_map: print("no frames for a sampled clip, skipped"); continue
        for oname, opts in ORDERS.items():
            prompt = inf.build_prompt(QUESTION, opts, "adaptive")
            truth = "A" if opts["A"].lower() == r.label else "B"
            for cond in a.conditions:
                if (mid, oname, cond) in done: continue
                raw = runner.answer(prompt, inf.load_images(frame_map[mid], cond))
                parsed, status = inf.parse_answer(raw, ["A", "B"])
                row = {"messages_id": mid, "patient_id": getattr(r, "patient_id", ""), "label": r.label, "order": oname, "condition": cond,
                       "true_option": truth, "prediction_raw": raw.strip(), "prediction_parsed": parsed or "",
                       "correct": int(status == "ok" and parsed == truth), "parse_status": status,
                       "run_config_id": cfg["run_config_id"], "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
                pd.DataFrame([row], columns=cols).to_csv(out, mode="a", header=False, index=False)
        if i % 10 == 0 or i == len(samp): print(f"[{i}/{len(samp)}] clips done")


# ---------------------------------------------------------------- stage: analyze
def analyze_stage(a):
    parts = []
    for f in a.pred:
        d = pd.read_csv(f, dtype={"messages_id": str, "patient_id": str}); d["model"] = "qwen" if "qwen" in f.lower() else "llava"; parts.append(d)
    d = pd.concat(parts)
    rows = []
    for (m, c), g in d.groupby(["model", "condition"]):
        q = g.groupby("messages_id").agg(acc=("correct", "mean"), pid=("patient_id", "first"), lab=("label", "first"))
        pids = q.pid.fillna(q.index.to_series()).values; up = np.unique(pids); pos = {p: np.where(pids == p)[0] for p in up}
        rng = np.random.default_rng([SEED_BOOT, len(q), ord(c)])
        bs = []
        for _ in range(10000):
            ch = rng.choice(len(up), len(up)); ii = np.concatenate([pos[up[k]] for k in ch]); bs.append(q.acc.values[ii].mean())
        yes_rate = (g.assign(pred_yes=lambda x: np.where(x.prediction_parsed == x.true_option, x.label == "yes", x.label != "yes"))
                    .pred_yes.mean() * 100)
        rows.append({"model": m, "condition": c, "n_clips": len(q), "n_yes": int((q.lab == "yes").sum()), "n_no": int((q.lab == "no").sum()),
                     "accuracy_pct": 100 * q.acc.mean(), "ci_lo": 100 * np.percentile(bs, 2.5), "ci_hi": 100 * np.percentile(bs, 97.5),
                     "answered_yes_pct": yes_rate, "unparsed_pct": 100 * (g.parse_status != "ok").mean()})
    r = pd.DataFrame(rows); r.to_csv("pc_accuracy.csv", index=False); print(r.round(1).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["chroma", "run", "analyze"], required=True)
    ap.add_argument("--frames_root", default="/kaggle/input"); ap.add_argument("--index"); ap.add_argument("--labels")
    ap.add_argument("--model", choices=["qwen", "llava"], default="qwen"); ap.add_argument("--revision", default=None)
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28); ap.add_argument("--min_pixels", type=int, default=64 * 28 * 28)
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--n_per_class", type=int, default=100); ap.add_argument("--out", default=None)
    ap.add_argument("--pred", nargs="+"); ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_math_sdp", action="store_true", help="disable PyTorch's memory-hungry 'math' attention kernel (same as 03_run_inference.py)")
    a = ap.parse_args()
    {"chroma": chroma_stage, "run": run_stage, "analyze": analyze_stage}[a.stage](a)
