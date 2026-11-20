"""
03_run_inference.py  --  Step 3 of the MIMICEchoQA analysis plan  (Qwen2.5-VL-7B-Instruct)

TWO MODES
  --mode smoke : technical smoke test.  Uses a generic DUMMY question (NOT a benchmark question)
                 with real frames, runs conditions A/B/C on 2 examples, and reports speed.
                 Nothing from the benchmark questions is used, so no benchmark prediction is produced.
  --mode run   : benchmark inference.  Only use AFTER the prompt/config is frozen.

Conditions (plan, Section 3):  A = text only | B = midpoint frame (f4) | C = eight frames (f0..f7)
Condition D (mismatched clip) needs the Step-6 pairing file and is NOT included here yet.

Decoding (plan, Step 3): greedy (do_sample=False), max_new_tokens=16, one answer per example.
Parsing  (plan, Step 3): only a standalone A/B/C/D (capitalisation / trailing punctuation allowed);
                         missing or ambiguous answers count as incorrect and are reported separately.

PROMPT MODES
  adaptive (default): same wording as the plan, but lists ONLY the options that exist
                      (yes/no questions -> A and B) and says "Return only one letter: A or B."
                      For four-option questions this is identical to the plan prompt.
  original          : the plan's prompt verbatim (always lists A-D, even when C/D are empty).

Kaggle example (add --model llava for LLaVA-OneVision):
  !python 03_run_inference.py --mode smoke
  !python 03_run_inference.py --mode run --conditions A B C --out /kaggle/working/predictions_qwen.csv
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

LETTERS = ["A", "B", "C", "D"]
MODEL_ID_DEFAULT = "Qwen/Qwen2.5-VL-7B-Instruct"
LOG_FIELDS = ["messages_id", "model_name", "model_revision", "condition", "n_options", "true_option",
              "prediction_raw", "prediction_parsed", "is_correct", "parse_status",
              "video_path_or_hash", "donor_messages_id", "run_config_id", "timestamp", "latency_s"]


# ---------------------------------------------------------------- prompt and parsing
def clean(x):
    return "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip()


def available_letters(row):
    return [L for L in LETTERS if clean(row.get(f"option_{L}"))]


def letters_phrase(letters):
    if len(letters) == 2:
        return f"{letters[0]} or {letters[1]}"
    return ", ".join(letters[:-1]) + f", or {letters[-1]}"


def build_prompt(question, options, mode="adaptive"):
    """options: dict {'A': text, ...}.  Wording follows the plan's fixed prompt."""
    head = "Select the best answer to the following echocardiography question.\n\n"
    lines = [f"Question: {question}"]
    if mode == "original":
        for L in LETTERS:
            lines.append(f"{L}. {options.get(L, '')}")
        tail = "Return only one letter: A, B, C, or D."
    else:
        letters = [L for L in LETTERS if options.get(L)]
        for L in letters:
            lines.append(f"{L}. {options[L]}")
        tail = f"Return only one letter: {letters_phrase(letters)}."
    return head + "\n".join(lines) + "\n\n" + tail


def parse_answer(text, letters):
    """Return (letter or None, status). Standalone letter only; trailing punctuation allowed."""
    t = (text or "").strip()
    if not t:
        return None, "empty"
    m = re.fullmatch(r"([A-Da-d])[\.\)\!]?", t)
    if not m:
        return None, "unparseable"
    L = m.group(1).upper()
    if L not in letters:
        return L, "out_of_range"
    return L, "ok"


# ---------------------------------------------------------------- file discovery
def find_one(pattern, root="/kaggle/input"):
    hits = glob.glob(os.path.join(root, "**", pattern), recursive=True)
    return sorted(hits)[0] if hits else None


def build_frame_map(root):
    """messages_id -> folder that contains f0.jpg..f7.jpg"""
    fm = {}
    for p in glob.glob(os.path.join(root, "**", "f4.jpg"), recursive=True):
        fm[Path(p).parent.name] = str(Path(p).parent)
    return fm


def load_images(folder, condition):
    from PIL import Image
    if condition == "A":
        return []
    names = ["f4.jpg"] if condition == "B" else [f"f{j}.jpg" for j in range(8)]
    return [Image.open(os.path.join(folder, n)).convert("RGB") for n in names]


# ---------------------------------------------------------------- model wrapper
def detect_revision(model_id):
    """Commit hash of the downloaded checkpoint, read from the Hugging Face cache."""
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_id == model_id and repo.repo_type == "model":
                revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
                if revs:
                    return revs[0].commit_hash
    except Exception:
        pass
    return None


class QwenRunner:
    def __init__(self, model_id, revision, load_4bit, max_pixels, min_pixels, max_memory=None):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        kw = dict(device_map="auto", attn_implementation="sdpa")
        if max_memory:
            kw["max_memory"] = max_memory
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            self.precision = "4bit-nf4 (compute fp16)"
        else:
            kw["torch_dtype"] = torch.float16
            self.precision = "float16"
        if revision:
            kw["revision"] = revision
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=min_pixels, max_pixels=max_pixels,
            **({"revision": revision} if revision else {}))
        self.revision = (revision or getattr(self.model.config, "_commit_hash", None)
                         or detect_revision(model_id) or "unknown")
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                         "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}

    def answer(self, prompt, images):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0]


class LlavaRunner:
    """LLaVA-OneVision-Qwen2-7B (HF format), library-default preprocessing.
    Note (library behaviour): a prompt with ONE image is split into anyres tiles by the model;
    a prompt with SEVERAL images (condition C) uses one tile per image. This is the model's own
    default and is left unchanged; it is recorded in the config."""

    def __init__(self, model_id, revision, load_4bit, max_memory=None):
        import torch
        import transformers
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        kw = dict(device_map="auto")
        if max_memory:
            kw["max_memory"] = max_memory
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            self.precision = "4bit-nf4 (compute fp16)"
        else:
            kw["torch_dtype"] = torch.float16
            self.precision = "float16"
        if revision:
            kw["revision"] = revision
        self.torch = torch
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, **({"revision": revision} if revision else {}))
        self.revision = (revision or getattr(self.model.config, "_commit_hash", None)
                         or detect_revision(model_id) or "unknown")
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                         "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                         "preprocessing": "library default (anyres for single image, one tile per image for multi-image)"}

    def answer(self, prompt, images):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        conv = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        # IMPORTANT: pass the frames as ONE nested list [[f0..f7]]. A flat list is treated by the
        # library as eight separate single-image prompts (each split into anyres tiles, ~42k tokens).
        inputs = self.processor(images=[images] if images else None, text=text, return_tensors="pt")
        inputs = inputs.to(self.model.device, self.torch.float16)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0]


class DryRunner:
    """No model: lets you test the whole pipeline (paths, prompt, parsing, logging) quickly."""
    precision, revision, versions = "none (dry run)", "dry-run", {}

    def answer(self, prompt, images):
        return "A"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "run"], required=True)
    ap.add_argument("--model", choices=["qwen", "llava"], default="qwen",
                    help="qwen = Qwen2.5-VL-7B-Instruct (primary) | llava = LLaVA-OneVision-Qwen2-7B")
    ap.add_argument("--model_id", default=None, help="override the Hugging Face model id")
    ap.add_argument("--revision", default=None, help="exact HF commit hash (record it for the paper)")
    ap.add_argument("--load_in_4bit", action="store_true", help="use if the model does not fit in GPU memory")
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28, help="per-image pixel cap (recorded)")
    ap.add_argument("--min_pixels", type=int, default=64 * 28 * 28)
    ap.add_argument("--max_memory_gb", type=float, nargs="+", default=None,
                    help="per-GPU weight budget in GiB, e.g. --max_memory_gb 8 14 (spreads the model "
                         "so each GPU keeps room for attention). LLaVA default on 2 GPUs: 8 14")
    ap.add_argument("--efficient_attn", action="store_true",
                    help="avoid the GQA path in SDPA so PyTorch can use its memory-efficient attention kernel "
                         "on T4 GPUs (otherwise it falls back to the 'math' kernel and needs many GiB). "
                         "Always on for --model llava.")
    ap.add_argument("--no_math_sdp", action="store_true",
                    help="disable PyTorch's memory-hungry 'math' attention kernel (saves several GiB on long "
                         "8-image prompts); use if you hit CUDA out-of-memory in attention")
    ap.add_argument("--prompt_mode", choices=["adaptive", "original"], default="adaptive")
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C", "D"],
                    help="D = mismatched frames (Qwen only; needs mismatch_pairs.csv from 03a_make_mismatch_pairs.py)")
    ap.add_argument("--pairs", default=None, help="mismatch_pairs.csv (auto-found on Kaggle)")
    ap.add_argument("--index", default=None, help="dataset_index.parquet (auto-found on Kaggle)")
    ap.add_argument("--manifest", default=None, help="sampling_manifest.csv (auto-found on Kaggle)")
    ap.add_argument("--frames_root", default="/kaggle/input")
    ap.add_argument("--out", default=None, help="default: /kaggle/working/predictions_<model>.csv")
    ap.add_argument("--smoke_log", default=None, help="default: /kaggle/working/smoke_test_log_<model>.csv")
    ap.add_argument("--limit", type=int, default=None, help="(run mode) only first N records, for debugging")
    ap.add_argument("--dry_run", action="store_true", help="skip the model; test the pipeline only")
    args = ap.parse_args()

    frame_map = build_frame_map(args.frames_root)
    print(f"Found frame folders for {len(frame_map)} records")
    if not frame_map:
        sys.exit("No frames found. Check --frames_root.")

    default_ids = {"qwen": MODEL_ID_DEFAULT, "llava": "llava-hf/llava-onevision-qwen2-7b-ov-hf"}
    args.model_id = args.model_id or default_ids[args.model]
    args.out = args.out or f"/kaggle/working/predictions_{args.model}.csv"
    args.smoke_log = args.smoke_log or f"/kaggle/working/smoke_test_log_{args.model}.csv"
    max_memory = None
    args.efficient_attn = args.efficient_attn or args.model == "llava"
    if args.efficient_attn and not args.dry_run:
        # Mathematically identical attention; only the kernel choice changes (keys/values are repeated
        # explicitly instead of using enable_gqa, which has no memory-efficient kernel on T4).
        import transformers.integrations.sdpa_attention as _sa
        _sa.use_gqa_in_sdpa = lambda *a, **k: False
        print("SDPA: GQA path disabled (explicit repeat_kv) so the memory-efficient kernel can be used")
    if not args.dry_run:
        import torch
        if args.no_math_sdp:
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            print("SDPA math kernel disabled (memory-efficient kernel only)")
        gb = args.max_memory_gb
        if gb is None and args.model == "llava" and torch.cuda.device_count() >= 2:
            gb = [8, 14]
        if gb:
            max_memory = {i: f"{g}GiB" for i, g in enumerate(gb)}
            print(f"GPU weight budget: {max_memory}")
    if args.dry_run:
        runner = DryRunner()
    elif args.model == "qwen":
        runner = QwenRunner(args.model_id, args.revision, args.load_in_4bit, args.max_pixels, args.min_pixels,
                            max_memory)
    else:
        runner = LlavaRunner(args.model_id, args.revision, args.load_in_4bit, max_memory)
    print(f"Model loaded | precision: {runner.precision} | revision: {runner.revision}")

    config = {"model_id": args.model_id, "revision": runner.revision, "precision": runner.precision,
              "prompt_mode": args.prompt_mode, "max_new_tokens": 16, "do_sample": False,
              "gpu_weight_budget": max_memory,
              "no_math_sdp": args.no_math_sdp,
              "efficient_attn": args.efficient_attn,
              "max_pixels": args.max_pixels if args.model == "qwen" else None,
              "min_pixels": args.min_pixels if args.model == "qwen" else None,
              "frames": "B=f4, C=f0..f7",
              "versions": runner.versions}
    run_config_id = hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    config["run_config_id"] = run_config_id

    # ---------------- smoke test: dummy question, no benchmark text ----------------
    if args.mode == "smoke":
        dummy_q = "What kind of image is shown?"
        dummy_opts = {"A": "A photograph of a landscape", "B": "A cardiac ultrasound",
                      "C": "A chest X-ray", "D": "A handwritten note"}
        prompt = build_prompt(dummy_q, dummy_opts, args.prompt_mode)
        print("\nSmoke-test prompt:\n" + prompt + "\n")
        ids = sorted(frame_map)[:2]
        rows = []
        for mid in ids:
            for cond in ["A", "B", "C"]:
                imgs = load_images(frame_map[mid], cond)
                t0 = time.time()
                raw = runner.answer(prompt, imgs)
                dt = time.time() - t0
                rows.append({"condition": cond, "latency_s": round(dt, 2), "raw_output": raw.strip()})
                print(f"{cond}: {dt:6.1f}s  output={raw.strip()!r}")
        df = pd.DataFrame(rows)
        df.to_csv(args.smoke_log, index=False)
        # first call includes warm-up; use the second example for speed
        warm = df.iloc[3:]
        print("\nLatency per call after warm-up (seconds):")
        print(warm.set_index("condition")["latency_s"].to_string())
        t = warm.set_index("condition")["latency_s"].to_dict()
        qwen_total = 622 * (t["A"] + t["B"] + 2 * t["C"])     # A, B, C, D
        llava_total = 622 * (t["A"] + t["B"] + t["C"])        # A, B, C (assumes similar speed)
        print(f"\nRough total GPU time at this speed: Qwen A-D about {qwen_total / 3600:.1f} h, "
              f"LLaVA A-C about {llava_total / 3600:.1f} h (LLaVA speed is an assumption).")
        print(f"Saved {args.smoke_log}. This smoke test produced no benchmark predictions.")
        return

    # ---------------- benchmark run ----------------
    index_path = args.index or find_one("dataset_index.parquet")
    manifest_path = args.manifest or find_one("sampling_manifest.csv")
    if not index_path:
        sys.exit("dataset_index.parquet not found; pass --index.")
    df = pd.read_parquet(index_path)
    df = df[df["video_exists"]].sort_values("messages_id").reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    hashes = {}
    if manifest_path:
        m = pd.read_csv(manifest_path)
        hashes = dict(zip(m["messages_id"], m.get("sha256_f4", [""] * len(m))))

    done = set()
    if os.path.exists(args.out):
        old = pd.read_csv(args.out, usecols=["messages_id", "condition"])
        done = set(zip(old["messages_id"], old["condition"]))
        print(f"Resuming: {len(done)} predictions already saved")
    else:
        pd.DataFrame(columns=LOG_FIELDS).to_csv(args.out, index=False)
    Path(args.out).with_suffix(".config.json").write_text(json.dumps(config, indent=2))

    pairs = {}
    if "D" in args.conditions:
        if args.model != "qwen":
            sys.exit("Condition D is run for the primary model (Qwen) only.")
        pp = args.pairs or find_one("mismatch_pairs.csv")
        if not pp:
            sys.exit("mismatch_pairs.csv not found; run 03a_make_mismatch_pairs.py and upload it, or pass --pairs.")
        pdf = pd.read_csv(pp).fillna("")
        pairs = dict(zip(pdf["messages_id"], pdf["donor_messages_id"]))

    n = len(df)
    for i, r in df.iterrows():
        mid = r["messages_id"]
        if mid not in frame_map:
            print(f"[{i + 1}/{n}] no frames for {mid}, skipped")
            continue
        letters = available_letters(r)
        options = {L: clean(r.get(f"option_{L}")) for L in LETTERS}
        prompt = build_prompt(clean(r["question"]), options, args.prompt_mode)
        for cond in args.conditions:
            if (mid, cond) in done:
                continue
            donor = ""
            if cond == "D":
                donor = pairs.get(mid, "")
                if not donor or donor not in frame_map:
                    continue                                   # unmatched record: documented in 03a output
                imgs = load_images(frame_map[donor], "C")      # eight frames of ANOTHER patient
            else:
                imgs = load_images(frame_map[mid], cond)
            t0 = time.time()
            raw = runner.answer(prompt, imgs)
            dt = time.time() - t0
            parsed, status = parse_answer(raw, letters)
            row = {"messages_id": mid, "model_name": args.model_id, "model_revision": runner.revision,
                   "condition": cond, "n_options": len(letters), "true_option": r["correct_option"],
                   "prediction_raw": raw.strip(), "prediction_parsed": parsed or "",
                   "is_correct": int(status == "ok" and parsed == r["correct_option"]),
                   "parse_status": status, "video_path_or_hash": hashes.get(mid, ""),
                   "donor_messages_id": donor,
                   "run_config_id": run_config_id,
                   "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                   "latency_s": round(dt, 2)}
            pd.DataFrame([row], columns=LOG_FIELDS).to_csv(args.out, mode="a", header=False, index=False)
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"[{i + 1}/{n}] done")
    print(f"Finished. Predictions in {args.out}")


if __name__ == "__main__":
    main()
