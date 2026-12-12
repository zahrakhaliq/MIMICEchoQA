"""
20_logprob_rerun.py -- Kaggle rerun that SAVES the log-probability of every answer letter (Dr. Ye, items 1, 2 and 5).

What it does (same prompt, decoding setup, frames, resolution and models as 03_run_inference.py, which is imported):
  * one forward pass per prompt; the log-probability of each available answer letter is read at the first answer token
    (no text is generated, so nothing is parsed);
  * answer-option orders = the cyclic rotations of the original order (4 for four-option, 3 for the three-option,
    2 for two-option questions), so every option appears in every position exactly once; rotation 0 is the original order;
  * conditions:  A text only | B one frame | C eight frames | G eight blank gray frames (RGB 128,128,128) of the same size as the
    clip's frames (blank-image control). Default: A C G.

Uses:  de-biased accuracy (mean log-probability of each option over positions), yes/no AUROC (log P(yes) - log P(no)),
       blank-image control (C vs G), consistency across orders.  Analysis script comes after the run.

Kaggle (two sessions, one per model; 03_run_inference.py must be in the same folder):
  !python 20_logprob_rerun.py --model qwen  --out /kaggle/working/logprob_qwen.csv
  !python 20_logprob_rerun.py --model llava --out /kaggle/working/logprob_llava.csv
Quick test on 3 questions:   !python 20_logprob_rerun.py --model qwen --limit 3 --out /kaggle/working/test_qwen.csv
Pipeline test without a model: add --dry_run.
The run resumes: rerun the same command and finished rows are skipped.

Extra models (Dr. Ye, item 6; same prompt, frames, rotations and readout):
  !python 20_logprob_rerun.py --model medgemma --out /kaggle/working/logprob_medgemma.csv   (google/medgemma-4b-it, bfloat16)
  !python 20_logprob_rerun.py --model qwen3vl  --out /kaggle/working/logprob_qwen3vl.csv    (Qwen/Qwen3-VL-8B-Instruct, float16)
  MedGemma is a gated model: accept its terms on Hugging Face and save your token as a Kaggle secret named HF_TOKEN.
  Always run first with --limit 3 and check letter_mass is close to 1 and top_token_is_letter is 1 (no NaN, no empty rows).
Rows per model: 1,885 prompts per condition (320 x 4 + 1 x 3 + 301 x 2); 3 conditions = 5,655 forward passes.
"""
import argparse, datetime, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("inf", str(here / "03_run_inference.py"))
inf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(inf)
LETTERS = inf.LETTERS
FIELDS = ["messages_id", "model_name", "model_revision", "condition", "rotation", "perm", "n_options", "true_orig",
          "true_letter", "logp_A", "logp_B", "logp_C", "logp_D", "letter_mass", "top_token_is_letter",
          "pred_letter", "is_correct", "run_config_id", "timestamp", "latency_s"]


class VLMRunner:
    """Generic runner (AutoModelForImageTextToText) for MedGemma-4B-it and Qwen3-VL. Used only by the extra-model runs."""

    def __init__(self, kind, model_id, revision, dtype_name, max_memory, max_pixels):
        import torch, transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor
        try:                                        # Kaggle secret for gated models
            from kaggle_secrets import UserSecretsClient
            os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
        except Exception:
            pass
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
        kw = dict(device_map="auto", torch_dtype=dt)
        if max_memory: kw["max_memory"] = max_memory
        if revision: kw["revision"] = revision
        self.torch, self.kind, self.dtype = torch, kind, dt
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()
        if kind == "medgemma":
            vt = getattr(self.model, "vision_tower", None) or getattr(getattr(self.model, "model", None), "vision_tower", None)
            vt.half()                                    # SigLIP in fp16: the T4 has no bf16 hardware, which is very slow
            orig, cache = vt.forward, {}
            def chunked(pixel_values=None, *args, **kwargs):
                pv = pixel_values.float()
                key = (tuple(pv.shape), round(float(pv.sum()), 3), round(float(pv.square().sum()), 3))
                if key in cache: return cache[key]       # same frames in the next rotation: reuse
                outs = [orig(pixel_values[i:i + 1].half(), *args, **kwargs) for i in range(pixel_values.shape[0])]
                o = outs[0]
                o.last_hidden_state = torch.cat([x.last_hidden_state for x in outs], 0).to(dt)
                if getattr(o, "pooler_output", None) is not None: o.pooler_output = torch.cat([x.pooler_output for x in outs], 0).to(dt)
                o.hidden_states = None; o.attentions = None
                if len(cache) >= 3: cache.pop(next(iter(cache)))
                cache[key] = o
                return o
            vt.forward = chunked
        self.processor = AutoProcessor.from_pretrained(model_id, **({"revision": revision} if revision else {}))
        if kind == "qwen3vl" and max_pixels:        # same idea as the Qwen2.5-VL pixel cap (here 32 x 32 pixels per token)
            ip = self.processor.image_processor
            try: ip.size = {"longest_edge": int(max_pixels), "shortest_edge": int(ip.size.get("shortest_edge", 65536))}
            except Exception: pass
        self.precision = dtype_name
        self.revision = (revision or getattr(self.model.config, "_commit_hash", None) or inf.detect_revision(model_id) or "unknown")
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                         "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


def make_runner(model, model_id, revision, load_in_4bit, max_pixels, min_pixels, max_memory_gb, dtype, dry_run):
    """Returns (runner, letter_ids, model_id, max_memory)."""
    ids = {"qwen": inf.MODEL_ID_DEFAULT, "llava": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
           "medgemma": "google/medgemma-4b-it", "qwen3vl": "Qwen/Qwen3-VL-8B-Instruct"}
    model_id = model_id or ids[model]
    max_memory = None
    if model == "llava" and not dry_run:     # same settings as 03_run_inference.py
        import transformers.integrations.sdpa_attention as _sa
        _sa.use_gqa_in_sdpa = lambda *x, **k: False
    if not dry_run:
        import torch
        gb = max_memory_gb
        if gb is None and model == "llava" and torch.cuda.device_count() >= 2: gb = [8, 14]
        if gb: max_memory = {i: f"{g}GiB" for i, g in enumerate(gb)}
    if dry_run:
        runner = inf.DryRunner(); runner.torch = None; return runner, [0, 1, 2, 3], model_id, max_memory
    if model == "qwen": runner = inf.QwenRunner(model_id, revision, load_in_4bit, max_pixels, min_pixels, max_memory)
    elif model == "llava": runner = inf.LlavaRunner(model_id, revision, load_in_4bit, max_memory)
    else:
        dtype = dtype or ("bf16" if model == "medgemma" else "fp16")
        runner = VLMRunner(model, model_id, revision, dtype, max_memory, 256 * 32 * 32 if model == "qwen3vl" else None)
    tok = runner.processor.tokenizer
    letter_ids = []
    for L in LETTERS:
        t = tok.encode(L, add_special_tokens=False)
        if len(t) != 1: sys.exit(f"letter {L} is not a single token: {t}")
        letter_ids.append(t[0])
    return runner, letter_ids, model_id, max_memory


def rotations(k):
    """perm[i] = ORIGINAL option index shown at position i. Rotation r shows original option (i + r) % k at position i."""
    return [tuple((i + r) % k for i in range(k)) for r in range(k)]


def load_images(folder, cond):
    from PIL import Image
    if cond == "A":
        return []
    if cond == "G":
        size = Image.open(os.path.join(folder, "f0.jpg")).size
        return [Image.new("RGB", size, (128, 128, 128)) for _ in range(8)]
    return inf.load_images(folder, cond)


def letter_logprobs(runner, kind, prompt, images, letter_ids):
    torch = runner.torch
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    msgs = [{"role": "user", "content": content}]
    if kind in ("qwen", "qwen3vl"):
        text = runner.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = runner.processor(text=[text], images=images or None, return_tensors="pt").to(runner.model.device)
    elif kind == "medgemma":
        text = runner.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = runner.processor(text=text, images=[images] if images else None, return_tensors="pt")
        inputs = inputs.to(runner.model.device, dtype=runner.dtype)
    else:
        text = runner.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inputs = runner.processor(images=[images] if images else None, text=text, return_tensors="pt")
        inputs = inputs.to(runner.model.device, torch.float16)
    with torch.no_grad():
        try:
            out = runner.model(**inputs, logits_to_keep=1)
        except TypeError:
            out = runner.model(**inputs)
    lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
    top = int(lp.argmax())
    return lp[letter_ids].cpu().numpy(), top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "llava", "medgemma", "qwen3vl"], required=True)
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default=None, help="extra models only (default: bf16 MedGemma, fp16 Qwen3-VL)")
    ap.add_argument("--model_id", default=None); ap.add_argument("--revision", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28); ap.add_argument("--min_pixels", type=int, default=64 * 28 * 28)
    ap.add_argument("--max_memory_gb", type=float, nargs="+", default=None)
    ap.add_argument("--conditions", nargs="+", default=["A", "C", "G"], choices=["A", "B", "C", "G"])
    ap.add_argument("--index", default=None); ap.add_argument("--frames_root", default="/kaggle/input")
    ap.add_argument("--out", default=None); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    a.out = a.out or f"/kaggle/working/logprob_{a.model}.csv"
    frame_map = inf.build_frame_map(a.frames_root)
    print(f"Found frame folders for {len(frame_map)} records")
    if not frame_map: sys.exit("No frames found. Check --frames_root.")
    runner, letter_ids, a.model_id, max_memory = make_runner(a.model, a.model_id, a.revision, a.load_in_4bit, a.max_pixels, a.min_pixels,
                                                             a.max_memory_gb, a.dtype, a.dry_run)
    print(f"Model ready | precision {runner.precision} | revision {runner.revision}")
    config = {"model_id": a.model_id, "revision": runner.revision, "precision": runner.precision, "prompt_mode": "adaptive",
              "readout": "log-probability of the answer letters at the first answer token (one forward pass)",
              "orders": "cyclic rotations of the original order", "conditions": a.conditions,
              "gray_frame": "RGB (128,128,128), same size as the clip's frames", "versions": runner.versions,
              "max_pixels": a.max_pixels if a.model == "qwen" else (256 * 32 * 32 if a.model == "qwen3vl" else None),
              "min_pixels": a.min_pixels if a.model == "qwen" else None}
    cid = hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]; config["run_config_id"] = cid
    index_path = a.index or inf.find_one("dataset_index.parquet")
    if not index_path: sys.exit("dataset_index.parquet not found; pass --index.")
    df = pd.read_parquet(index_path)
    df = df[df["video_exists"]].sort_values("messages_id").reset_index(drop=True)
    if a.limit: df = df.head(a.limit)
    done = set()
    if os.path.exists(a.out):
        old = pd.read_csv(a.out, usecols=["messages_id", "condition", "rotation"], dtype={"messages_id": str})
        done = set(zip(old["messages_id"], old["condition"], old["rotation"]))
        print(f"Resuming: {len(done)} rows already saved")
    else:
        pd.DataFrame(columns=FIELDS).to_csv(a.out, index=False)
    Path(a.out).with_suffix(".config.json").write_text(json.dumps(config, indent=2))
    rng = np.random.default_rng(1)
    n = len(df); t_start = time.time()
    for i, r in df.iterrows():
        mid = str(r["messages_id"])
        if mid not in frame_map: print(f"no frames for {mid}, skipped"); continue
        letters = inf.available_letters(r); k = len(letters)
        orig = {j: inf.clean(r.get(f"option_{LETTERS[j]}")) for j in range(k)}
        true_orig = LETTERS.index(r["correct_option"])
        imgs_by_cond = {}
        for rot, perm in enumerate(rotations(k)):
            options = {LETTERS[p]: orig[perm[p]] for p in range(k)}
            prompt = inf.build_prompt(inf.clean(r["question"]), options, "adaptive")
            true_letter = LETTERS[perm.index(true_orig)]
            for cond in a.conditions:
                if (mid, cond, rot) in done: continue
                if cond not in imgs_by_cond: imgs_by_cond[cond] = load_images(frame_map[mid], cond)
                t0 = time.time()
                if a.dry_run:
                    lps = np.log(rng.dirichlet(np.ones(4))); top = 0
                else:
                    lps, top = letter_logprobs(runner, a.model, prompt, imgs_by_cond[cond], letter_ids)
                dt = time.time() - t0
                if (not a.dry_run) and top not in letter_ids[:k] and getattr(runner, "_nshown", 0) < 12:
                    runner._nshown = getattr(runner, "_nshown", 0) + 1
                    print("non-letter top token:", repr(runner.processor.tokenizer.decode([top])), "| cond", cond, "| letter mass", round(float(np.exp(lps[:k]).sum()), 3), flush=True)
                lp = np.full(4, np.nan); lp[:k] = lps[:k]
                pred = LETTERS[int(np.nanargmax(lp))]
                row = {"messages_id": mid, "model_name": a.model_id, "model_revision": runner.revision, "condition": cond,
                       "rotation": rot, "perm": "".join(map(str, perm)), "n_options": k, "true_orig": true_orig,
                       "true_letter": true_letter, **{f"logp_{L}": (round(float(lp[j]), 5) if j < k else "") for j, L in enumerate(LETTERS)},
                       "letter_mass": round(float(np.exp(lp[:k]).sum()), 5), "top_token_is_letter": int(top in letter_ids[:k]),
                       "pred_letter": pred, "is_correct": int(pred == true_letter), "run_config_id": cid,
                       "timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "latency_s": round(dt, 2)}
                pd.DataFrame([row], columns=FIELDS).to_csv(a.out, mode="a", header=False, index=False)
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"[{i + 1}/{n}] done | {(time.time() - t_start) / 60:.1f} min", flush=True)
    print(f"Finished. Log-probabilities in {a.out}")


if __name__ == "__main__":
    main()
