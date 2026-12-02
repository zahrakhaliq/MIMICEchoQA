"""Independent 'LLM reader' for the manual-review check (Dr. Ye's comments 13/14, option b).
A separate, larger open-weight vision-language model reads a stratified RANDOM sample of the exact eight frames, blind to the reference answer,
may answer INSUFFICIENT, and is then shown the reference answer. It is a simulated independent reader, NOT a clinician; say so in the paper.

DATA RULE: MIMIC data must stay on your own machine/Kaggle notebook. Do NOT send frames or questions to any online LLM service (OpenAI, Anthropic, Gemini ...)
unless PhysioNet's rules for your account explicitly allow that service. This script uses a LOCAL Hugging Face model only.

Usage (Kaggle or local GPU):
  python 18_llm_reader.py --index dataset_index.parquet --frames_root /kaggle/input --n_per_stratum 35 --out reader_out \
        --model_id Qwen/Qwen2.5-VL-32B-Instruct --load_in_4bit [--manual_csv your_manual_ratings.csv]
--manual_csv (optional) needs columns messages_id and finding_visible (Yes/Maybe/No) to compute agreement with your own ratings on overlapping cases.
Writes reader_out/reader_records.csv (record-level: keep PRIVATE, do not upload) and reader_out/reader_summary.txt (aggregate numbers only).
"""
import argparse, glob, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
L = ["A", "B", "C", "D"]
def clean(x): return "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip()
def build_frame_map(root):
    fm = {}
    for p in glob.glob(os.path.join(root, "**", "f4.jpg"), recursive=True): fm[str(Path(p).parent.name)] = str(Path(p).parent)
    return fm
def load_frames(folder):
    from PIL import Image
    return [Image.open(os.path.join(folder, f"f{j}.jpg")).convert("RGB") for j in range(8)]
class Reader:
    def __init__(self, model_id, load_4bit, max_pixels):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        kw = dict(device_map="auto", attn_implementation="sdpa")
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else: kw["torch_dtype"] = torch.float16
        self.torch = torch; self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=64 * 28 * 28, max_pixels=max_pixels)
    def ask(self, prompt, images, max_new=120):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=images, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad(): out = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
def parse_json(s):
    m = re.search(r"\{.*?\}", s, re.S)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}
def kappa(a, b):
    a, b = list(a), list(b); cats = sorted(set(a) | set(b)); n = len(a)
    if n == 0: return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n; pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--frames_root", required=True); ap.add_argument("--out", default="reader_out")
    ap.add_argument("--n_per_stratum", type=int, default=35); ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-VL-32B-Instruct"); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28); ap.add_argument("--manual_csv", default=None)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(a.index); idx["messages_id"] = idx["messages_id"].astype(str)
    idx = idx.drop_duplicates("messages_id").reset_index(drop=True)
    qcol = next(c for c in ["question", "question_text", "Question", "query"] if c in idx.columns)
    idx["n_opt"] = idx[[f"option_{l}" for l in L]].apply(lambda r: sum(1 for x in r if clean(x)), axis=1)
    fm = build_frame_map(a.frames_root); idx = idx[idx.messages_id.isin(fm)]
    tcol = next((c for c in ["true_option", "answer", "correct_option"] if c in idx.columns), None)
    if tcol is None: sys.exit(f"No correct-answer column found; columns: {list(idx.columns)}")
    rng = np.random.default_rng(a.seed); pick = []
    for k in (2, 4):   # stratified random sample, chosen without looking at model correctness
        g = idx[idx.n_opt == k]; pick.append(g.iloc[rng.choice(len(g), size=min(a.n_per_stratum, len(g)), replace=False)])
    smp = pd.concat(pick); print("sample:", smp.n_opt.value_counts().to_dict())
    rd = Reader(a.model_id, a.load_in_4bit, a.max_pixels); rows = []
    for i, (_, r) in enumerate(smp.iterrows()):
        letters = [l for l in L if clean(r[f"option_{l}"])]; opt = "\n".join(f"{l}. {clean(r[f'option_{l}'])}" for l in letters)
        frames = load_frames(fm[r.messages_id])
        p1 = ("You are an independent reader of echocardiogram images. The images are eight frames from one echocardiogram clip, in time order.\n"
              f"Question: {clean(r[qcol])}\nOptions:\n{opt}\n"
              "Using ONLY what you can see in the frames, reply with JSON only: "
              '{"finding_visible": "yes|maybe|no", "frame_quality": "good|fair|poor", "answer": "<one option letter, or INSUFFICIENT if the frames do not allow an answer>"}')
        j1 = parse_json(rd.ask(p1, frames)); ans = clean(j1.get("answer")).upper()[:12]
        ref = clean(r[tcol]).upper()[:1]; reftxt = clean(r[f"option_{ref}"]) if ref in L else ""
        p2 = (f"Question: {clean(r[qcol])}\nThe reference answer is: {ref}. {reftxt}\nLook at the same frames again. Is the reference answer consistent with what you can see? "
              'Reply with JSON only: {"reference_consistency": "consistent|doubtful|inconsistent"}')
        j2 = parse_json(rd.ask(p2, frames, 40))
        rows.append(dict(messages_id=r.messages_id, n_opt=r.n_opt, finding_visible=clean(j1.get("finding_visible")).lower(), frame_quality=clean(j1.get("frame_quality")).lower(),
                         answer=ans, reference=ref, reference_consistency=clean(j2.get("reference_consistency")).lower()))
        if (i + 1) % 10 == 0: print(i + 1, "/", len(smp))
    df = pd.DataFrame(rows); df.to_csv(out / "reader_records.csv", index=False)
    df["abstain"] = df.answer.str.startswith("INSUFF") | ~df.answer.isin(L + ["INSUFFICIENT"]) & ~df.answer.str.startswith("INSUFF")
    df["answered"] = df.answer.isin(L); df["correct"] = df.answered & (df.answer == df.reference)
    S = []
    def say(x): print(x); S.append(str(x))
    say(f"Reader model: {a.model_id} | sample seed {a.seed} | n = {len(df)} (stratified random: 2-option and 4-option questions)")
    for nm, g in [("all", df)] + [(f"{k}-option", df[df.n_opt == k]) for k in (2, 4)]:
        ans = g[g.answered]
        say(f"{nm}: n={len(g)}; abstained/unparsed {100*(1-g.answered.mean()):.1f}%; accuracy among answered {100*ans.correct.mean() if len(ans) else float('nan'):.1f}% (n={len(ans)}); accuracy counting abstentions as wrong {100*g.correct.mean():.1f}%")
    say("finding_visible: " + df.finding_visible.value_counts().to_dict().__repr__()); say("frame_quality: " + df.frame_quality.value_counts().to_dict().__repr__())
    say("reference_consistency: " + df.reference_consistency.value_counts().to_dict().__repr__())
    if a.manual_csv:
        m = pd.read_csv(a.manual_csv, dtype={"messages_id": str}); m["fv"] = m.finding_visible.astype(str).str.lower().str.strip()
        j = df.merge(m[["messages_id", "fv"]], on="messages_id")
        say(f"agreement with your manual finding_visible ratings: overlapping cases n={len(j)}" + (f", raw agreement {100*(j.finding_visible==j.fv).mean():.1f}%, Cohen kappa {kappa(j.finding_visible, j.fv):.2f}" if len(j) else " (no overlap; the sample is random, so overlap may be small)"))
    (out / "reader_summary.txt").write_text("\n".join(S), encoding="utf-8")
main()
