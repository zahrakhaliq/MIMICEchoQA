"""Technical checks requested by Dr. Ye: image delivery, frame selection, effect of the reduced resolution.

Runs on YOUR laptop, reads your local frames folder, and prints / saves AGGREGATE numbers only
(counts, sizes, percentiles). It never prints question text, patient identifiers or images.

Usage (from echo_project):
  python 11_check_image_delivery.py --frames_root frames --index results\\dataset_index.parquet
Optional:
  --pairs results\\mismatch_pairs.csv        check the donor (condition D) pairing
  --extract_script 02_extract_frames.py       print the code lines that choose and resize frames
  --with_processor                            also run the real Qwen/LLaVA processors (no model weights, needs internet once)
  --max_pixels 200704 --min_pixels 50176      Qwen settings used in the runs (256*28*28 and 64*28*28)
Writes image_check_report.txt next to where you run it.
"""
import argparse, glob, hashlib, importlib.util, math, os, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

FR = [f"f{j}.jpg" for j in range(8)]
rep = []
def say(*x):
    s = " ".join(str(i) for i in x); print(s); rep.append(s)


def smart_resize(h, w, factor=28, min_pixels=64 * 28 * 28, max_pixels=256 * 28 * 28):
    """Same rule as Qwen2-VL / Qwen2.5-VL image preprocessing."""
    h_bar = max(factor, round(h / factor) * factor); w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor); w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor; w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar


def small(path, n=64):
    im = Image.open(path).convert("L").resize((n, n))
    return np.asarray(im, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_root", required=True); ap.add_argument("--index", required=True)
    ap.add_argument("--pairs", default=None); ap.add_argument("--extract_script", default=None)
    ap.add_argument("--max_pixels", type=int, default=256 * 28 * 28); ap.add_argument("--min_pixels", type=int, default=64 * 28 * 28)
    ap.add_argument("--sample", type=int, default=100); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--with_processor", action="store_true"); ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()

    idx = pd.read_parquet(a.index); idx["messages_id"] = idx["messages_id"].astype(str)
    if "video_exists" in idx: idx = idx[idx["video_exists"]]
    idx = idx.drop_duplicates("messages_id").reset_index(drop=True)
    ids = list(idx["messages_id"])
    say(f"records in index: {len(ids)}")

    # ---------------- 1. inventory
    say("\n== 1. FRAME INVENTORY (every record) ==")
    folder = {}
    for mid in ids:
        for cand in (os.path.join(a.frames_root, mid), os.path.join(a.frames_root, "frames", mid)):
            if os.path.isdir(cand): folder[mid] = cand; break
    miss_rec = [m for m in ids if m not in folder]
    say("records with a frames folder:", len(folder), "| without:", len(miss_rec))
    full = 0; missing = 0; bad = 0; sizes = Counter(); modes = Counter(); fsize = []
    for mid, d in folder.items():
        ok_all = True
        for f in FR:
            p = os.path.join(d, f)
            if not os.path.isfile(p): missing += 1; ok_all = False; continue
            try:
                with Image.open(p) as im:
                    sizes[im.size] += 1; modes[im.mode] += 1
                    im.verify()
                fsize.append(os.path.getsize(p))
            except Exception:
                bad += 1; ok_all = False
        full += ok_all
    say("records with all 8 frames readable:", full, "| missing frame files:", missing, "| unreadable files:", bad)
    say("image modes:", dict(modes))
    say("frame sizes (width x height): top", [(f"{w}x{h}", n) for (w, h), n in sizes.most_common(6)], "| distinct sizes:", len(sizes))
    if fsize: say(f"file size KB: min {min(fsize)/1024:.1f} | median {np.median(fsize)/1024:.1f} | max {max(fsize)/1024:.1f}")

    # ---------------- 2. what the frames look like
    say("\n== 2. FRAME SELECTION: do the 8 frames look like an ordered clip? (random sample, aggregate) ==")
    rng = np.random.default_rng(a.seed)
    pool = [m for m in folder if all(os.path.isfile(os.path.join(folder[m], f)) for f in FR)]
    samp = list(rng.choice(pool, size=min(a.sample, len(pool)), replace=False)) if pool else []
    gap = {k: [] for k in range(1, 8)}; ident = 0; blank = 0; mean_b = []
    for mid in samp:
        arr = [small(os.path.join(folder[mid], f)) for f in FR]
        mean_b.append(np.mean([x.mean() for x in arr]))
        blank += sum(1 for x in arr if x.std() < 2.0)
        pair_ident = False
        for i in range(8):
            for j in range(i + 1, 8):
                dmean = float(np.abs(arr[i] - arr[j]).mean()); gap[j - i].append(dmean)
                if dmean < 0.5: pair_ident = True
        ident += pair_ident
    say(f"records checked: {len(samp)}")
    say("records with at least two (almost) identical frames:", ident)
    say("blank/very flat frames (std<2 on 0-255) in total:", blank)
    if samp:
        say("mean absolute difference (0-255) between frames i and j, by gap j-i (should usually grow with the gap if frames are time-ordered):")
        say("  " + " | ".join(f"gap {k}: {np.mean(v):.1f}" for k, v in gap.items()))
        say(f"mean brightness (0-255) across sample: {np.mean(mean_b):.1f} (sd {np.std(mean_b):.1f})")

    # ---------------- 3. duplicates
    say("\n== 3. DUPLICATE CHECK (f4 of every record) ==")
    hs = Counter()
    for mid, d in folder.items():
        p = os.path.join(d, "f4.jpg")
        if os.path.isfile(p): hs[hashlib.md5(Path(p).read_bytes()).hexdigest()] += 1
    dup = sum(n for n in hs.values() if n > 1)
    say("records whose f4 is byte-identical to another record's f4:", dup, "| distinct f4 files:", len(hs))

    # ---------------- 4. resolution
    say("\n== 4. RESOLUTION: what Qwen receives with max_pixels =", a.max_pixels, "==")
    tot_src = tot_new = 0; tok = []
    for (w, h), n in sizes.most_common():
        hb, wb = smart_resize(h, w, 28, a.min_pixels, a.max_pixels)
        t = (hb // 28) * (wb // 28)
        tot_src += w * h * n; tot_new += hb * wb * n; tok += [t] * n
    for (w, h), n in sizes.most_common(5):
        hb, wb = smart_resize(h, w, 28, a.min_pixels, a.max_pixels)
        say(f"  source {w}x{h} -> model input {wb}x{hb} | visual tokens per image: {(hb//28)*(wb//28)} | pixels kept: {100*hb*wb/(h*w):.0f}% | linear scale: {100*math.sqrt(hb*wb/(h*w)):.0f}%")
    if tok:
        say(f"overall: pixels kept {100*tot_new/tot_src:.0f}% | visual tokens per image: median {int(np.median(tok))} | condition B (1 image) ~{int(np.median(tok))} tokens | condition C (8 images) ~{8*int(np.median(tok))} tokens")
    say("note: the model receives the frame downscaled to the sizes above; fine detail below that scale (thin valve leaflets, small jets) is not available to it.")

    # ---------------- 5. donor pairs
    if a.pairs:
        say("\n== 5. DONOR PAIRS (condition D) ==")
        pr = pd.read_csv(a.pairs).fillna(""); pr["messages_id"] = pr["messages_id"].astype(str); pr["donor_messages_id"] = pr["donor_messages_id"].astype(str)
        pcol = next((c for c in ["patient_id", "subject_id"] if c in idx.columns), None)
        pat = dict(zip(idx["messages_id"], idx[pcol])) if pcol else {}
        say("pairs:", len(pr), "| with a donor:", int((pr.donor_messages_id != "").sum()))
        say("donor == itself:", int((pr.messages_id == pr.donor_messages_id).sum()))
        if pat: say("donor from the SAME patient:", int(sum(1 for m, d in zip(pr.messages_id, pr.donor_messages_id) if d and pat.get(m) == pat.get(d))))
        say("donor frames present locally:", int(sum(1 for d in pr.donor_messages_id if d in folder)))
        say("how often one donor is reused: max", int(pr.donor_messages_id[pr.donor_messages_id != ""].value_counts().max()) if (pr.donor_messages_id != "").any() else 0)
        for vc in [c for c in ["view", "structure"] if c in idx.columns]:
            v = dict(zip(idx["messages_id"], idx[vc]))
            same = sum(1 for m, d in zip(pr.messages_id, pr.donor_messages_id) if d and v.get(m) == v.get(d))
            say(f"donor has the same {vc}:", same, "of", int((pr.donor_messages_id != '').sum()))

    # ---------------- 6. how frames were chosen (code lines only)
    if a.extract_script and os.path.isfile(a.extract_script):
        say("\n== 6. LINES FROM", a.extract_script, "THAT CHOOSE / RESIZE FRAMES ==")
        for i, line in enumerate(open(a.extract_script, encoding="utf-8", errors="ignore"), 1):
            if re.search(r"linspace|arange|CAP_PROP|frame_idx|n_frames|num_frames|resize|max_side|f4|f\{|midpoint|fps", line):
                say(f"  {i}: {line.rstrip()[:160]}")

    # ---------------- 7. real processors (no weights)
    if a.with_processor:
        say("\n== 7. REAL PROCESSOR OUTPUT (no model weights; first", a.k, "records; counts only) ==")
        try:
            spec = importlib.util.spec_from_file_location("inf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_run_inference.py"))
            inf = importlib.util.module_from_spec(spec); spec.loader.exec_module(inf)
            from transformers import AutoProcessor
            qp = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=a.min_pixels, max_pixels=a.max_pixels)
            img_pad = qp.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            for _, r in idx.head(a.k).iterrows():
                mid = r["messages_id"]
                opts = {L: inf.clean(r.get(f"option_{L}")) for L in inf.LETTERS}
                prompt = inf.build_prompt(inf.clean(r["question"]), opts, "adaptive")
                for cond in "ABC":
                    imgs = inf.load_images(folder[mid], cond)
                    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]}]
                    text = qp.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    enc = qp(text=[text], images=imgs or None, return_tensors="pt")
                    n_pad = int((enc["input_ids"] == img_pad).sum())
                    grid = enc.get("image_grid_thw"); exp = int(grid.prod(dim=1).sum() // 4) if grid is not None else 0
                    say(f"  Qwen cond {cond}: images {len(imgs)} | input tokens {enc['input_ids'].shape[1]} | image tokens {n_pad} (expected {exp}) | grid(t,h,w) {grid.tolist() if grid is not None else None}")
            from transformers import AutoProcessor as AP
            lp = AP.from_pretrained("llava-hf/llava-onevision-qwen2-7b-ov-hf")
            li = lp.tokenizer.convert_tokens_to_ids("<image>")
            for _, r in idx.head(a.k).iterrows():
                mid = r["messages_id"]
                opts = {L: inf.clean(r.get(f"option_{L}")) for L in inf.LETTERS}
                prompt = inf.build_prompt(inf.clean(r["question"]), opts, "adaptive")
                for cond in "ABC":
                    imgs = inf.load_images(folder[mid], cond)
                    conv = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]}]
                    text = lp.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
                    enc = lp(images=[imgs] if imgs else None, text=text, return_tensors="pt")
                    say(f"  LLaVA cond {cond}: images {len(imgs)} | input tokens {enc['input_ids'].shape[1]} | image tokens {int((enc['input_ids'] == li).sum())} | pixel_values {tuple(enc['pixel_values'].shape) if 'pixel_values' in enc else None}")
        except Exception as e:
            say("processor check could not run:", repr(e)[:300])

    Path("image_check_report.txt").write_text("\n".join(rep), encoding="utf-8")
    say("\nSaved image_check_report.txt")


if __name__ == "__main__":
    main()
