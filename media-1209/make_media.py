"""G: media for the video / site. Flash int8 ONNX on chosen pages + line examples. Run in /root/sikadeer-flash-ocr."""
import json, os, re, sys, unicodedata, shutil, glob
import cv2, numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from evaluate import OnnxReader
from rapidfuzz.distance import Levenshtein as L
OUT = "media-1209"; os.makedirs(f"{OUT}/pages", exist_ok=True); os.makedirs(f"{OUT}/lines", exist_ok=True)
P = "/root/sikadeer-ocr-release/public-eval/pages"; G = "/root/sikadeer-ocr-release/public-eval/gt"
norm = lambda s: re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))
full = {os.path.basename(k)[:-4]: v["text"] for k, v in json.load(open("/root/sikadeer-ocr-release/ctc_only/out/pages_normal.json")).items()}
reader = OnnxReader("web/flash.int8.onnx", "web/charset.json", 4)
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
TOC = {"en_nist_csf2_p4", "en_nist_sp800_63b_p9", "en_nist_sp800_63b_p10"}
res = {}
for f in sorted(glob.glob(f"{P}/*.png")):
    pid = os.path.basename(f)[:-4]
    if pid in TOC: continue
    res[pid] = reader.read(rd(f))
# choose pages
def cer(pid):
    return L.distance(norm(res[pid]["text"]), norm(open(f"{G}/{pid}.txt").read()))
zh = [p for p in res if p.startswith("zh_")]
gu = [p for p in zh if "僱" in norm(open(f"{G}/{p}.txt").read()) and "僱" not in norm(res[p]["text"])]
pick_err = max(gu, key=lambda p: norm(open(f"{G}/{p}.txt").read()).count("僱")) if gu else None
clean = sorted(zh, key=lambda p: (cer(p) - (len(norm(open(f"{G}/{p}.txt").read())) / 1e5)))[0]
nist = "en_nist_ai_rmf_p6"
chosen = [p for p in (pick_err, clean, nist) if p]
H = lambda b, h, w: b
def save(pid, img_path, img, flash, fulltext):
    cv2.imwrite(f"{OUT}/pages/{pid}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    json.dump(dict(image=f"pages/{pid}.png", size=list(img.shape[:2]), text=flash["text"], blocks=flash["blocks"]),
              open(f"{OUT}/pages/{pid}.flash_int8.json", "w"), ensure_ascii=False, indent=1, default=float)
    if fulltext is not None:
        open(f"{OUT}/pages/{pid}.full.txt", "w").write(fulltext)
for pid in chosen:
    save(pid, f"{P}/{pid}.png", rd(f"{P}/{pid}.png"), res[pid], full[pid])
smp = "eval/flash-ocr-sample.png"
if os.path.exists(smp):
    im = rd(smp); r = reader.read(im)
    full_s = json.load(open("eval/sample_full.json")) if os.path.exists("eval/sample_full.json") else {}
    save("flash-ocr-sample", smp, im, r, full_s.get("page"))
    if full_s: open(f"{OUT}/pages/flash-ocr-sample.full_default_text.txt", "w").write(full_s["text"])
# line examples (all non-TOC pages)
def bbox_px(b, h, w):
    x0, y0, x1, y1 = b
    return [int(x0 / 999 * w), int(y0 / 999 * h), int(x1 / 999 * w) + 1, int(y1 / 999 * h) + 1] if max(b) <= 999 and not isinstance(x1, float) and w > 999 else [int(v) for v in b]
wrong, right = [], []
for pid, r in res.items():
    ref = norm(open(f"{G}/{pid}.txt").read()); hdr_skip = pid.startswith("zh_")
    flines = [norm(x) for x in full[pid].split("\n") if norm(x)]
    img = rd(f"{P}/{pid}.png"); h, w = img.shape[:2]
    for b in r["blocks"]:
        for ln in b["lines"]:
            t = norm(ln["text"])
            if len(t) < 6 or set(t) <= set("."): continue
            if t in ref:
                if len(t) >= 30: right.append((len(t), pid, ln))
                continue
            best = min(flines, key=lambda x: L.distance(x, t)) if flines else ""
            d = L.distance(best, t)
            if best in ref and 0 < d <= max(3, len(t) // 5) and len(best) >= 6:
                wrong.append((d, pid, ln, best))
def crop(pid, ln, name):
    img = rd(f"{P}/{pid}.png"); h, w = img.shape[:2]
    x0, y0, x1, y1 = ln["bbox"]
    c = img[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4]
    cv2.imwrite(f"{OUT}/lines/{name}.png", cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
    return f"lines/{name}.png"
# prefer Chinese examples for "wrong" (rare-character errors), at most 2 per page
wrong.sort(key=lambda x: (not x[1].startswith("zh_"), -x[0]))
ex_w, per = [], {}
for d, pid, ln, best in wrong:
    if per.get(pid, 0) >= 2: continue
    per[pid] = per.get(pid, 0) + 1
    ex_w.append(dict(page=pid, crop=crop(pid, ln, f"wrong_{len(ex_w)+1}"), flash=ln["text"], full=best, edits=d, bbox=ln["bbox"]))
    if len(ex_w) == 5: break
right.sort(key=lambda x: -x[0]); ex_r, seen = [], set()
quota = {"zh": 3, "en": 2}
for n, pid, ln in right:
    if pid in seen or quota[pid[:2]] == 0: continue
    quota[pid[:2]] -= 1
    seen.add(pid); ex_r.append(dict(page=pid, crop=crop(pid, ln, f"right_{len(ex_r)+1}"), text=ln["text"], chars=n, bbox=ln["bbox"]))
    if len(ex_r) == 5: break
json.dump(dict(pages=chosen + (["flash-ocr-sample"] if os.path.exists(smp) else []), flash_wrong_full_right=ex_w, both_right_long=ex_r,
               note="flash = web/flash.int8.onnx via scripts/evaluate.py OnnxReader (4 threads); full = SikaDeer-OCR fix2 read_page_lines text (ctc_only/out/pages_normal.json). 'right' = the normalized line occurs verbatim in the PDF text layer."),
          open(f"{OUT}/index.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(dict(chosen=chosen, wrong=[(e["page"], e["flash"], e["full"]) for e in ex_w], right=[(e["page"], e["text"][:40]) for e in ex_r]), ensure_ascii=False, indent=1))
