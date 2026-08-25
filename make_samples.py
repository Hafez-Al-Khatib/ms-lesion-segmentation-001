"""Call the running web service for a spread of cases and save the returned
images plus a single overview page.

Deliberately includes the model's WORST case alongside its best, so the
sample set is representative rather than cherry-picked.
"""
import base64
import json
import os
import urllib.request

API = "http://127.0.0.1:8000/api/analyze"
OUT = "samples"
os.makedirs(OUT, exist_ok=True)

# (case, why it is included)
CASES = [
    ("024", "best case - dice 0.78"),
    ("016", "good case - dice 0.68"),
    ("018", "most improved by retraining - dice 0.12 -> 0.38"),
    ("013", "FAILURE case - 20-voxel lesion, dice 0.00"),
    ("015", "true negative - no lesions present, model predicts none"),
]

results = {}
for cid, note in CASES:
    print(f"[sample] {cid} ({note}) ...", flush=True)
    boundary = "----samples"
    parts = []
    for k, v in (("case_id", cid), ("mc_dropout", "true")):
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
    body = ("".join(parts) + f"--{boundary}--\r\n").encode()
    req = urllib.request.Request(
        API, data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    if "error" in d:
        print("   ERROR:", d["error"], flush=True)
        continue
    results[cid] = (note, d)
    for kind in ("mask", "uncertainty"):
        for i, b64 in enumerate(d["images"].get(kind, [])):
            with open(os.path.join(OUT, f"{cid}_{kind}_{i}.png"), "wb") as f:
                f.write(base64.b64decode(b64))
    print(f"   {d['lesion_voxel_count']} voxels, {d['lesion_volume_ml']} mL", flush=True)

# overview page
rows = []
for cid, (note, d) in results.items():
    idxs = d["images"]["slice_indices"]
    imgs = "".join(
        f'<figure><img src="data:image/png;base64,{b}"><figcaption>slice {idxs[i]}</figcaption></figure>'
        for i, b in enumerate(d["images"]["mask"]))
    rows.append(f"""
    <section>
      <h2>Case {cid} <span class="note">{note}</span></h2>
      <p class="stats">predicted <b>{d['lesion_voxel_count']}</b> lesion voxels
         &middot; {d['lesion_volume_ml']} mL
         &middot; model epoch {d['model_info']['epoch']}</p>
      <div class="row">{imgs}</div>
    </section>""")

html = f"""<!doctype html><meta charset="utf-8"><title>MS Lesion - sample outputs</title>
<style>
 body{{font-family:-apple-system,"Segoe UI",Roboto,sans-serif;background:#f3f5f8;color:#182230;
      margin:0;padding:28px 34px;}}
 h1{{font-size:19px;margin:0 0 4px}}
 .sub{{color:#5b6b7c;font-size:13px;margin-bottom:22px}}
 section{{background:#fff;border:1px solid #e1e6ec;border-radius:10px;padding:18px 20px;
          margin-bottom:16px;box-shadow:0 1px 2px rgba(15,23,35,.05)}}
 h2{{font-size:14.5px;margin:0 0 3px}}
 .note{{font-weight:400;color:#5b6b7c;font-size:12.5px;margin-left:6px}}
 .stats{{font-size:12px;color:#5b6b7c;margin:0 0 12px;font-family:Consolas,monospace}}
 .row{{display:flex;gap:10px;flex-wrap:wrap}}
 figure{{margin:0;text-align:center}}
 img{{height:176px;border:1px solid #e1e6ec;border-radius:6px;background:#000;display:block}}
 figcaption{{font-size:10.5px;color:#8a97a6;margin-top:3px;font-family:Consolas,monospace}}
</style>
<h1>MS Lesion Analysis &mdash; sample outputs</h1>
<div class="sub">Red = predicted lesion at true extent; yellow ring = locator for small findings.
Includes the model's failure case, not only its best.</div>
{''.join(rows)}"""
with open(os.path.join(OUT, "overview.html"), "w", encoding="utf-8") as f:
    f.write(html)
print("wrote samples/overview.html")
print("SAMPLES DONE")
