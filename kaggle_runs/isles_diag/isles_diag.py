"""Diagnose LVO-side conflicts: per-modality affine/orientation, and per-hemisphere LVO / Tmax>6 / final-infarct volumes."""
import os, gzip, json, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow"], check=False)
import numpy as np, requests, pyarrow.parquet as pq, nibabel as nib
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
SUBJ = [14, 91, 52, 35, 7, 26, 61, 129, 2, 64, 146, 0, 1, 10]
MODS = ["ncct", "cta", "ctp", "tmax", "cbf", "cbv", "mtt", "dwi", "adc", "lesion_mask", "lvo_mask", "cow_segmentation"]
out = []
def fetch(url, path):
    for k in range(6):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for ch in r.iter_content(8 << 20): f.write(ch)
            return
        except Exception as e:
            last = e; time.sleep(5 * (k + 1))
    raise last
for i in SUBJ:
    p = f"/kaggle/d{i}.parquet"; fetch(HF.format(i), p)
    t = pq.read_table(p); cols = t.column_names; r = t.to_pylist()[0]; os.remove(p)
    rec = {"idx": i, "subject_id": r["subject_id"], "columns": cols, "mods": {}}
    arr = {}
    for m in MODS:
        if m not in cols or r[m] is None: continue
        try:
            b = r[m]["bytes"]; b = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
            im = nib.Nifti1Image.from_bytes(b)
            rec["mods"][m] = {"shape": list(im.shape), "axcodes": "".join(nib.aff2axcodes(im.affine)),
                              "affine": np.round(im.affine, 2).tolist()}
            if m in ["ncct", "tmax", "dwi", "lesion_mask", "lvo_mask"]:
                arr[m] = (np.asanyarray(im.dataobj).astype(np.float32), im.affine)
        except Exception as e:
            rec["mods"][m] = {"err": repr(e)[:150]}
    ncct, A = arr["ncct"]; brain = (ncct > -20) & (ncct < 100) & (arr["tmax"][0] > -29)
    xs = np.where(brain)[0]; mid = np.median(xs)
    def hemi(mask):
        X = np.arange(mask.shape[0])[:, None, None]
        return float((mask & (X < mid)).sum()), float((mask & (X >= mid)).sum())
    rec["tmax6_lowx_highx"] = hemi(brain & (arr["tmax"][0] > 6))
    rec["final_lowx_highx"] = hemi(arr["lesion_mask"][0] > 0.5)
    if "lvo_mask" in arr:
        L, LA = arr["lvo_mask"]
        rec["lvo_lowx_highx"] = hemi(L > 0.5) if L.shape == ncct.shape else "shape differs"
        if (L > 0.5).any():
            c = np.array(np.where(L > 0.5)).mean(1)
            rec["lvo_centroid_vox"] = c.round(1).tolist()
            rec["lvo_centroid_world"] = (LA @ np.r_[c, 1])[:3].round(1).tolist()
            rec["lvo_centroid_in_ncct_vox"] = (np.linalg.inv(A) @ LA @ np.r_[c, 1])[:3].round(1).tolist()
    rec["mid_x"] = float(mid)
    print(json.dumps(rec), flush=True); out.append(rec)
json.dump(out, open("/kaggle/working/diag.json", "w"), indent=1)
