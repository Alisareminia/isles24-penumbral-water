"""ISLES'24 K1 voxel sample: NWU + all perfusion maps + geometry (plan: results/paper2_fingerprint_plan.md Addendum G, 2026-12-02); built on tissue pipeline v3 = v2 + robust midline + LVO/Tmax side cross-check (v2 bug: per-slice midline at skull-base
slices was unreliable, so the LVO side was wrong in ~10 patients).
Original v2 notes: Same code for smoke test and full run: set SUBJECTS below.

Per subject (all maps co-registered to NCCT space by the dataset):
  brain    : perfusion valid (CBF > 0, Tmax > -29) AND NCCT -20..100 HU; largest 3D component; holes filled per slice
  csf      : median-filtered NCCT < 15 HU inside brain (ventricles, sulci); excluded from core and penumbra
  midline  : per-slice x-centroid of the brain mask (x = left-right axis)
  side     : hemisphere of the LVO-mask centroid; if LVO near midline (< 6 mm, basilar) or missing -> larger Tmax>6 side;
             'bilateral' if neither applies
  maps     : Tmax and CBF median-filtered 3x3 in-plane
  rCBF     : CBF / median CBF of contralateral non-CSF brain with Tmax < 4 s
  hyp      : Tmax > 6 s, ipsilateral, non-CSF; 3D components < 1 mL removed
  core     : hyp AND rCBF < 0.30; components < 0.3 mL removed
  pen      : hyp minus core
  final    : provided follow-up infarct mask
QC: registration Dice (DWI > 0 vs brain), Dice(hyp, final), share of final inside hyp, CSF removed from old core,
    old-method volumes (v1) for comparison. Alternative thresholds saved for sensitivity analysis.
Outputs: isles_v3.csv, qc renders (<subject>_v3.npz) for render subjects.
"""
import os, gzip, json, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow"], check=False)
import numpy as np, pandas as pd, requests, pyarrow.parquet as pq, nibabel as nib
from scipy import ndimage as ndi

SUBJECTS = [0, 1, 2, 5, 60, 120]
RENDER = set()
OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
COLS = ["cta", "subject_id", "ncct", "tmax", "cbf", "cbv", "mtt", "dwi", "lesion_mask", "lvo_mask", "age", "sex", "nihss_admission", "mrs_3month"]


def fetch(url, path):
    for k in range(6):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for ch in r.iter_content(8 << 20):
                        f.write(ch)
            return
        except Exception as e:
            last = e; time.sleep(5 * (k + 1))
    raise last


def img(v):
    b = v["bytes"]
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    im = nib.Nifti1Image.from_bytes(b)
    return np.asanyarray(im.dataobj).astype(np.float32), [float(z) for z in im.header.get_zooms()[:3]]


def drop_small(mask, min_vox):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool); keep[1:] = sizes >= min_vox
    return keep[lab]


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan



res = {}
for i in SUBJECTS:
    p = f"/kaggle/p_{i}.parquet"; fetch(HF.format(i), p); r = pq.read_table(p, columns=COLS).to_pylist()[0]; os.remove(p)
    o = {}
    try:
        ncct, z = img(r["ncct"]); o["ncct_shape"] = list(ncct.shape); o["ncct_z"] = z
        cta, zc = img(r["cta"]); o["cta_shape"] = list(cta.shape); o["cta_z"] = zc
        if cta.shape == ncct.shape:
            sk_n, sk_c = ncct > 300, cta > 300; o["skull_dice"] = float(2 * (sk_n & sk_c).sum() / (sk_n.sum() + sk_c.sum()))
            br = (ncct > 20) & (ncct < 45); o["brain_vox"] = int(br.sum())
            o["cta_in_brain_q"] = [float(x) for x in np.percentile(cta[br], [5, 25, 50, 75, 95])]
            o["ncct_in_brain_q"] = [float(x) for x in np.percentile(ncct[br], [5, 25, 50, 75, 95])]
            d = cta - ncct; o["enh_q"] = [float(x) for x in np.percentile(d[br], [5, 25, 50, 75, 95])]
            hb, hn = (ncct > -20) & (ncct < 100), (cta > -20) & (cta < 140); o["head_dice"] = float(2 * (hb & hn).sum() / (hb.sum() + hn.sum()))
    except Exception as e:
        o["err"] = repr(e)
    res[r["subject_id"]] = o; print(r["subject_id"], o, flush=True)
json.dump(res, open(os.path.join(OUT, "cta_probe.json"), "w"), indent=1)
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())
