import subprocess, sys, gzip, json, requests, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow", "SimpleITK"], check=False)
import numpy as np, nibabel as nib, pyarrow.parquet as pq
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
out = {}
for i in [0, 1]:
    p = f"/kaggle/d{i}.parquet"; open(p, "wb").write(requests.get(HF.format(i), timeout=600).content)
    r = pq.read_table(p, columns=["subject_id", "ncct", "cta", "cow_segmentation", "tmax"]).to_pylist()[0]
    def im(v):
        b = v["bytes"]; b = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
        return nib.Nifti1Image.from_bytes(b)
    o = {}
    for k in ["ncct", "cta", "cow_segmentation", "tmax"]:
        x = im(r[k]); a = np.asanyarray(x.dataobj)
        o[k] = {"path": r[k].get("path"), "shape": list(a.shape), "zooms": [float(t) for t in x.header.get_zooms()], "affine": np.round(x.affine, 2).tolist(),
                "min": float(np.nanmin(a)), "max": float(np.nanmax(a)), "p50": float(np.nanpercentile(a, 50)), "p99": float(np.nanpercentile(a, 99))}
    out[r["subject_id"]] = o
json.dump(out, open("/kaggle/working/diag.json", "w"), indent=1)
print(json.dumps(out, indent=1))
