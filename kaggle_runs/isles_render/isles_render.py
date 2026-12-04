"""Kaggle: extract representative axial slices + masks for two ISLES'24 patients (same thresholds as isles24-tissue).
Saves one .npz per patient with 2D arrays at the slice with the largest penumbra + final infarct area, plus 3 neighbouring slices."""
import os, gzip, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow"], check=False)
import numpy as np, requests, pyarrow.parquet as pq, nibabel as nib

OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
SUBJ = {64: "sub-stroke0091", 146: "sub-stroke0187"}


def fetch(url, path):
    for k in range(6):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for ch in r.iter_content(8 << 20):
                        f.write(ch)
            return
        except Exception:
            time.sleep(5 * (k + 1))
    raise RuntimeError("download failed")


def img(v):
    b = v["bytes"]
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    im = nib.Nifti1Image.from_bytes(b)
    return np.asanyarray(im.dataobj).astype(np.float32), [float(z) for z in im.header.get_zooms()[:3]]


for i, sid in SUBJ.items():
    p = f"/kaggle/s{i}.parquet"
    fetch(HF.format(i), p)
    r = pq.read_table(p, columns=["subject_id", "ncct", "tmax", "cbf", "dwi", "lesion_mask"]).to_pylist()[0]
    assert r["subject_id"] == sid, r["subject_id"]
    ncct, z = img(r["ncct"]); tmax, _ = img(r["tmax"]); cbf, _ = img(r["cbf"]); dwi, _ = img(r["dwi"]); les, _ = img(r["lesion_mask"])
    brain = (cbf > 0) & (tmax > -29) & np.isfinite(tmax) & np.isfinite(cbf)
    xs = np.where(brain)[0]; mid = int(np.median(xs))
    hyp = brain & (tmax > 6)
    side = "low_x" if hyp[:mid].sum() >= hyp[mid:].sum() else "high_x"
    contra = np.zeros_like(brain)
    if side == "low_x":
        contra[mid:] = brain[mid:]
    else:
        contra[:mid] = brain[:mid]
    rcbf = cbf / np.median(cbf[contra])
    core = hyp & (rcbf < 0.30); pen = hyp & ~core; fin = les > 0.5
    score = (pen | fin).sum(axis=(0, 1))
    k = int(np.argmax(score))
    ks = sorted({max(0, k - 6), max(0, k - 3), k, min(ncct.shape[2] - 1, k + 3)})
    np.savez_compressed(os.path.join(OUT, f"{sid}.npz"), slices=np.array(ks), zooms=np.array(z),
                        ncct=ncct[:, :, ks], tmax=tmax[:, :, ks], rcbf=rcbf[:, :, ks], dwi=dwi[:, :, ks],
                        core=core[:, :, ks], pen=pen[:, :, ks], final=fin[:, :, ks], brain=brain[:, :, ks])
    print(sid, "slices", ks, "core", core.sum(), "pen", pen.sum(), "final", fin.sum(), flush=True)
    os.remove(p)
