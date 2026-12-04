"""FIGURE DISPLAY FIX ONLY (no new statistics): rigid re-alignment of follow-up DWI to admission NCCT for the
case panels that show DWI. The challenge-supplied co-registration leaves a pitch (nodding) offset in some
patients, so the same axial index cuts different anatomy on CT and DWI. Here DWI is rigidly registered to NCCT
(Euler 3D, Mattes mutual information, brain-masked, starting from the supplied alignment), and DWI plus its lesion
mask are resampled with the same transform. Only the DWI tile and its red outline use the re-aligned volumes; all
analyses keep the supplied masks. Mode QC_ALL also reports the transform for every patient (QC table only)."""
import os, gzip, glob, json, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow", "SimpleITK"], check=False)
import SimpleITK as sitk
import numpy as np, pandas as pd, requests, pyarrow.parquet as pq, nibabel as nib
from scipy import ndimage as ndi
from multiprocessing import Pool

QC_ALL = False
OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
COLS = ["subject_id", "ncct", "dwi", "lesion_mask"]
CASES = ["sub-stroke0078", "sub-stroke0047", "sub-stroke0027", "sub-stroke0013", "sub-stroke0106", "sub-stroke0057", "sub-stroke0075", "sub-stroke0111"]
IDX = {"sub-stroke0078": 51, "sub-stroke0047": 33, "sub-stroke0027": 23, "sub-stroke0013": 12, "sub-stroke0106": 79, "sub-stroke0057": 40,
       "sub-stroke0075": 48, "sub-stroke0111": 84}
find = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))


def fetch(url, path):
    last = None
    for k in range(5):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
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


def to_sitk(a, z):
    im = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(a, (2, 1, 0))))
    im.SetSpacing(tuple(float(s) for s in z)); return im


def from_sitk(im):
    return np.transpose(sitk.GetArrayFromImage(im), (2, 1, 0))


def largest(m):
    lab, n = ndi.label(m)
    if n == 0:
        return m
    s = ndi.sum(m, lab, index=np.arange(1, n + 1)); return lab == (1 + int(np.argmax(s)))


def euler_parts(tx):
    p = tx.GetParameters(); return np.degrees(p[:3]), np.array(p[3:6])


def register(i):
    p = f"/kaggle/r_{i}_{os.getpid()}.parquet"; fetch(HF.format(i), p)
    r = pq.read_table(p, columns=COLS).to_pylist()[0]; os.remove(p)
    ncct, z = img(r["ncct"]); dwi, _ = img(r["dwi"]); les, _ = img(r["lesion_mask"])
    brain = largest(ndi.binary_erosion((ncct > 0) & (ncct < 80), iterations=2))
    brain = ndi.binary_dilation(brain, iterations=3)
    fx = to_sitk(np.where(brain, np.clip(ncct, 0, 80), 0).astype(np.float32), z)
    mv = to_sitk(np.clip(dwi, 0, np.percentile(dwi[dwi > 0], 99.5) if (dwi > 0).any() else 1).astype(np.float32), z)
    fmask = to_sitk(brain.astype(np.uint8), z)
    tx0 = sitk.CenteredTransformInitializer(fx, mv, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)
    tx0.SetTranslation((0.0, 0.0, 0.0))   # images already share the NCCT grid: start from the supplied alignment
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(48); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.15, seed=0)
    R.SetMetricFixedMask(fmask); R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=300, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx0, inPlace=False)
    ident = sitk.Euler3DTransform(tx0)
    R0 = sitk.ImageRegistrationMethod(); R0.SetMetricAsMattesMutualInformation(48); R0.SetMetricSamplingStrategy(R0.NONE)
    R0.SetMetricFixedMask(fmask); R0.SetInterpolator(sitk.sitkLinear); R0.SetInitialTransform(ident)
    mi0 = R0.MetricEvaluate(fx, mv)
    tx = R.Execute(fx, mv)
    if tx.GetName() == "CompositeTransform":
        tx = sitk.CompositeTransform(tx).GetNthTransform(0)
    eul = sitk.Euler3DTransform(tx0); eul.SetParameters(tx.GetParameters())
    R1 = sitk.ImageRegistrationMethod(); R1.SetMetricAsMattesMutualInformation(48); R1.SetMetricSamplingStrategy(R1.NONE)
    R1.SetMetricFixedMask(fmask); R1.SetInterpolator(sitk.sitkLinear); R1.SetInitialTransform(eul)
    mi1 = R1.MetricEvaluate(fx, mv)
    ang, tr = euler_parts(eul)
    dwi_r = from_sitk(sitk.Resample(to_sitk(dwi, z), fx, eul, sitk.sitkLinear, 0.0))
    les_r = from_sitk(sitk.Resample(to_sitk((les > 0.5).astype(np.float32), z), fx, eul, sitk.sitkLinear, 0.0)) > 0.5
    fin = les > 0.5
    d = 2 * (fin & les_r).sum() / max(fin.sum() + les_r.sum(), 1)
    row = {"subject_id": r["subject_id"], "idx": i, "rot_x_deg": ang[0], "rot_y_deg": ang[1], "rot_z_deg": ang[2],
           "tr_x_mm": tr[0], "tr_y_mm": tr[1], "tr_z_mm": tr[2], "max_rot_deg": float(np.abs(ang).max()), "shift_mm": float(np.linalg.norm(tr)),
           "mi_before": mi0, "mi_after": mi1, "lesion_ml": fin.sum() * np.prod(z) / 1000, "lesion_dice_orig_vs_realigned": d}
    return r["subject_id"], row, dwi_r.astype(np.float32), les_r, z


def work(sid_i):
    sid, i = sid_i
    try:
        s, row, dwi_r, les_r, z = register(i)
        if not QC_ALL:
            fs_ = find(f"case_{sid}.npz"); zz = None
            for f_ in fs_[::-1]:
                t = np.load(f_)
                if "slices" in t.files:
                    zz = t; break
            ks = [int(k) for k in zz["slices"]]
            R_ = lambda a: np.stack([np.rot90(np.asarray(a)[:, :, j]) for j in ks])
            np.savez_compressed(os.path.join(OUT, f"dwireg_{sid}.npz"), dwi=R_(dwi_r), final_dwi=R_(les_r), slices=np.array(ks, np.int32))
        return row
    except Exception as e:
        return {"subject_id": sid, "idx": i, "error": repr(e)[:300]}


if __name__ == "__main__":
    todo = [(f"idx{i}", i) for i in range(149)] if QC_ALL else [(s, IDX[s]) for s in CASES]
    rows = []
    with Pool(4) as pool:
        for row in pool.imap_unordered(work, todo):
            rows.append(row); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "dwireg_qc_all.csv" if QC_ALL else "dwireg_cases.csv"), index=False)
    print("done", flush=True)
