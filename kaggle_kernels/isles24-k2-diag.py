import subprocess, sys, gzip, json, requests, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow", "SimpleITK"], check=False)
import numpy as np, nibabel as nib, pyarrow.parquet as pq, SimpleITK as sitk
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
def im(v):
    b = v["bytes"]; b = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
    return nib.Nifti1Image.from_bytes(b)
out = {}
for i in [0, 1, 2]:
    p = f"/kaggle/d{i}.parquet"; open(p, "wb").write(requests.get(HF.format(i), timeout=900).content)
    r = pq.read_table(p, columns=["subject_id", "ncct", "ctp", "tmax"]).to_pylist()[0]
    nc, ct, tm = im(r["ncct"]), im(r["ctp"]), im(r["tmax"])
    a = np.asanyarray(ct.dataobj)
    o = {"ctp_path": r["ctp"].get("path"), "ctp_shape": list(a.shape), "ctp_zooms": [float(x) for x in ct.header.get_zooms()], "ctp_aff": np.round(ct.affine, 2).tolist(),
         "ncct_shape": list(nc.shape), "ncct_aff": np.round(nc.affine, 2).tolist(), "tmax_shape": list(tm.shape),
         "frame_means": [float(np.mean(a[..., t])) for t in range(a.shape[-1])] if a.ndim == 4 else None}
    if a.ndim == 4:   # rigid registration of the temporal-minimum (pre-contrast-like) frame to NCCT
        base = nib.Nifti1Image(a[..., :3].mean(-1).astype(np.float32), ct.affine); nib.save(base, "/kaggle/_m.nii.gz"); nib.save(nc, "/kaggle/_f.nii.gz")
        F = sitk.Cast(sitk.ReadImage("/kaggle/_f.nii.gz"), sitk.sitkFloat32); M = sitk.Cast(sitk.ReadImage("/kaggle/_m.nii.gz"), sitk.sitkFloat32)
        Fc, Mc = sitk.Clamp(F, sitk.sitkFloat32, -100, 1500), sitk.Clamp(M, sitk.sitkFloat32, -100, 1500)
        init = sitk.CenteredTransformInitializer(Fc, Mc, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)
        R = sitk.ImageRegistrationMethod(); R.SetMetricAsMattesMutualInformation(50); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.1, 1)
        R.SetInterpolator(sitk.sitkLinear); R.SetOptimizerAsRegularStepGradientDescent(2.0, 1e-4, 200); R.SetOptimizerScalesFromPhysicalShift()
        R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn(); R.SetInitialTransform(init, inPlace=False)
        try:
            T = R.Execute(Fc, Mc); w = sitk.GetArrayFromImage(sitk.Resample(M, F, T, sitk.sitkLinear, -1024.0)).transpose(2, 1, 0)
            bf, bm = np.asanyarray(nc.dataobj) > 400, w > 400; o["skull_dice"] = float(2 * (bf & bm).sum() / (bf.sum() + bm.sum() + 1))
            o["ctp_fov_frac_of_brain"] = float(((w > -500) & (np.asanyarray(tm.dataobj) > -29)).sum() / max((np.asanyarray(tm.dataobj) > -29).sum(), 1))
        except Exception as e:
            o["reg_error"] = repr(e)[:200]
    out[r["subject_id"]] = o
json.dump(out, open("/kaggle/working/k2_diag.json", "w"), indent=1); print(json.dumps(out, indent=1)[:4000])
