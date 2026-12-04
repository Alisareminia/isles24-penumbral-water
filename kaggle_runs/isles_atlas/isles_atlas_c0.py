"""ISLES'24 ATLAS extraction: MNI registration, Harvard-Oxford regional volumes, frailty, follow-up rADC (plan: results/paper2_fingerprint_plan.md Addendum C, 2026-12-02); built on tissue pipeline v3 = v2 + robust midline + LVO/Tmax side cross-check (v2 bug: per-slice midline at skull-base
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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow", "SimpleITK", "nilearn"], check=False)
import numpy as np, pandas as pd, requests, pyarrow.parquet as pq, nibabel as nib
import SimpleITK as sitk
from nilearn import datasets as nld, image as nli
from scipy import ndimage as ndi

SUBJECTS = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119, 126, 133, 140, 147]
RENDER = set()
OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
COLS = ["subject_id", "ncct", "tmax", "cbf", "dwi", "adc", "lesion_mask", "lvo_mask", "age", "sex", "nihss_admission", "mrs_3month"]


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



def imgn(v):
    b = v["bytes"]
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    return nib.Nifti1Image.from_bytes(b)


# ---- MNI template and Harvard-Oxford atlases (once)
TPL = nld.load_mni152_template(resolution=2); TMASK = nld.load_mni152_brain_mask(resolution=2)
tpl_a = np.asanyarray(TPL.dataobj).astype(np.float32); tmask = np.asanyarray(TMASK.dataobj) > 0.5
nib.save(nib.Nifti1Image(tpl_a * tmask, TPL.affine), "/kaggle/_tpl.nii.gz")
FIXED = sitk.Cast(sitk.ReadImage("/kaggle/_tpl.nii.gz"), sitk.sitkFloat32)
HOC = nld.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm"); HOS = nld.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
hoc = np.asanyarray(nli.resample_to_img(HOC.maps, TPL, interpolation="nearest").dataobj).astype(int)
hos = np.asanyarray(nli.resample_to_img(HOS.maps, TPL, interpolation="nearest").dataobj).astype(int)
HOC_LAB, HOS_LAB = list(HOC.labels), list(HOS.labels)
XW = (TPL.affine @ np.c_[np.arange(tpl_a.shape[0]), np.zeros(tpl_a.shape[0]), np.zeros(tpl_a.shape[0]), np.ones(tpl_a.shape[0])].T)[0]
XWORLD = np.broadcast_to(XW[:, None, None], tpl_a.shape)          # MNI x (mm); < 0 = left
WM_L = [i for i, l in enumerate(HOS_LAB) if "White Matter" in l]; CX_L = [i for i, l in enumerate(HOS_LAB) if "Cortex" in l]
json.dump({"cort": HOC_LAB, "sub": HOS_LAB}, open(os.path.join("/kaggle/working", "atlas_labels.json"), "w"))


def to_mni(ncct_img, brain):
    """Affine then B-spline registration of the NCCT brain (HU 0-80, brain-masked) to the MNI152 2 mm template (brain)."""
    a = np.clip(np.asanyarray(ncct_img.dataobj).astype(np.float32), 0, 80) * brain
    nib.save(nib.Nifti1Image(a, ncct_img.affine), "/kaggle/_mv.nii.gz")
    M = sitk.Cast(sitk.ReadImage("/kaggle/_mv.nii.gz"), sitk.sitkFloat32)
    init = sitk.CenteredTransformInitializer(FIXED, M, sitk.AffineTransform(3), sitk.CenteredTransformInitializerFilter.MOMENTS)
    R = sitk.ImageRegistrationMethod(); R.SetMetricAsMattesMutualInformation(32); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, 2026)
    R.SetInterpolator(sitk.sitkLinear); R.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300); R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(init, inPlace=False); TA = R.Execute(FIXED, M)
    bs = sitk.BSplineTransformInitializer(FIXED, [6, 6, 6], 3)
    R2 = sitk.ImageRegistrationMethod(); R2.SetMetricAsMattesMutualInformation(32); R2.SetMetricSamplingStrategy(R2.RANDOM); R2.SetMetricSamplingPercentage(0.1, 2026)
    R2.SetInterpolator(sitk.sitkLinear); R2.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=40)
    R2.SetShrinkFactorsPerLevel([2]); R2.SetSmoothingSigmasPerLevel([1]); R2.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R2.SetMovingInitialTransform(TA); R2.SetInitialTransform(bs, inPlace=True); R2.Execute(FIXED, M)
    T = sitk.CompositeTransform(TA); T.AddTransform(bs)
    def warp(vol, nearest=True):
        nib.save(nib.Nifti1Image(vol.astype(np.float32), ncct_img.affine), "/kaggle/_w.nii.gz")
        im = sitk.Cast(sitk.ReadImage("/kaggle/_w.nii.gz"), sitk.sitkFloat32)
        o = sitk.Resample(im, FIXED, T, sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear, 0.0)
        return sitk.GetArrayFromImage(o).transpose(2, 1, 0)
    return warp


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


def process(i, render=False):
    p = f"/kaggle/v3_{i}.parquet"
    fetch(HF.format(i), p)
    r = pq.read_table(p, columns=COLS).to_pylist()[0]
    os.remove(p)
    ncct, z = img(r["ncct"]); tmax, _ = img(r["tmax"]); cbf, _ = img(r["cbf"]); dwi, _ = img(r["dwi"]); les, _ = img(r["lesion_mask"])
    try:
        lvo, _ = img(r["lvo_mask"]); lvo = lvo > 0.5
    except Exception:
        lvo = np.zeros_like(les, bool)
    vox = float(np.prod(z)) / 1000.0
    fin = les > 0.5

    # ---- v1 (old) for comparison
    br1 = (cbf > 0) & (tmax > -29) & np.isfinite(tmax) & np.isfinite(cbf)
    xs = np.where(br1)[0]; mid1 = int(np.median(xs))
    h1 = br1 & (tmax > 6)
    con1 = np.zeros_like(br1)
    if h1[:mid1].sum() >= h1[mid1:].sum():
        con1[mid1:] = br1[mid1:]
    else:
        con1[:mid1] = br1[:mid1]
    rc1 = cbf / np.median(cbf[con1]); c1 = h1 & (rc1 < 0.30); p1 = h1 & ~c1

    # ---- v2 brain mask
    perf_ok = (cbf > 0) & (tmax > -29) & np.isfinite(tmax) & np.isfinite(cbf)
    tissue = (ncct > -20) & (ncct < 100)
    brain = perf_ok & tissue
    lab, n = ndi.label(brain)
    if n:
        sizes = ndi.sum(brain, lab, index=np.arange(1, n + 1)); brain = lab == (1 + int(np.argmax(sizes)))
    brain = np.stack([ndi.binary_fill_holes(brain[:, :, k]) for k in range(brain.shape[2])], axis=2) & perf_ok
    ncct_f = ndi.median_filter(ncct, size=(3, 3, 1))
    csf = brain & (ncct_f < 15)
    tissue_b = brain & ~csf

    # midline per slice (x-centroid of brain); hemisphere masks
    X = np.arange(brain.shape[0])[:, None]
    area = brain.sum(axis=(0, 1)); good = np.where(area >= 0.4 * area.max())[0]
    cen = np.array([(X * brain[:, :, k]).sum() / area[k] for k in good])
    coef = np.polyfit(good, cen, 1) if len(good) >= 3 else np.array([0.0, np.median(cen)])
    midx = np.polyval(coef, np.arange(brain.shape[2]))   # robust midline: line through well-formed slices only
    lowx = np.arange(brain.shape[0])[:, None, None] < midx[None, None, :]

    tmax_f = ndi.median_filter(np.where(perf_ok, tmax, 0), size=(3, 3, 1))
    cbf_f = ndi.median_filter(np.where(perf_ok, cbf, 0), size=(3, 3, 1))
    raw_hyp = tissue_b & (tmax_f > 6)

    side_lvo, side_tmax, off_mm = None, None, np.nan
    if lvo.sum() > 0:
        cx, cy, cz = [c.mean() for c in np.where(lvo)]
        off_mm = (cx - midx[int(round(cz))]) * z[0]
        if abs(off_mm) >= 6:
            side_lvo = "low_x" if off_mm < 0 else "high_x"
    a, b = (raw_hyp & lowx).sum(), (raw_hyp & ~lowx).sum()
    if max(a, b) > 1.5 * max(min(a, b), 1):
        side_tmax = "low_x" if a > b else "high_x"
    # rule fixed before the run: agree -> that side; conflict -> perfusion side (the tissue being measured), flagged;
    # only one available -> that one; neither -> bilateral
    if side_lvo and side_tmax:
        side, side_src = side_tmax, ("lvo+tmax" if side_lvo == side_tmax else "conflict->tmax")
    elif side_lvo:
        side, side_src = side_lvo, "lvo_only"
    elif side_tmax:
        side, side_src = side_tmax, "tmax_only"
    else:
        side, side_src = "bilateral", "none"
    tmax_asym = max(a, b) / max(min(a, b), 1)
    if side == "bilateral":
        ipsi = np.ones_like(brain); contra = tissue_b & (tmax_f < 4)
    else:
        ipsi = lowx if side == "low_x" else ~lowx
        contra = tissue_b & ~ipsi & (tmax_f < 4)
    ref = np.median(cbf_f[contra]) if contra.sum() > 500 else np.median(cbf_f[tissue_b & (tmax_f < 4)])
    rcbf = cbf_f / ref

    min_hyp, min_core = int(round(1.0 / vox)), int(round(0.3 / vox))
    hyp = drop_small(raw_hyp & ipsi, min_hyp)
    core = drop_small(hyp & (rcbf < 0.30), min_core)
    core_nocl = hyp & (rcbf < 0.30)   # sensitivity: no small-cluster removal for core
    pen = hyp & ~core
    alt = {}
    for nm, thr in [("core20", 0.20), ("core38", 0.38)]:
        alt[nm] = drop_small(hyp & (rcbf < thr), min_core).sum() * vox
    hyp10 = drop_small(tissue_b & ipsi & (tmax_f > 10), min_hyp)
    alt["hyp10"] = hyp10.sum() * vox

    # DWI coverage: slices where DWI has signal in >= 60% of NCCT brain voxels; tissue fate restricted to covered slices
    dpos = dwi > 0
    cov_frac = np.array([(dpos[:, :, k] & brain[:, :, k]).sum() / max(brain[:, :, k].sum(), 1) for k in range(brain.shape[2])])
    covered = (cov_frac >= 0.6)[None, None, :] & brain
    cov_brain = covered.sum() / max(brain.sum(), 1)
    hc, cc, pc, fc = hyp & covered, core & covered, pen & covered, fin & covered
    row = {"idx": i, "subject_id": r["subject_id"], "age": r["age"], "sex": r["sex"], "nihss": r["nihss_admission"], "mrs90": r["mrs_3month"],
           "vox_ml": vox, "side": side, "side_src": side_src, "side_lvo": side_lvo, "side_tmax": side_tmax,
           "lvo_offset_mm": off_mm, "tmax_asym": tmax_asym, "midline_slope": coef[0], "core_nocl_ml": core_nocl.sum() * vox, "ref_cbf": float(ref),
           "brain_ml": brain.sum() * vox, "csf_ml": csf.sum() * vox,
           "hyp_ml": hyp.sum() * vox, "core_ml": core.sum() * vox, "pen_ml": pen.sum() * vox,
           "core20_ml": alt["core20"], "core38_ml": alt["core38"], "hyp10_ml": alt["hyp10"],
           "final_ml": fin.sum() * vox, "final_in_core_ml": (fin & core).sum() * vox, "final_in_pen_ml": (fin & pen).sum() * vox,
           "final_outside_hyp_ml": (fin & ~hyp).sum() * vox, "final_in_csf_ml": (fin & csf).sum() * vox,
           "final_contra_ml": (fin & ~ipsi).sum() * vox if side != "bilateral" else 0.0,
           "qc_dwi_cover_brain": cov_brain, "qc_reg_dice": dice(dpos & covered, brain & covered),
           "hyp_cov_ml": hc.sum() * vox, "core_cov_ml": cc.sum() * vox, "pen_cov_ml": pc.sum() * vox, "final_cov_ml": fc.sum() * vox,
           "pen_lost_cov_ml": (fc & pc).sum() * vox, "pen_saved_cov_ml": (pc & ~fc).sum() * vox,
           "final_outside_hyp_cov_ml": (fc & ~hc).sum() * vox, "qc_dice_hyp_final": dice(hyp, fin), "qc_final_in_hyp": (fin & hyp).sum() / max(fin.sum(), 1),
           "qc_core_in_final": (core & fin).sum() / max(core.sum(), 1),
           "v1_hyp_ml": h1.sum() * vox, "v1_core_ml": c1.sum() * vox, "v1_pen_ml": p1.sum() * vox,
           "v1_core_in_csf_ml": (c1 & csf).sum() * vox, "v1_final_in_hyp": (fin & h1).sum() / max(fin.sum(), 1)}
    # ================= atlas additions (v3 masks unchanged) =================
    ncct_img = imgn(r["ncct"]); t_a = time.time()
    warp = to_mni(ncct_img, brain)
    W = {k: warp(m_) > 0.5 for k, m_ in [("brain", brain), ("hyp", hyp), ("core", core), ("pen", pen), ("fin", fin & covered), ("penlost", pen & fin & covered),
                                         ("covered", covered), ("csf", csf)]}
    hu = warp(np.where(tissue_b, ncct, 0), nearest=False)
    row.update({"at_reg_sec": time.time() - t_a, "at_qc_brain_dice": dice(W["brain"], tmask)})
    if W["hyp"].any():
        ipsi_left = XWORLD[W["hyp"]].mean() < 0
    else:
        ipsi_left = bool(XWORLD[W["fin"]].mean() < 0) if W["fin"].any() else True
    I_m = (XWORLD < 0) if ipsi_left else (XWORLD >= 0)
    row.update({"at_ipsi_left": int(ipsi_left)})
    v2 = 0.008   # mL per 2 mm voxel
    for atlas, arr, labs in [("cort", hoc, HOC_LAB), ("sub", hos, HOS_LAB)]:
        for L in range(1, len(labs)):
            mL = arr == L
            if not mL.any():
                continue
            for hemi, hm in [("ipsi", I_m), ("contra", ~I_m)]:
                rm = mL & hm
                vals = [int((W[k] & rm).sum()) for k in ["hyp", "core", "pen", "fin", "penlost", "covered"]]
                if sum(vals[:5]) > 0:
                    REG.append((r["subject_id"], atlas, L, hemi, *[x * v2 for x in vals]))
    # frailty (contralateral WM and cortex HU in MNI space; HU 15-60)
    wm_c = np.isin(hos, WM_L) & ~I_m & (hu > 15) & (hu < 60) & ~W["fin"]; cx_c = np.isin(hos, CX_L) & ~I_m & (hu > 15) & (hu < 60) & ~W["fin"]
    row.update({"at_wm_hu_contra": float(np.median(hu[wm_c])) if wm_c.sum() > 100 else np.nan,
                "at_cx_hu_contra": float(np.median(hu[cx_c])) if cx_c.sum() > 100 else np.nan, "at_csf_frac": csf.sum() / max(brain.sum(), 1)})
    # follow-up ADC inside the final infarct relative to contralateral non-infarcted tissue
    try:
        adc_img = imgn(r["adc"]); adc = np.asanyarray(adc_img.dataobj).astype(np.float32)
        if adc.shape == fin.shape:
            cn = tissue_b & covered & ~fin & (~ipsi if side != "bilateral" else np.ones_like(fin)) & (adc > 0)
            fi_ = fin & covered & (adc > 0)
            row.update({"at_adc_infarct": float(np.median(adc[fi_])) if fi_.sum() > 20 else np.nan, "at_adc_contra": float(np.median(adc[cn])) if cn.sum() > 500 else np.nan})
        else:
            row.update({"at_adc_note": f"shape {adc.shape} vs {fin.shape}"})
    except Exception as e:
        row.update({"at_adc_note": repr(e)[:80]})
    for k in ["pen", "fin", "penlost", "hyp"]:
        SPARSE[f"{r['subject_id']}__{k}"] = np.flatnonzero(W[k]).astype(np.int32)
    if render:
        score = (pen | fin).sum(axis=(0, 1)); k = int(np.argmax(score))
        ks = sorted({max(0, k - 4), k, min(ncct.shape[2] - 1, k + 4)})
        np.savez_compressed(os.path.join(OUT, f"{r['subject_id']}_v3.npz"), slices=np.array(ks), zooms=np.array(z),
                            ncct=ncct[:, :, ks], tmax=tmax[:, :, ks], dwi=dwi[:, :, ks], final=fin[:, :, ks],
                            brain=brain[:, :, ks], csf=csf[:, :, ks], hyp=hyp[:, :, ks], core=core[:, :, ks],
                            v1_hyp=h1[:, :, ks], v1_core=c1[:, :, ks], lvo=lvo.any(axis=2), midx=midx[ks])
    return row


REG, SPARSE = [], {}
rows, errs = [], {}
t0 = time.time()
for i in SUBJECTS:
    try:
        rows.append(process(i, render=i in RENDER))
        print(i, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    except Exception as e:
        errs[i] = repr(e)[:300]; print("ERROR", i, e, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "at_subject.csv"), index=False)
    pd.DataFrame(REG, columns=["subject_id", "atlas", "label", "hemi", "hyp_ml", "core_ml", "pen_ml", "fin_ml", "penlost_ml", "covered_ml"]).to_csv(os.path.join(OUT, "at_regions.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "at_mni_masks.npz"), shape=np.array(tpl_a.shape), **SPARSE)
json.dump({"errors": errs, "minutes": (time.time() - t0) / 60}, open(os.path.join(OUT, "run_log.json"), "w"), indent=1)
