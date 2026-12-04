"""ISLES'24 IMAGING-2 extraction: CoW, CTA collateral index, penumbral NWU, clot (plan: results/paper2_fingerprint_plan.md Addendum B, 2026-12-02); built on tissue pipeline v3 = v2 + robust midline + LVO/Tmax side cross-check (v2 bug: per-slice midline at skull-base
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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "pyarrow", "SimpleITK"], check=False)
import numpy as np, pandas as pd, requests, pyarrow.parquet as pq, nibabel as nib
from nibabel.processing import resample_from_to
import SimpleITK as sitk
from scipy import ndimage as ndi

SUBJECTS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144, 148]
RENDER = set()
OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
COLS = ["subject_id", "ncct", "tmax", "cbf", "cbv", "cta", "cow_segmentation", "dwi", "lesion_mask", "lvo_mask", "age", "sex", "nihss_admission", "mrs_3month"]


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



def _head_centroid_lps(img, top_mm=120.0):
    """Centroid (LPS, mm) of the head (HU > -300) within the top `top_mm` of the scan: anchors registration on the vertex."""
    a = np.asanyarray(img.dataobj)[::4, ::4, :].astype(np.float32); A = img.affine.copy(); A[:3, :2] *= 4
    head = a > -300
    ks = np.arange(a.shape[2]); wz = (A @ np.c_[np.full(len(ks), a.shape[0] / 2), np.full(len(ks), a.shape[1] / 2), ks, np.ones(len(ks))].T)[2]
    has = head.any(axis=(0, 1)); top = wz[has].max(); sel = ks[has & (wz >= top - top_mm)]
    ii, jj, kk = np.where(head[:, :, sel]); kk = sel[kk]
    ras = (A @ np.c_[ii, jj, kk, np.ones(len(ii))].T)[:3].mean(axis=1)
    return np.array([-ras[0], -ras[1], ras[2]])


def register_cta(ncct_img, cta_img):
    """Rigid CTA -> NCCT registration (CTA is a separate acquisition in its own scanner space). CTA cropped to its top 170 mm;
    Mattes MI on HU clamped to [-100, 1500]; 3-level pyramid. Start 1: translation aligning the head centroids of the top
    120 mm (vertex-anchored). If that fails or skull Dice < 0.7, start 2: moments. The start with the higher skull (HU > 400)
    Dice is kept. Returns CTA on the NCCT grid (x, y, z), metric, skull Dice, start used."""
    a = np.asanyarray(cta_img.dataobj).astype(np.float32)
    nz_keep = int(min(a.shape[2], round(170 / float(cta_img.header.get_zooms()[2]))))
    off = np.eye(4); off[2, 3] = a.shape[2] - nz_keep
    crop = nib.Nifti1Image(a[:, :, a.shape[2] - nz_keep:], cta_img.affine @ off)
    nib.save(ncct_img, "/kaggle/_f.nii.gz"); nib.save(crop, "/kaggle/_m.nii.gz")
    F = sitk.Cast(sitk.ReadImage("/kaggle/_f.nii.gz"), sitk.sitkFloat32); M = sitk.Cast(sitk.ReadImage("/kaggle/_m.nii.gz"), sitk.sitkFloat32)
    Fc = sitk.Clamp(F, sitk.sitkFloat32, -100, 1500); Mc = sitk.Clamp(M, sitk.sitkFloat32, -100, 1500)
    bone_f = np.asanyarray(ncct_img.dataobj) > 400
    cf, cm = _head_centroid_lps(ncct_img), _head_centroid_lps(crop)
    best = None
    for start in ["vertex", "moments"]:
        try:
            if start == "vertex":
                init = sitk.Euler3DTransform(); init.SetCenter(tuple(cf)); init.SetTranslation(tuple(cm - cf))
            else:
                init = sitk.CenteredTransformInitializer(Fc, Mc, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS)
            R = sitk.ImageRegistrationMethod()
            R.SetMetricAsMattesMutualInformation(50); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.05, 2026)
            R.SetInterpolator(sitk.sitkLinear)
            R.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-4, numberOfIterations=250); R.SetOptimizerScalesFromPhysicalShift()
            R.SetShrinkFactorsPerLevel([8, 4, 2]); R.SetSmoothingSigmasPerLevel([4, 2, 1]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            R.SetInitialTransform(init, inPlace=False)
            T = R.Execute(Fc, Mc)
            out = sitk.GetArrayFromImage(sitk.Resample(M, F, T, sitk.sitkLinear, -1024.0)).transpose(2, 1, 0).astype(np.float32)
            dc = dice(bone_f, out > 400)
            if best is None or dc > best[2]:
                best = (out, float(R.GetMetricValue()), dc, start)
            if dc >= 0.7:
                break
        except Exception:
            continue
    if best is None:
        raise RuntimeError("both starts failed")
    return best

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
    # ================= imaging-2 additions (v3 masks unchanged) =================
    ncct_img = imgn(r["ncct"]); aff = ncct_img.affine; shp = ncct_img.shape[:3]

    def to_ref(key, order):
        try:
            im = imgn(r[key])
        except Exception:
            return None, "missing"
        a = np.asanyarray(im.dataobj)
        if a.ndim == 4:
            a = a[..., 0]
        if a.shape == shp and np.allclose(im.affine, aff, atol=1e-2):
            return a.astype(np.float32), "same_grid"
        im3 = nib.Nifti1Image(a.astype(np.float32), im.affine)
        return np.asanyarray(resample_from_to(im3, (shp, aff), order=order).dataobj).astype(np.float32), "resampled"
    cow, cow_src = to_ref("cow_segmentation", 0)
    try:
        t_r = time.time(); cta, reg_metric, bdice, start = register_cta(ncct_img, imgn(r["cta"])); cta_src = "registered"
        row.update({"im2_reg_metric": reg_metric, "im2_reg_sec": time.time() - t_r, "im2_qc_bone_dice": bdice, "im2_reg_start": start,
                    "im2_qc_cow_on_vessel": float((cta[np.round(cow) > 0] > 150).mean()) if (cow is not None and (np.round(cow) > 0).any()) else np.nan})
    except Exception as e:
        cta, cta_src = None, "reg_failed: " + repr(e)[:80]
    try:
        cbv, _ = img(r["cbv"])
    except Exception:
        cbv = None
    row.update({"im2_cta_src": cta_src, "im2_cow_src": cow_src})
    # mirror index across the fitted midline (per slice)
    nx = shp[0]
    XI = np.arange(nx)[:, None, None]
    XM = np.clip(np.round(2 * midx[None, None, :] - XI), 0, nx - 1).astype(np.int64)   # shape (nx,1,nz)
    XM = np.broadcast_to(XM, shp)
    YI = np.broadcast_to(np.arange(shp[1])[None, :, None], shp); ZI = np.broadcast_to(np.arange(shp[2])[None, None, :], shp)

    def mirror(vol):
        return vol[XM, YI, ZI]
    hemi_ipsi = ipsi if side != "bilateral" else None
    depth = ndi.distance_transform_edt(brain, sampling=z)
    # ---- CTA leptomeningeal index
    if cta is not None and side != "bilateral":
        ves = brain & (cta > 150)
        hyp_m = mirror(hyp) & brain & ~ipsi
        sup = depth < 16
        row.update({"im2_ves_hyp": int((ves & hyp).sum()), "im2_ves_hyp_mirror": int((ves & hyp_m).sum()),
                    "im2_ves_hyp_sup": int((ves & hyp & sup).sum()), "im2_ves_hyp_sup_mirror": int((ves & hyp_m & sup).sum()),
                    "im2_ves_hemi_ipsi": int((ves & ipsi).sum()), "im2_ves_hemi_contra": int((ves & ~ipsi).sum()),
                    "im2_hyp_mirror_ml": hyp_m.sum() * vox, "im2_cta_brain_median": float(np.median(cta[brain]))})
    # ---- CoW labels
    if cow is not None:
        lab_ = np.round(cow).astype(np.int64)
        for L in range(1, 16):
            mL = lab_ == L
            nL = int(mL.sum())
            if nL == 0:
                COW.append((r["subject_id"], L, 0, np.nan, np.nan, np.nan, np.nan)); continue
            xs_, ys_, zs_ = np.where(mL)
            fi_ = (np.broadcast_to(ipsi, shp)[mL].mean() if side != "bilateral" else np.nan)
            COW.append((r["subject_id"], L, nL, xs_.mean(), ys_.mean(), zs_.mean(), fi_))
    # ---- NWU (voxel, mirrored HU)
    # NWU on locally averaged tissue HU (9x9 in-plane window ~4-5 mm, CSF excluded), mirrored across the fitted midline
    wt = tissue_b.astype(np.float32)
    num = ndi.uniform_filter(np.where(tissue_b, ncct, 0).astype(np.float32), size=(9, 9, 1)); den = ndi.uniform_filter(wt, size=(9, 9, 1))
    hus = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)
    hu_m = mirror(hus); br_m = mirror(tissue_b)
    okn = tissue_b & br_m & np.isfinite(hus) & np.isfinite(hu_m) & (hus > 15) & (hus < 60) & (hu_m > 15) & (hu_m < 60)
    nwu = np.where(okn, 100 * (1 - hus / np.where(hu_m > 0, hu_m, 1)), np.nan)
    if side != "bilateral":
        reg = hyp & covered & okn
        NB = np.digitize(nwu, [-2, 0, 2, 4, 8]); TB = np.digitize(tmax_f, [4, 6, 8, 10, 14, 20]); RB = np.digitize(rcbf, [0.3, 0.5, 0.7, 0.9])
        code = (((NB * 7 + TB) * 5 + RB) * 2 + core.astype(np.int64))
        c_ = code[reg]; n_ = np.bincount(c_, minlength=6 * 7 * 5 * 2); k_ = np.bincount(c_, weights=fin[reg].astype(float), minlength=6 * 7 * 5 * 2)
        for j in np.nonzero(n_)[0]:
            q = int(j); co = q % 2; q //= 2; rb = q % 5; q //= 5; tb = q % 7; nb = q // 7
            NWU.append((r["subject_id"], nb, tb, rb, co, int(n_[j]), int(k_[j])))
        ctrl = tissue_b & ipsi & ~hyp & okn & (tmax_f < 4)
        row.update({"im2_nwu_pen_med": float(np.nanmedian(nwu[pen & okn])) if (pen & okn).any() else np.nan,
                    "im2_nwu_core_med": float(np.nanmedian(nwu[core & okn])) if (core & okn).any() else np.nan,
                    "im2_nwu_ctrl_med": float(np.nanmedian(nwu[ctrl])) if ctrl.any() else np.nan,
                    "im2_nwu_pen_n": int((pen & okn).sum())})
    # ---- penumbral rCBV
    if cbv is not None:
        cbv_f = ndi.median_filter(np.where(perf_ok, cbv, 0), size=(3, 3, 1))
        refv = np.median(cbv_f[contra]) if contra.sum() > 500 else np.median(cbv_f[tissue_b & (tmax_f < 4)])
        row.update({"im2_rcbv_pen_med": float(np.median(cbv_f[pen] / refv)) if pen.any() else np.nan})
    # ---- clot
    if lvo.sum() > 0:
        P_ = np.column_stack(np.where(lvo)).astype(float) * np.array(z)
        P_ -= P_.mean(0)
        if len(P_) >= 3:
            u = np.linalg.svd(P_, full_matrices=False)[2][0]; pr = P_ @ u; ln = float(pr.max() - pr.min())
        else:
            ln = float(np.max(z))
        ov = {}
        if cow is not None:
            dil = ndi.binary_dilation(lvo, iterations=3)
            vals, cnts = np.unique(np.round(cow[dil]).astype(int), return_counts=True)
            ov = {int(a): int(b) for a, b in zip(vals, cnts) if a > 0}
        row.update({"im2_clot_ml": lvo.sum() * vox, "im2_clot_len_mm": ln, "im2_clot_cow_overlap": json.dumps(ov)})
    else:
        row.update({"im2_clot_ml": 0.0, "im2_clot_len_mm": 0.0, "im2_clot_cow_overlap": "{}"})
    if render:
        score = (pen | fin).sum(axis=(0, 1)); k = int(np.argmax(score))
        ks = sorted({max(0, k - 4), k, min(ncct.shape[2] - 1, k + 4)})
        np.savez_compressed(os.path.join(OUT, f"{r['subject_id']}_v3.npz"), slices=np.array(ks), zooms=np.array(z),
                            ncct=ncct[:, :, ks], tmax=tmax[:, :, ks], dwi=dwi[:, :, ks], final=fin[:, :, ks],
                            brain=brain[:, :, ks], csf=csf[:, :, ks], hyp=hyp[:, :, ks], core=core[:, :, ks],
                            v1_hyp=h1[:, :, ks], v1_core=c1[:, :, ks], lvo=lvo.any(axis=2), midx=midx[ks])
    return row


COW, NWU = [], []
rows, errs = [], {}
t0 = time.time()
for i in SUBJECTS:
    try:
        rows.append(process(i, render=i in RENDER))
        print(i, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    except Exception as e:
        errs[i] = repr(e)[:300]; print("ERROR", i, e, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "im2_subject.csv"), index=False)
    pd.DataFrame(COW, columns=["subject_id", "label", "n_vox", "cx", "cy", "cz", "frac_ipsi"]).to_csv(os.path.join(OUT, "im2_cow.csv"), index=False)
    pd.DataFrame(NWU, columns=["subject_id", "nwu_bin", "tmax_bin", "rcbf_bin", "core", "n_vox", "n_inf"]).to_csv(os.path.join(OUT, "im2_nwu_cells.csv"), index=False)
json.dump({"errors": errs, "minutes": (time.time() - t0) / 60}, open(os.path.join(OUT, "run_log.json"), "w"), indent=1)
