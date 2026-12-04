"""ISLES'24 K3 (plan Addendum H, 2026-12-02): v3 masks + NWU + CTA->NCCT registration/filling + neighbourhood water + GM/WM + deep-learning arrays.
Based on K1 (Addendum G); built on tissue pipeline v3 = v2 + robust midline + LVO/Tmax side cross-check (v2 bug: per-slice midline at skull-base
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
import SimpleITK as sitk
from scipy.signal import fftconvolve
import numpy as np, pandas as pd, requests, pyarrow.parquet as pq, nibabel as nib
from scipy import ndimage as ndi

SUBJECTS = list(range(149))[3::5]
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
    nib.save(ncct_img, f"/kaggle/_f{os.getpid()}.nii.gz"); nib.save(crop, f"/kaggle/_m{os.getpid()}.nii.gz")
    F = sitk.Cast(sitk.ReadImage(f"/kaggle/_f{os.getpid()}.nii.gz"), sitk.sitkFloat32); M = sitk.Cast(sitk.ReadImage(f"/kaggle/_m{os.getpid()}.nii.gz"), sitk.sitkFloat32)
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
    p = f"/kaggle/k3_{i}_{os.getpid()}.parquet"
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
    # ================= K3 =================
    if side != "bilateral":
        nx = brain.shape[0]
        XI = np.arange(nx)[:, None, None]
        XM = np.broadcast_to(np.clip(np.round(2 * midx[None, None, :] - XI), 0, nx - 1).astype(np.int64), brain.shape)
        YI = np.broadcast_to(np.arange(brain.shape[1])[None, :, None], brain.shape); ZI = np.broadcast_to(np.arange(brain.shape[2])[None, None, :], brain.shape)
        mirror = lambda v: v[XM, YI, ZI]
        wt = tissue_b.astype(np.float32)
        num = ndi.uniform_filter(np.where(tissue_b, ncct, 0).astype(np.float32), size=(9, 9, 1)); den = ndi.uniform_filter(wt, size=(9, 9, 1))
        hus = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan); hm = mirror(hus)
        ok = tissue_b & mirror(tissue_b) & np.isfinite(hus) & np.isfinite(hm) & (hus > 15) & (hus < 60) & (hm > 15) & (hm < 60)
        nwu = np.where(ok, 100 * (1 - hus / np.where(hm > 0, hm, 1)), np.nan).astype(np.float32)
        del num, hus, hm
        cbv, _ = img(r["cbv"]); mtt, _ = img(r["mtt"])
        cbv_f = ndi.median_filter(np.where(perf_ok, cbv, 0), size=(3, 3, 1)); mtt_f = ndi.median_filter(np.where(perf_ok, mtt, 0), size=(3, 3, 1))
        rcbv = cbv_f / max(np.median(cbv_f[contra]), 1e-6); rmtt = mtt_f / max(np.median(mtt_f[contra]), 1e-6); del cbv, mtt, cbv_f, mtt_f
        depth = ndi.distance_transform_edt(brain, sampling=z)
        dcore = ndi.distance_transform_edt(~core, sampling=z) if core.any() else np.full(brain.shape, 99.0, np.float32)
        # (iii) neighbourhood water: in-plane annulus 10-20 mm
        R2 = int(np.ceil(20 / z[0])); yy, xx = np.mgrid[-R2:R2 + 1, -R2:R2 + 1]; dd = np.hypot(xx * z[0], yy * z[1])
        ann = ((dd >= 10) & (dd <= 20)).astype(np.float32)[:, :, None]
        vv = np.isfinite(nwu).astype(np.float32); s_ = fftconvolve(np.nan_to_num(nwu) * vv, ann, mode="same", axes=(0, 1)); c_ = fftconvolve(vv, ann, mode="same", axes=(0, 1))
        nbw = np.where(c_ > 20, s_ / np.maximum(c_, 1e-6), np.nan).astype(np.float32); del s_, c_, vv
        # (iv) grey/white: mirrored 5x5 HU vs Otsu threshold of contralateral tissue HU
        n5 = ndi.uniform_filter(np.where(tissue_b, ncct, 0).astype(np.float32), size=(5, 5, 1)); d5 = ndi.uniform_filter(wt, size=(5, 5, 1))
        h5 = np.where(d5 > 0.5, n5 / np.maximum(d5, 1e-6), np.nan); h5m = mirror(h5); del n5, d5
        cv_ = h5[contra & np.isfinite(h5) & (h5 > 20) & (h5 < 50)]
        hist, edges = np.histogram(cv_, bins=120, range=(20, 50)); cen_ = (edges[:-1] + edges[1:]) / 2; best, thr = -1, 35.0
        for t in range(1, 119):
            w0, w1 = hist[:t].sum(), hist[t:].sum()
            if w0 and w1:
                bv = w0 * w1 * ((hist[:t] * cen_[:t]).sum() / w0 - (hist[t:] * cen_[t:]).sum() / w1) ** 2
                if bv > best: best, thr = bv, cen_[t]
        gm = (h5m >= thr).astype(np.int8); row["gm_thr"] = float(thr); del h5, h5m
        # (i)-(ii) CTA registration and filling
        fill = np.full(brain.shape, np.nan, np.float32); filld = fill.copy()
        try:
            nci = nib.Nifti1Image.from_bytes(gzip.decompress(r["ncct"]["bytes"]) if r["ncct"]["bytes"][:2] == b"\x1f\x8b" else r["ncct"]["bytes"])
            cta_r, reg_metric, bd400, start = register_cta(nci, imgn(r["cta"]))
            sk_n, sk_c = ncct > 300, cta_r > 300; dsel = float(2 * (sk_n & sk_c).sum() / max(sk_n.sum() + sk_c.sum(), 1))
            row.update({"cta_dice": dsel, "cta_dice400": bd400, "cta_start": start, "cta_metric": reg_metric})
            if cta_r.shape == ncct.shape and dsel >= 0.75:
                tm = tissue_b & (cta_r > -20) & (cta_r < 100)
                en = ndi.uniform_filter(np.where(tm, cta_r - ncct, 0).astype(np.float32), size=(9, 9, 1)); de = ndi.uniform_filter(tm.astype(np.float32), size=(9, 9, 1))
                e9 = np.where(de > 0.5, en / np.maximum(de, 1e-6), np.nan); e9m = mirror(e9)
                fill = np.where(np.isfinite(e9) & np.isfinite(e9m) & (e9m > 2), e9 / np.where(e9m > 2, e9m, 1), np.nan).astype(np.float32)
                filld = (e9 - e9m).astype(np.float32)
                row["cta_contra_enh"] = float(np.nanmedian(e9[contra]))
            del cta_r
        except Exception as e:
            row["cta_err"] = repr(e)[:200]
        # (vi) voxel sample (penumbra)
        rng_s = np.random.default_rng(3000 + i); out = []
        m_ = pen & covered
        idx = np.flatnonzero(m_ & np.isfinite(nwu))
        if len(idx):
            if len(idx) > 15000:
                idx = np.sort(rng_s.choice(idx, 15000, replace=False))
            g_ = lambda v: v.ravel()[idx].astype(np.float32)
            out.append(pd.DataFrame({"subject_id": r["subject_id"], "region": np.int8(0), "w": np.float32(m_.sum() / len(idx)), "nwu": g_(nwu), "tmax": g_(tmax_f), "rcbf": g_(rcbf),
                                     "rcbv": g_(rcbv), "rmtt": g_(rmtt), "depth": g_(depth), "dcore": g_(dcore), "nbw": g_(nbw), "fill": g_(fill), "filld": g_(filld),
                                     "gm": gm.ravel()[idx], "inf": fin.ravel()[idx].astype(np.int8)}))
        row["_vox"] = pd.concat(out) if out else None
        # (v) deep-learning arrays
        ks = np.where((cov_frac >= 0.6) & (brain.sum(axis=(0, 1)) > 0))[0]
        if len(ks):
            fl = (lambda v: v) if side == "low_x" else (lambda v: v[::-1])
            bx = np.where(brain.any(axis=(1, 2)))[0]; by = np.where(brain.any(axis=(0, 2)))[0]
            L = max(bx[-1] - bx[0], by[-1] - by[0]) + 8; cx0, cy0 = (bx[0] + bx[-1]) // 2, (by[0] + by[-1]) // 2

            def crop(v, fillv=0):
                o_ = np.full((L, L, len(ks)), fillv, np.float32); x0, y0 = cx0 - L // 2, cy0 - L // 2
                xs_, ys_ = max(x0, 0), max(y0, 0); xe, ye = min(x0 + L, v.shape[0]), min(y0 + L, v.shape[1])
                o_[xs_ - x0:xe - x0, ys_ - y0:ye - y0] = v[xs_:xe, ys_:ye][:, :, ks]
                return o_
            zf = 192.0 / L

            def rs(v, order=1):
                return ndi.zoom(crop(v), (zf, zf, 1), order=order, prefilter=False)[:192, :192]
            bm = brain.astype(np.float32)
            chans = [np.clip(tmax_f, 0, 30) / 30 * bm, np.clip(rcbf, 0, 2) / 2 * bm, np.clip(rcbv, 0, 3) / 3 * bm, np.clip(rmtt, 0, 3) / 3 * bm,
                     np.clip(ncct, 0, 80) / 80 * bm, np.clip(mirror(ncct), 0, 80) / 80 * bm, (np.clip(np.nan_to_num(nwu, nan=0.0), -20, 30) + 20) / 50 * bm]
            X_ = np.stack([fl(rs(c)) for c in chans], 0).astype(np.float16)
            M_ = np.stack([fl(rs(m.astype(np.float32), 0)) for m in [brain, hyp, core, pen, fin]], 0).astype(np.uint8)
            os.makedirs(os.path.join(OUT, "dl"), exist_ok=True)
            np.savez_compressed(os.path.join(OUT, "dl", f"{r['subject_id']}.npz"), X=np.transpose(X_, (3, 0, 1, 2)), M=np.transpose(M_, (3, 0, 1, 2)),
                                ml_per_px=np.float32(vox / zf / zf), slices=ks)
    if render:
        score = (pen | fin).sum(axis=(0, 1)); k = int(np.argmax(score))
        ks = sorted({max(0, k - 4), k, min(ncct.shape[2] - 1, k + 4)})
        np.savez_compressed(os.path.join(OUT, f"{r['subject_id']}_v3.npz"), slices=np.array(ks), zooms=np.array(z),
                            ncct=ncct[:, :, ks], tmax=tmax[:, :, ks], dwi=dwi[:, :, ks], final=fin[:, :, ks],
                            brain=brain[:, :, ks], csf=csf[:, :, ks], hyp=hyp[:, :, ks], core=core[:, :, ks],
                            v1_hyp=h1[:, :, ks], v1_core=c1[:, :, ks], lvo=lvo.any(axis=2), midx=midx[ks])
    return row


from multiprocessing import Pool


def work(i):
    try:
        return i, process(i, render=False), None
    except Exception as e:
        return i, None, repr(e)[:300]


rows, errs, VX = [], {}, []
t0 = time.time()
with Pool(3) as pool:
    for i, row, err in pool.imap_unordered(work, SUBJECTS):
        if err:
            errs[i] = err; print("ERROR", i, err, flush=True); continue
        v_ = row.pop("_vox", None)
        if v_ is not None:
            VX.append(v_)
        rows.append(row); print(i, "ok", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "k3_subject.csv"), index=False)
pd.concat(VX).to_parquet(os.path.join(OUT, "k3_voxels.parquet"), index=False)
json.dump({"errors": errs, "minutes": (time.time() - t0) / 60}, open(os.path.join(OUT, "run_log.json"), "w"), indent=1)
