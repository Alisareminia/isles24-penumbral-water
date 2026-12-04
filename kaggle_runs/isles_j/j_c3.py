"""ISLES'24 Addendum J (plan written before running): NCCT swelling, grey-white loss, CTP-baseline water; based on the K1 voxel sample: NWU + all perfusion maps + geometry (plan: results/paper2_fingerprint_plan.md Addendum G, 2026-12-02); built on tissue pipeline v3 = v2 + robust midline + LVO/Tmax side cross-check (v2 bug: per-slice midline at skull-base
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
import numpy as np, pandas as pd, requests, pyarrow.parquet as pq, nibabel as nib
from scipy import ndimage as ndi

SUBJECTS = list(range(149))[3::4]
RENDER = set()
OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
COLS = ["ctp", "subject_id", "ncct", "tmax", "cbf", "cbv", "mtt", "dwi", "lesion_mask", "lvo_mask", "age", "sex", "nihss_admission", "mrs_3month"]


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


def process(i, render=False):
    p = f"/kaggle/j_{i}_{os.getpid()}.parquet"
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
    # ================= K1 voxel sample (v3 masks unchanged) =================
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
        nwu = np.where(ok, 100 * (1 - hus / np.where(hm > 0, hm, 1)), np.nan)
        # ---- J: perfusion/geometry (as K3)
        cbv, _ = img(r["cbv"]); mtt, _ = img(r["mtt"])
        cbv_f = ndi.median_filter(np.where(perf_ok, cbv, 0), size=(3, 3, 1)); mtt_f = ndi.median_filter(np.where(perf_ok, mtt, 0), size=(3, 3, 1))
        rcbv = cbv_f / max(np.median(cbv_f[contra]), 1e-6); rmtt = mtt_f / max(np.median(mtt_f[contra]), 1e-6); del cbv, mtt, cbv_f, mtt_f
        depth = ndi.distance_transform_edt(brain, sampling=z)
        dcore = ndi.distance_transform_edt(~core, sampling=z) if core.any() else np.full(brain.shape, 99.0, np.float32)
        # ---- J (i) focal swelling: local CSF fraction (15 x 15 mm window over brain voxels), mirror minus ipsilateral
        w15 = (max(3, int(round(15 / z[0])) | 1), max(3, int(round(15 / z[1])) | 1), 1)
        bf_ = ndi.uniform_filter(brain.astype(np.float32), size=w15); cf_ = ndi.uniform_filter(csf.astype(np.float32), size=w15)
        csff = np.where(bf_ > 0.3, cf_ / np.maximum(bf_, 1e-6), np.nan); csfm = mirror(csff)
        swell = (100 * (csfm - csff)).astype(np.float32); del bf_, cf_
        # ---- J (ii) grey-white differentiation loss: local SD of tissue HU (9 x 9), ipsilateral vs mirror
        n2 = ndi.uniform_filter(np.where(tissue_b, ncct, 0).astype(np.float32) ** 2, size=(9, 9, 1))
        mu_ = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan); var_ = np.where(den > 0.5, n2 / np.maximum(den, 1e-6), np.nan) - mu_ ** 2
        sd_ = np.sqrt(np.clip(var_, 0, None)); sdm = mirror(sd_)
        gwd = np.where(np.isfinite(sd_) & np.isfinite(sdm) & (sdm > 0.5), 100 * (1 - sd_ / np.where(sdm > 0.5, sdm, 1)), np.nan).astype(np.float32)
        row["contra_local_sd_med"] = float(np.nanmedian(sd_[contra])); del n2, var_
        # ---- J (iii) CTP-baseline water (registration as H7)
        nwu_ctp = np.full(brain.shape, np.nan, np.float32)
        try:
            bb = r["ctp"]["bytes"]; ct = nib.Nifti1Image.from_bytes(gzip.decompress(bb) if bb[:2] == b"\x1f\x8b" else bb)
            bb = r["ncct"]["bytes"]; nci = nib.Nifti1Image.from_bytes(gzip.decompress(bb) if bb[:2] == b"\x1f\x8b" else bb)
            A4 = np.asanyarray(ct.dataobj).astype(np.float32); nt = A4.shape[-1]
            hd = (A4[..., 0] > 15) & (A4[..., 0] < 60); curve = np.array([A4[..., t][hd].mean() for t in range(nt)])
            b0 = curve[:2].mean(); arr_ = [t for t in range(2, nt) if curve[t] > b0 + 2]
            nb = int(min(max(arr_[0] if arr_ else 8, 2), 8)); base = A4[..., :nb].mean(-1)
            row.update({"ctp_frames": int(nt), "ctp_base_frames": nb, "ctp_arrival": int(arr_[0]) if arr_ else -1})
            fp, mp = f"/kaggle/f{i}_{os.getpid()}.nii.gz", f"/kaggle/m{i}_{os.getpid()}.nii.gz"
            nib.save(nci, fp); nib.save(nib.Nifti1Image(base, ct.affine), mp)
            Fi = sitk.Cast(sitk.ReadImage(fp), sitk.sitkFloat32); Mi = sitk.Cast(sitk.ReadImage(mp), sitk.sitkFloat32)
            for q_ in (fp, mp): os.remove(q_)
            Fc, Mc = sitk.Clamp(Fi, sitk.sitkFloat32, -100, 1500), sitk.Clamp(Mi, sitk.sitkFloat32, -100, 1500)
            init = sitk.CenteredTransformInitializer(Fc, Mc, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)
            R_ = sitk.ImageRegistrationMethod(); R_.SetMetricAsMattesMutualInformation(50); R_.SetMetricSamplingStrategy(R_.RANDOM); R_.SetMetricSamplingPercentage(0.1, 1)
            R_.SetInterpolator(sitk.sitkLinear); R_.SetOptimizerAsRegularStepGradientDescent(2.0, 1e-4, 200); R_.SetOptimizerScalesFromPhysicalShift()
            R_.SetShrinkFactorsPerLevel([4, 2, 1]); R_.SetSmoothingSigmasPerLevel([2, 1, 0]); R_.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn(); R_.SetInitialTransform(init, inPlace=False)
            T_ = R_.Execute(Fc, Mc)
            e_r = sitk.GetArrayFromImage(sitk.Resample(Mi, Fi, T_, sitk.sitkLinear, -3000.0)).transpose(2, 1, 0).astype(np.float32); fov = e_r > -2000
            bf, bm = (ncct > 400) & fov, (e_r > 400) & fov
            row["ctp_skull_dice_fov"] = float(2 * (bf & bm).sum() / max(bf.sum() + bm.sum(), 1))
            tc = tissue_b & fov & (e_r > -20) & (e_r < 100)
            nc_ = ndi.uniform_filter(np.where(tc, e_r, 0).astype(np.float32), size=(9, 9, 1)); dc_ = ndi.uniform_filter(tc.astype(np.float32), size=(9, 9, 1))
            hc_ = np.where(dc_ > 0.5, nc_ / np.maximum(dc_, 1e-6), np.nan); hcm = mirror(hc_)
            okc = np.isfinite(hc_) & np.isfinite(hcm) & (hc_ > 15) & (hc_ < 60) & (hcm > 15) & (hcm < 60) & tc & mirror(tc)
            nwu_ctp = np.where(okc, 100 * (1 - hc_ / np.where(hcm > 0, hcm, 1)), np.nan).astype(np.float32)
            row["ctp_contra_hu"] = float(np.nanmedian(hc_[contra & tc])) if (contra & tc).any() else np.nan
            del A4, e_r, nc_, dc_, hc_, hcm
        except Exception as e:
            row["ctp_err"] = repr(e)[:200]
        rng_s = np.random.default_rng(7000 + i); out = []
        m_ = pen & covered
        idx = np.flatnonzero(m_ & np.isfinite(nwu))
        if len(idx):
            if len(idx) > 15000:
                idx = np.sort(rng_s.choice(idx, 15000, replace=False))
            g_ = lambda v: v.ravel()[idx].astype(np.float32)
            out.append(pd.DataFrame({"subject_id": r["subject_id"], "w": np.float32(m_.sum() / len(idx)), "nwu": g_(nwu), "tmax": g_(tmax_f), "rcbf": g_(rcbf),
                                     "rcbv": g_(rcbv), "rmtt": g_(rmtt), "depth": g_(depth), "dcore": g_(dcore), "swell": g_(swell), "csf_loc": g_(csff),
                                     "gwd": g_(gwd), "nwu_ctp": g_(nwu_ctp), "inf": fin.ravel()[idx].astype(np.int8)}))
        row["_vox"] = pd.concat(out) if out else None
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
pd.DataFrame(rows).to_csv(os.path.join(OUT, "j_subject.csv"), index=False)
pd.concat(VX).to_parquet(os.path.join(OUT, "j_voxels.parquet"), index=False)
json.dump({"errors": errs, "minutes": (time.time() - t0) / 60}, open(os.path.join(OUT, "run_log.json"), "w"), indent=1)
