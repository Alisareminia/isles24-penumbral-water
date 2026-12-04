"""FIGURE DATA ONLY (no new statistics): example-case slices and observed-rate curves for the Tier-1 figures. Reuses kernel L/K code. Kernel K header follows: based on the K1 voxel sample: NWU + all perfusion maps + geometry (plan: results/paper2_fingerprint_plan.md Addendum G, 2026-12-02); built on tissue pipeline v3 = v2 + robust midline + LVO/Tmax side cross-check (v2 bug: per-slice midline at skull-base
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

SUBJECTS = list(range(149))
RENDER = set()
OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
COLS = ["subject_id", "ncct", "tmax", "cbf", "cbv", "mtt", "dwi", "lesion_mask", "lvo_mask", "age", "sex", "nihss_admission", "mrs_3month"]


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
    p = f"/kaggle/k_{i}_{os.getpid()}.parquet"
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
        # ---- K: CSF effacement at 10/15/20 mm, sulcal-only (CSF within 10 mm of the brain surface), patient QC
        def eff(win_mm, cmask):
            w_ = (max(3, int(round(win_mm / z[0])) | 1), max(3, int(round(win_mm / z[1])) | 1), 1)
            bf_ = ndi.uniform_filter(brain.astype(np.float32), size=w_); cf_ = ndi.uniform_filter(cmask.astype(np.float32), size=w_)
            cf = np.where(bf_ > 0.3, cf_ / np.maximum(bf_, 1e-6), np.nan)
            return (100 * (mirror(cf) - cf)).astype(np.float32)
        sw10, sw15, sw20 = eff(10, csf), eff(15, csf), eff(20, csf)
        sw15s = eff(15, csf & (depth < 10))
        csf10 = brain & (ncct_f < 10); csf20 = brain & (ncct_f < 20)
        sw15_h10, sw15_h20 = eff(15, csf10), eff(15, csf20)
        sw15s_h10, sw15s_h20 = eff(15, csf10 & (depth < 10)), eff(15, csf20 & (depth < 10))
        row["csf_share_h10"], row["csf_share_h15"], row["csf_share_h20"] = float(csf10[brain].mean()), float(csf[brain].mean()), float(csf20[brain].mean())
        row["sym_dice"] = dice(brain, mirror(brain))
        away = brain & ~ndi.binary_dilation(hyp, iterations=max(1, int(round(10 / z[0]))))
        awm = away & mirror(away) & ipsi
        row["csf_asym"] = float(100 * (csf[awm].mean() - mirror(csf)[awm].mean())) if awm.sum() > 1000 else np.nan
        rng_s = np.random.default_rng(7000 + i); out = []
        m_ = pen & covered
        idx = np.flatnonzero(m_ & np.isfinite(nwu))
        if len(idx):
            if len(idx) > 15000:
                idx = np.sort(rng_s.choice(idx, 15000, replace=False))
            g_ = lambda v: v.ravel()[idx].astype(np.float32)
            out.append(pd.DataFrame({"subject_id": r["subject_id"], "w": np.float32(m_.sum() / len(idx)), "nwu": g_(nwu), "tmax": g_(tmax_f), "rcbf": g_(rcbf),
                                     "rcbv": g_(rcbv), "rmtt": g_(rmtt), "depth": g_(depth), "dcore": g_(dcore), "sw10": g_(sw10), "sw15": g_(sw15), "sw20": g_(sw20),
                                     "sw15s": g_(sw15s), "sw15_h10": g_(sw15_h10), "sw15_h20": g_(sw15_h20), "sw15s_h10": g_(sw15s_h10), "sw15s_h20": g_(sw15s_h20), "inf": fin.ravel()[idx].astype(np.int8)}))
        row["_vox"] = pd.concat(out) if out else None
    if render:
        cov_sl = covered.any(axis=(0, 1)).astype(float)
        score = ((pen & covered).sum(axis=(0, 1)) + (pen & fin & covered).sum(axis=(0, 1))) * cov_sl
        k = int(np.argmax(score)); R = lambda a: np.rot90(np.asarray(a)[:, :, k])
        np.savez_compressed(os.path.join(OUT, f"case_{r['subject_id']}.npz"), ncct=R(ncct).astype(np.float32), tmax=R(tmax_f).astype(np.float32),
                            dwi=R(dwi).astype(np.float32), brain=R(brain), csf=R(csf), core=R(core), pen=R(pen), hyp=R(hyp), final=R(fin),
                            nwu=R(nwu).astype(np.float32), sw15=R(sw15).astype(np.float32), rcbf=R(rcbf).astype(np.float32),
                            midx=np.float32(midx[k]), zooms=np.array(z, np.float32), slice=np.int32(k))
    return row



# ======================= FIGURE DATA (descriptive only) =======================
import io, glob
PT = pd.read_csv(io.StringIO("""subject_id,idx,tici,onset_to_imaging_min,onset_to_recan_min,im2_nwu_pen_med,pen_cov_ml,pen_lost_cov_ml,mrs90,age,nihss,core_ml
sub-stroke0001,0,2c,112.0,167.0,5.7516,33.7671,3.5002,1.0,61.0,5.0,1.9173
sub-stroke0002,1,2c,,,9.4828,36.6434,34.7122,6.0,85.0,8.0,0.0
sub-stroke0003,2,3,327.0,253.0,1.6836,181.7873,0.1083,1.0,81.0,21.0,2.5217
sub-stroke0004,3,3,145.0,197.0,-0.693,65.3838,1.2556,1.0,89.0,18.0,0.0
sub-stroke0005,4,2c,613.0,708.0,5.9688,65.2634,19.3543,3.0,66.0,18.0,4.1219
sub-stroke0006,5,2c,79.0,164.0,1.8189,172.7821,46.3014,2.0,81.0,21.0,28.7539
sub-stroke0007,6,3,,,4.5331,311.9862,27.9646,5.0,78.0,16.0,32.6601
sub-stroke0008,7,3,46.0,176.0,-1.0989,203.8696,3.0079,3.0,54.0,7.0,0.5192
sub-stroke0009,8,3,,,9.3131,133.0143,6.4331,1.0,40.0,9.0,4.5454
sub-stroke0010,9,3,,,3.9817,35.5998,2.0271,6.0,98.0,16.0,0.9629
sub-stroke0011,10,2c,,,0.303,96.4805,12.5263,1.0,78.0,9.0,4.7212
sub-stroke0012,11,3,72.0,195.0,-3.2859,133.4463,6.352,4.0,76.0,17.0,1.0918
sub-stroke0013,12,3,82.0,192.0,-5.7177,94.1997,0.2853,1.0,80.0,10.0,1.8663
sub-stroke0014,13,2c,,,1.8835,140.6493,87.9284,6.0,86.0,23.0,47.9429
sub-stroke0015,14,3,72.0,184.0,-11.731,136.7911,3.5733,0.0,97.0,10.0,2.4942
sub-stroke0016,15,2c,46.0,111.0,-1.3606,158.1848,5.1296,3.0,76.0,8.0,5.046
sub-stroke0017,16,3,197.0,358.0,3.032,174.5231,75.5156,4.0,74.0,6.0,1.796
sub-stroke0019,17,2c,33.0,114.0,1.5965,64.3678,0.7224,0.0,50.0,5.0,0.6642
sub-stroke0020,18,3,173.0,250.0,0.7943,49.1388,0.3677,0.0,67.0,7.0,2.3337
sub-stroke0021,19,3,146.0,229.0,9.3227,11.6183,1.0701,4.0,88.0,19.0,0.0
sub-stroke0022,20,3,873.0,985.0,-1.6157,253.1009,19.0954,4.0,81.0,22.0,13.3328
sub-stroke0025,21,3,,,-1.8527,97.2079,30.2562,,58.0,21.0,17.8853
sub-stroke0026,22,2c,,,5.9976,106.6399,6.2667,6.0,66.0,8.0,1.8081
sub-stroke0027,23,2c,,,10.2402,85.4478,51.5774,4.0,50.0,18.0,26.8109
sub-stroke0028,24,3,108.0,196.0,3.5426,86.4353,4.4107,1.0,86.0,13.0,0.6485
sub-stroke0030,25,3,45.0,149.0,-0.6413,115.8275,3.2118,0.0,65.0,13.0,2.9514
sub-stroke0033,26,3,,,0.334,31.8412,0.1013,1.0,85.0,10.0,0.3449
sub-stroke0036,27,3,,,-2.6613,96.2406,2.2973,6.0,65.0,4.0,0.3644
sub-stroke0037,28,3,118.0,245.0,3.3527,83.3,9.9994,4.0,82.0,14.0,0.6211
sub-stroke0038,29,3,,217.0,0.7028,15.9235,0.1168,0.0,78.0,2.0,0.0
sub-stroke0040,30,3,573.0,383.0,-0.1473,124.6235,4.324,1.0,48.0,17.0,10.2701
sub-stroke0043,31,3,171.0,255.0,1.309,118.2447,0.8298,1.0,80.0,19.0,1.3695
sub-stroke0045,32,3,159.0,234.0,-1.6258,125.9406,3.4504,2.0,77.0,14.0,0.0
sub-stroke0047,33,2c,149.0,,-1.725,44.998,3.2485,0.0,70.0,18.0,0.86
sub-stroke0048,34,3,57.0,137.0,-1.7586,66.9646,0.177,0.0,79.0,4.0,3.5116
sub-stroke0049,35,3,76.0,160.0,1.6786,93.3569,0.3529,0.0,78.0,1.0,0.0
sub-stroke0052,36,3,,,9.008,30.9028,13.5696,2.0,81.0,6.0,2.0181
sub-stroke0053,37,3,77.0,159.0,0.9281,179.926,2.4373,5.0,79.0,20.0,0.4058
sub-stroke0054,38,3,77.0,158.0,2.566,123.0098,1.8017,0.0,60.0,15.0,3.415
sub-stroke0055,39,2a,,,5.3846,36.6552,0.5403,0.0,67.0,7.0,0.4646
sub-stroke0057,40,3,115.0,189.0,3.0441,59.5934,0.1512,3.0,89.0,8.0,0.0
sub-stroke0062,41,2c,75.0,234.0,3.1997,76.2316,9.5231,1.0,69.0,6.0,0.0
sub-stroke0066,42,2c,,152.0,6.626,6.8694,6.446,4.0,93.0,4.0,0.0
sub-stroke0068,43,3,72.0,191.0,6.4097,77.8321,3.5129,1.0,75.0,6.0,2.9083
sub-stroke0070,44,2c,295.0,,6.6903,113.5521,56.3083,6.0,89.0,16.0,49.5248
sub-stroke0071,45,2c,76.0,194.0,0.273,132.3207,5.3723,0.0,63.0,12.0,5.1429
sub-stroke0073,46,3,134.0,242.0,2.6638,24.6634,2.5201,3.0,80.0,5.0,0.0
sub-stroke0074,47,3,,,3.9722,15.1219,0.0424,1.0,57.0,3.0,0.0
sub-stroke0075,48,3,78.0,152.0,5.7932,193.4112,1.4367,1.0,82.0,14.0,9.1408
sub-stroke0076,49,3,86.0,194.0,-0.4725,63.7777,1.053,0.0,66.0,9.0,0.0
sub-stroke0077,50,3,,,-1.3942,151.5821,4.0678,5.0,84.0,17.0,0.0
sub-stroke0078,51,3,44.0,206.0,6.312,148.9454,47.3732,2.0,58.0,20.0,71.7124
sub-stroke0079,52,3,,,-0.8595,176.7467,0.0398,2.0,74.0,24.0,3.6552
sub-stroke0080,53,2c,41.0,184.0,6.0922,54.082,17.027,,72.0,24.0,122.2127
sub-stroke0081,54,3,203.0,313.0,5.6671,87.9591,14.1614,2.0,52.0,8.0,2.6805
sub-stroke0082,55,3,43.0,138.0,3.6157,136.7056,43.7346,6.0,84.0,20.0,47.6668
sub-stroke0083,56,2c,153.0,315.0,9.2641,27.1174,6.786,6.0,88.0,8.0,0.9626
sub-stroke0084,57,3,,,2.6455,60.1938,0.6025,2.0,74.0,5.0,2.2015
sub-stroke0085,58,3,73.0,244.0,2.8129,112.256,4.0063,3.0,80.0,5.0,0.0
sub-stroke0086,59,3,133.0,201.0,1.4713,104.1453,0.0316,,85.0,16.0,3.5409
sub-stroke0087,60,3,61.0,192.0,4.1974,127.2629,2.9366,3.0,82.0,18.0,5.1999
sub-stroke0088,61,3,477.0,357.0,0.7767,63.9935,4.9586,,80.0,,3.53
sub-stroke0089,62,,,,6.1056,70.8502,10.4889,,54.0,,5.2961
sub-stroke0090,63,2b,54.0,140.0,7.5378,63.1848,11.8453,0.0,59.0,5.0,4.4614
sub-stroke0091,64,3,193.0,269.0,-2.2151,157.7038,0.0525,1.0,87.0,18.0,8.4891
sub-stroke0092,65,3,159.0,224.0,-2.1783,13.1453,0.1474,,82.0,11.0,0.0
sub-stroke0093,66,3,98.0,228.0,2.411,52.0045,5.2762,,41.0,6.0,0.0
sub-stroke0094,67,3,113.0,162.0,-19.7039,37.5773,0.0,,86.0,9.0,3.4375
sub-stroke0095,68,3,,,1.4742,67.3674,45.2515,6.0,90.0,17.0,24.5256
sub-stroke0096,69,3,79.0,224.0,1.3447,109.6952,23.7001,,86.0,17.0,27.0842
sub-stroke0097,70,3,671.0,768.0,5.5638,108.4782,30.9022,6.0,86.0,18.0,0.363
sub-stroke0098,71,3,,,-0.1473,67.5944,17.7713,4.0,51.0,19.0,1.3044
sub-stroke0099,72,3,,,5.0433,108.6614,0.8062,3.0,83.0,10.0,4.2994
sub-stroke0100,73,3,126.0,222.0,,73.8454,0.2202,,83.0,6.0,0.0
sub-stroke0101,74,3,63.0,221.0,0.3311,34.6869,0.1986,6.0,75.0,9.0,0.0
sub-stroke0102,75,3,198.0,321.0,1.7139,41.2357,2.3468,1.0,93.0,5.0,0.0
sub-stroke0103,76,3,,,-4.8634,23.9937,2.4753,0.0,65.0,,1.651
sub-stroke0104,77,3,133.0,441.0,0.9536,137.1819,9.7762,1.0,71.0,6.0,5.7752
sub-stroke0105,78,3,140.0,218.0,,102.5388,7.2381,0.0,82.0,,0.0
sub-stroke0106,79,3,63.0,265.0,7.3545,43.5866,0.3762,1.0,76.0,16.0,0.0
sub-stroke0107,80,3,1081.0,1284.0,2.9707,156.186,71.362,3.0,55.0,13.0,4.9052
sub-stroke0108,81,2c,76.0,215.0,-4.7956,43.1046,2.2863,0.0,83.0,12.0,3.8515
sub-stroke0109,82,3,129.0,234.0,1.4675,86.8182,0.2598,0.0,37.0,9.0,5.1551
sub-stroke0110,83,3,279.0,448.0,7.4003,40.5215,0.5955,6.0,82.0,11.0,27.1779
sub-stroke0111,84,3,692.0,804.0,4.2325,150.3024,3.5008,2.0,79.0,9.0,14.1954
sub-stroke0112,85,2c,869.0,1012.0,2.8331,87.9536,3.052,0.0,63.0,11.0,0.8179
sub-stroke0113,86,3,80.0,137.0,5.3257,166.8645,24.0684,6.0,87.0,20.0,11.9405
sub-stroke0114,87,3,,,0.7843,181.437,42.6335,4.0,79.0,16.0,0.0
sub-stroke0115,88,3,145.0,287.0,2.7802,116.6137,25.0579,,59.0,20.0,74.0399
sub-stroke0116,89,2c,535.0,687.0,-1.7017,230.8602,14.8946,3.0,53.0,16.0,41.6432
sub-stroke0117,90,3,90.0,162.0,1.8341,75.1122,4.5142,4.0,87.0,8.0,0.0
sub-stroke0118,91,3,,,2.722,213.4365,9.0661,1.0,50.0,11.0,0.0
sub-stroke0119,92,2c,212.0,412.0,5.4968,38.7986,0.1619,1.0,40.0,5.0,5.725
sub-stroke0133,93,,,,0.1365,14.9369,2.6707,5.0,57.9178,9.0,0.0
sub-stroke0134,94,,,,2.6282,58.9208,6.0974,,90.0,4.0,2.2374
sub-stroke0135,95,,,,5.4093,135.3901,7.5931,0.0,39.789,15.0,1.6453
sub-stroke0136,96,,,,1.7439,11.6938,1.5129,0.0,34.6685,2.0,0.7759
sub-stroke0137,97,,,,4.5614,117.4479,27.6546,4.0,69.2877,14.0,79.695
sub-stroke0138,98,,,,-0.9035,228.6479,12.6326,1.0,67.3836,6.0,45.405
sub-stroke0139,99,,,,1.1455,187.6605,2.298,1.0,81.3616,16.0,8.7878
sub-stroke0140,100,,,,0.1851,161.0372,5.5567,4.0,39.0575,15.0,35.1391
sub-stroke0141,101,,,,,131.1129,0.0,,74.7397,5.0,3.0128
sub-stroke0142,102,,,,,4.1931,0.0,0.0,39.2411,0.0,0.3172
sub-stroke0143,103,,,,-0.3295,146.3457,1.5799,0.0,56.2164,19.0,5.2244
sub-stroke0144,104,,,,-1.1778,35.4829,3.805,,66.2356,4.0,0.422
sub-stroke0145,105,,,,-3.4483,214.5366,0.0662,0.0,84.1589,6.0,3.5134
sub-stroke0146,106,,,,4.3744,183.4425,2.4441,0.0,50.7151,14.0,7.7287
sub-stroke0147,107,,,,,75.065,0.0,0.0,59.337,2.0,6.3515
sub-stroke0148,108,,,,1.9808,162.6877,2.1985,1.0,78.8137,15.0,10.0752
sub-stroke0149,109,,,,2.5518,102.6429,9.5786,,79.7616,8.0,13.9347
sub-stroke0150,110,,,,4.319,63.0063,8.2939,0.0,82.9973,1.0,4.1949
sub-stroke0151,111,,,,0.6632,332.39,1.056,1.0,68.0521,11.0,4.2305
sub-stroke0152,112,,,,1.6173,30.242,7.2602,,76.6274,6.0,0.0
sub-stroke0153,113,,,,-0.8702,44.8293,36.6127,,80.611,13.0,9.1822
sub-stroke0154,114,,,,7.1976,81.7439,10.4412,6.0,81.1452,2.0,0.4194
sub-stroke0155,115,,,,5.4357,180.7642,50.0364,,90.0,18.0,22.7207
sub-stroke0156,116,,,,3.0572,74.3744,16.9799,0.0,66.6904,6.0,7.7473
sub-stroke0157,117,,,,-1.0226,84.1098,2.9747,0.0,70.274,3.0,4.7102
sub-stroke0158,118,,,,12.0139,55.2191,38.1219,,77.6384,20.0,15.8373
sub-stroke0159,119,,,,-1.0435,20.3943,0.0,2.0,64.1753,14.0,0.0
sub-stroke0161,120,,,,4.2083,200.5683,21.3706,0.0,66.1151,13.0,22.4212
sub-stroke0162,121,,,,1.8229,150.3372,0.0,,88.5342,17.0,4.4608
sub-stroke0163,122,,,,,0.2541,0.0,1.0,69.4548,4.0,0.863
sub-stroke0164,123,,,,2.6683,186.78,25.561,0.0,61.6931,19.0,21.5916
sub-stroke0165,124,,,,2.4727,78.5904,11.4309,0.0,68.8767,1.0,1.0178
sub-stroke0166,125,,,,-0.3423,15.0164,1.944,0.0,47.6575,5.0,0.0
sub-stroke0167,126,,,,0.0,68.5686,15.0179,0.0,43.1808,15.0,10.9872
sub-stroke0168,127,,,,0.1224,156.1618,19.1788,0.0,67.7452,21.0,32.9224
sub-stroke0169,128,,,,4.1334,171.2482,10.0603,0.0,65.3123,9.0,0.0
sub-stroke0170,129,,,,-5.4341,6.1462,0.0,0.0,72.1671,3.0,0.0
sub-stroke0171,130,,,,0.424,129.6752,0.0,0.0,85.3781,15.0,12.4046
sub-stroke0172,131,,,,-4.7165,37.7625,1.1531,3.0,61.074,3.0,1.6521
sub-stroke0173,132,,,,2.7584,245.8571,1.4141,0.0,87.3151,18.0,6.4781
sub-stroke0174,133,,,,6.6219,79.3983,5.9866,0.0,65.4822,10.0,11.7146
sub-stroke0175,134,,,,-3.4292,46.4986,1.1742,0.0,75.9836,5.0,1.7304
sub-stroke0176,135,,,,1.4307,126.7097,1.9524,0.0,60.5616,16.0,3.3154
sub-stroke0177,136,,,,-1.1589,142.6542,5.5465,0.0,54.1397,14.0,33.703
sub-stroke0178,137,,,,3.6099,16.9736,9.0828,2.0,76.9479,8.0,10.0727
sub-stroke0179,138,,,,8.7189,6.3063,0.2882,0.0,29.9397,6.0,0.4588
sub-stroke0180,139,,,,0.9569,57.6659,3.007,0.0,77.9753,5.0,4.0115
sub-stroke0181,140,,,,-0.3515,51.7929,13.712,1.0,53.0932,3.0,5.3121
sub-stroke0182,141,,,,1.1476,131.8445,1.3259,0.0,82.1178,14.0,2.6816
sub-stroke0183,142,3,1224.0,1384.0,8.2394,8.8676,2.3232,1.0,58.0,4.0,2.1849
sub-stroke0184,143,3,,,12.8771,20.502,0.3664,4.0,90.0,3.0,0.0
sub-stroke0185,144,3,138.0,232.0,-2.5694,53.1029,1.1275,4.0,72.0,14.0,0.0
sub-stroke0186,145,3,,,-2.263,77.2584,3.8302,0.0,62.0,2.0,0.8644
sub-stroke0187,146,2c,,,1.8244,149.4706,57.682,4.0,77.0,8.0,13.3812
sub-stroke0188,147,3,,,1.7473,52.599,5.1762,1.0,79.0,3.0,0.8447
sub-stroke0189,148,3,232.0,591.0,4.9979,120.7108,14.9144,2.0,81.0,7.0,0.5178
"""))
V = pd.concat([pd.read_parquet(f, columns=["subject_id", "w", "nwu", "tmax", "sw15", "inf"]) for f in sorted(glob.glob("/kaggle/input/**/k_voxels.parquet", recursive=True))], ignore_index=True)
V = V.dropna(subset=["nwu", "tmax", "inf"]); V["iw"] = V.w * V.inf
print("voxels", len(V), "patients", V.subject_id.nunique(), flush=True)
rng = np.random.default_rng(2026); NB = 2000


def boot_rates(df, gcols, label_fn=None):
    """Voxel-weighted % infarcted per group; 95% CI by patient bootstrap (multinomial weights)."""
    T = df.groupby(["subject_id"] + gcols)[["iw", "w"]].sum().reset_index()
    pats = T.subject_id.unique(); pid = {s: i for i, s in enumerate(pats)}
    out = []
    for g, d in T.groupby(gcols):
        IW = np.zeros(len(pats)); W = np.zeros(len(pats))
        IW[[pid[s] for s in d.subject_id]] = d.iw.values; W[[pid[s] for s in d.subject_id]] = d.w.values
        C = rng.multinomial(len(pats), np.full(len(pats), 1 / len(pats)), size=NB)
        bs = 100 * (C @ IW) / np.maximum(C @ W, 1e-9)
        g = g if isinstance(g, tuple) else (g,)
        out.append({**dict(zip(gcols, g)), "pct": 100 * IW.sum() / W.sum(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                    "n_pat": int((W > 0).sum()), "vol_share": W.sum()})
    o = pd.DataFrame(out)
    o["vol_share"] = o.vol_share / (o.groupby(gcols[0]).vol_share.transform("sum") if len(gcols) > 1 else o.vol_share.sum())
    return o


# 1. infarction by water bin within two hypoperfusion strata
E = [-np.inf, -2, 0, 2, 4, 6, 8, np.inf]; L = ["< -2", "-2 to 0", "0 to 2", "2 to 4", "4 to 6", "6 to 8", ">= 8"]
V["bin"] = pd.cut(V.nwu, E, labels=False, right=False); V["stratum"] = np.where(V.tmax >= 10, "Tmax >= 10 s", "Tmax 6-10 s")
c1 = boot_rates(V, ["stratum", "bin"]); c1["label"] = [L[int(b)] for b in c1.bin]; c1["x"] = [[-3, -1, 1, 3, 5, 7, 9][int(b)] for b in c1.bin]
c1.to_csv(os.path.join(OUT, "fd_curve_nwu_tmax.csv"), index=False); print(c1.round(2), flush=True)
c1b = boot_rates(V, ["bin"]); c1b["label"] = [L[int(b)] for b in c1b.bin]; c1b.to_csv(os.path.join(OUT, "fd_curve_nwu_all.csv"), index=False)

# 2. within-patient dose-response: quintiles of water inside each patient's own penumbra
Q = V[V.groupby("subject_id").nwu.transform("size") >= 300].copy()
Q["q"] = Q.groupby("subject_id").nwu.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
pp = Q.groupby(["subject_id", "q"]).agg(inf=("inf", "mean"), nwu=("nwu", "mean")).reset_index()
piv = pp.pivot(index="subject_id", columns="q", values="inf").values * 100; nw = pp.groupby("q").nwu.mean().values
bs = np.array([piv[rng.integers(0, len(piv), len(piv))].mean(0) for _ in range(NB)])
pd.DataFrame({"quintile": np.arange(1, 6), "mean_nwu": nw, "pct": piv.mean(0), "lo": np.percentile(bs, 2.5, 0), "hi": np.percentile(bs, 97.5, 0),
              "rel_to_q1": piv.mean(0) / piv.mean(0)[0], "n_pat": len(piv)}).to_csv(os.path.join(OUT, "fd_within_patient.csv"), index=False)
print("within-patient", piv.mean(0).round(2), flush=True)

# 3. infarction by focal swelling (CSF effacement, 15 mm) in low- and high-water penumbra
S = V.dropna(subset=["sw15"]).copy()
SE = [-np.inf, -10, -3, 3, 10, 20, np.inf]; SL = ["<= -10", "-10 to -3", "-3 to 3", "3 to 10", "10 to 20", "> 20"]
S["bin"] = pd.cut(S.sw15, SE, labels=False, right=False); S["water"] = np.where(S.nwu >= 2, "NWU >= 2%", "NWU < 2%")
c3 = boot_rates(S, ["water", "bin"]); c3["label"] = [SL[int(b)] for b in c3.bin]; c3["x"] = [[-14, -6.5, 0, 6.5, 15, 26][int(b)] for b in c3.bin]
c3.to_csv(os.path.join(OUT, "fd_curve_swelling.csv"), index=False); print(c3.round(2), flush=True)
c3b = boot_rates(S, ["bin"]); c3b["label"] = [SL[int(b)] for b in c3b.bin]; c3b.to_csv(os.path.join(OUT, "fd_curve_swelling_all.csv"), index=False)

# 4. delay from imaging to reperfusion (eTICI 2c-3), low- vs water-laden penumbra
PT["delay_h"] = (PT.onset_to_recan_min - PT.onset_to_imaging_min) / 60
D = V.merge(PT[PT.tici.isin(["2c", "3"]) & PT.delay_h.notna()][["subject_id", "delay_h"]], on="subject_id")
D["bin"] = pd.cut(D.delay_h, [0, 1.5, 2.5, 99], labels=False, right=False); D["water"] = np.where(D.nwu >= 4, "NWU >= 4%", "NWU < 4%")
c4 = boot_rates(D, ["water", "bin"]); c4["label"] = [["< 1.5 h", "1.5-2.5 h", ">= 2.5 h"][int(b)] for b in c4.bin]
c4.to_csv(os.path.join(OUT, "fd_curve_delay.csv"), index=False); print(c4.round(2), "patients", D.subject_id.nunique(), flush=True)

# 5. patient table for the water-vs-clock scatter (descriptive)
PT[["subject_id", "tici", "onset_to_imaging_min", "im2_nwu_pen_med", "pen_cov_ml", "pen_lost_cov_ml", "mrs90"]].to_csv(os.path.join(OUT, "fd_patients.csv"), index=False)

# 6. example cases: high- and low-water (as in earlier figures) + the clearest swelling-without-hypodensity case (rule fixed here)
ms = S.groupby("subject_id").apply(lambda g: np.average(g.sw15, weights=g.w)).rename("sw_mean").reset_index().merge(PT, on="subject_id")
cand = ms[(ms.pen_cov_ml >= 30) & (ms.im2_nwu_pen_med < 3)].sort_values("sw_mean", ascending=False)
print(cand.head(8)[["subject_id", "sw_mean", "im2_nwu_pen_med", "pen_cov_ml", "pen_lost_cov_ml"]], flush=True)
cases = ["sub-stroke0078", "sub-stroke0091"] + [s for s in cand.subject_id if s not in ("sub-stroke0078", "sub-stroke0091")][:2]
ms[ms.subject_id.isin(cases)].to_csv(os.path.join(OUT, "fd_cases.csv"), index=False)
for s in cases:
    i = int(PT.loc[PT.subject_id == s, "idx"].iloc[0])
    try:
        process(i, render=True); print("case", s, "ok", flush=True)
    except Exception as e:
        print("case", s, "ERROR", repr(e)[:300], flush=True)
