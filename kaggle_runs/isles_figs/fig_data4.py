# Figure 5c data: door-clock CT-to-reperfusion delay (as in the G1 models, eTICI 2c-3, n = 86)
import glob, os
import numpy as np, pandas as pd
OUT = "/kaggle/working"
DOOR = "sub-stroke0001,0.9167;sub-stroke0004,0.8667;sub-stroke0005,1.5958;sub-stroke0006,1.431;sub-stroke0007,1.65;sub-stroke0008,2.1597;sub-stroke0009,2.1703;sub-stroke0010,2.0217;sub-stroke0011,1.6775;sub-stroke0012,2.05;sub-stroke0013,1.8287;sub-stroke0014,2.377;sub-stroke0015,1.878;sub-stroke0016,1.0833;sub-stroke0017,2.6792;sub-stroke0019,1.35;sub-stroke0020,1.2683;sub-stroke0021,1.3992;sub-stroke0022,1.877;sub-stroke0025,1.092;sub-stroke0026,1.9403;sub-stroke0027,2.18;sub-stroke0028,1.4618;sub-stroke0030,1.7355;sub-stroke0033,1.6833;sub-stroke0036,1.6262;sub-stroke0037,2.1197;sub-stroke0043,1.4125;sub-stroke0045,1.2518;sub-stroke0048,1.3435;sub-stroke0049,1.3903;sub-stroke0052,1.7667;sub-stroke0053,1.3672;sub-stroke0054,1.3508;sub-stroke0057,1.2263;sub-stroke0062,2.6497;sub-stroke0068,1.9743;sub-stroke0071,1.9602;sub-stroke0073,1.7922;sub-stroke0074,3.05;sub-stroke0075,1.2333;sub-stroke0076,1.7928;sub-stroke0077,3.993;sub-stroke0078,2.6988;sub-stroke0079,1.0533;sub-stroke0080,2.3752;sub-stroke0081,1.8213;sub-stroke0082,1.585;sub-stroke0083,2.703;sub-stroke0084,2.2317;sub-stroke0085,2.859;sub-stroke0086,1.1403;sub-stroke0087,2.1842;sub-stroke0091,1.2798;sub-stroke0092,1.088;sub-stroke0093,2.1542;sub-stroke0094,0.816;sub-stroke0095,1.4408;sub-stroke0096,2.4135;sub-stroke0097,1.6315;sub-stroke0098,4.5453;sub-stroke0099,1.8317;sub-stroke0101,2.6392;sub-stroke0102,2.0538;sub-stroke0104,5.1423;sub-stroke0106,3.3788;sub-stroke0107,3.369;sub-stroke0108,2.3093;sub-stroke0109,1.7367;sub-stroke0110,2.8205;sub-stroke0111,1.87;sub-stroke0112,2.3763;sub-stroke0113,0.9467;sub-stroke0114,1.8855;sub-stroke0115,2.3583;sub-stroke0116,2.5257;sub-stroke0117,1.197;sub-stroke0118,2.4488;sub-stroke0119,3.3228;sub-stroke0183,2.6638;sub-stroke0184,7.1622;sub-stroke0185,1.5693;sub-stroke0186,2.472;sub-stroke0187,3.6783;sub-stroke0188,1.6343;sub-stroke0189,5.9743"   # subject_id, hours from admission imaging to reperfusion (Door to recanalization - Door to imaging), public ISLES'24 clinical data
T = pd.DataFrame([r.split(",") for r in DOOR.split(";")], columns=["subject_id", "dh"]); T["dh"] = T.dh.astype(float)
print("door table", len(T), T.dh.describe().round(2).to_dict(), flush=True)
V = pd.concat([pd.read_parquet(f, columns=["subject_id", "w", "nwu", "tmax", "inf"]) for f in sorted(glob.glob("/kaggle/input/**/k_voxels.parquet", recursive=True))], ignore_index=True)
V = V.dropna(subset=["nwu", "tmax", "inf"]); V["iw"] = V.w * V.inf
rng = np.random.default_rng(2026); NB = 2000

def boot_rates(df, gcols):
    T_ = df.groupby(["subject_id"] + gcols)[["iw", "w"]].sum().reset_index()
    pats = T_.subject_id.unique(); pid = {s: i for i, s in enumerate(pats)}
    out = []
    for g, d in T_.groupby(gcols):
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

D = V.merge(T, on="subject_id")
D["bin"] = pd.cut(D.dh, [0, 1.5, 2.5, 99], labels=False, right=False); D["water"] = np.where(D.nwu >= 4, "NWU >= 4%", "NWU < 4%")
c4 = boot_rates(D, ["water", "bin"]); c4["label"] = [["< 1.5 h", "1.5-2.5 h", ">= 2.5 h"][int(b)] for b in c4.bin]
c4.to_csv(os.path.join(OUT, "fd4_curve_delay.csv"), index=False); print(c4.round(2), "patients", D.subject_id.nunique(), flush=True)
P = D.groupby(["subject_id", "water"])[["iw", "w"]].sum().reset_index().merge(T, on="subject_id")
P.to_csv(os.path.join(OUT, "fd4_pat_water.csv"), index=False); print("per-patient sums", P.shape, flush=True)
