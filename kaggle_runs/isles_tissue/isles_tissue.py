"""Kaggle job: ISLES'24 (149 training cases, Hugging Face mirror of Zenodo v7) tissue measures per patient.

Per subject (all maps already co-registered to NCCT space):
  brain      : CBF > 0 and Tmax > -30 (valid perfusion voxels)
  side       : hemisphere with the larger Tmax > 6 s volume (x split at the brain-mask centroid)
  rCBF       : CBF / median CBF of brain voxels in the contralateral hemisphere
  hypoperf   : Tmax > 6 s                                   (RAPID-style)
  core       : rCBF < 0.30 within Tmax > 6 s                (RAPID-style; restricting to hypoperfused tissue removes CSF)
  penumbra   : hypoperf minus core;  mismatch ratio = hypoperf / core
  final      : follow-up MRI infarct mask (provided)
  growth     : final - core;  penumbra lost = |final ∩ penumbra|;  salvage = 1 - lost / penumbra
Then: clinical files (incl. mTICI) are extracted from the Zenodo 7z via HTTP range requests (time-capped).
Outputs (/kaggle/working): isles_tissue.csv, phenotype/*, run_log.json
"""
import io, os, gzip, json, time, subprocess, sys, threading
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "py7zr", "nibabel", "pyarrow"], check=False)
import numpy as np, requests, pyarrow.parquet as pq, nibabel as nib, pandas as pd

OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-{:05d}-of-00149.parquet"
COLS = ["subject_id", "tmax", "cbf", "lesion_mask", "lvo_mask", "age", "sex", "nihss_admission", "mrs_admission", "mrs_3month"]
log = {"errors": {}}


def fetch(url, path, tries=6):
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for ch in r.iter_content(8 << 20):
                        f.write(ch)
            return True
        except Exception as e:
            time.sleep(5 * (k + 1)); last = e
    raise last


def img(v):
    b = v["bytes"]
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    im = nib.Nifti1Image.from_bytes(b)
    return np.asanyarray(im.dataobj).astype(np.float32), im.header.get_zooms()[:3]


rows = []
t0 = time.time()
for i in range(149):
    p = f"/kaggle/tmp_{i}.parquet"
    try:
        fetch(HF.format(i), p)
        r = pq.read_table(p, columns=COLS).to_pylist()[0]
        tmax, z = img(r["tmax"]); cbf, _ = img(r["cbf"]); les, _ = img(r["lesion_mask"])
        try:
            lvo, _ = img(r["lvo_mask"])
        except Exception:
            lvo = None
        vox = float(np.prod(z)) / 1000.0  # mL
        brain = (cbf > 0) & (tmax > -29) & np.isfinite(tmax) & np.isfinite(cbf)
        xs = np.where(brain)[0]
        mid = int(np.median(xs)) if len(xs) else tmax.shape[0] // 2
        hyp = brain & (tmax > 6)
        left, right = hyp[:mid].sum(), hyp[mid:].sum()
        side = "low_x" if left >= right else "high_x"
        contra = np.zeros_like(brain);
        if side == "low_x":
            contra[mid:] = brain[mid:]
        else:
            contra[:mid] = brain[:mid]
        ref = np.median(cbf[contra]) if contra.sum() > 100 else np.median(cbf[brain])
        rcbf = cbf / ref if ref > 0 else cbf * np.nan
        core = hyp & (rcbf < 0.30)
        pen = hyp & ~core
        fin = les > 0.5
        row = {"idx": i, "subject_id": r["subject_id"], "age": r["age"], "sex": r["sex"], "nihss": r["nihss_admission"],
               "mrs_adm": r["mrs_admission"], "mrs90": r["mrs_3month"], "vox_ml": vox,
               "hypoperf_ml": hyp.sum() * vox, "core_ml": core.sum() * vox, "penumbra_ml": pen.sum() * vox,
               "final_ml": fin.sum() * vox, "final_in_core_ml": (fin & core).sum() * vox,
               "final_in_pen_ml": (fin & pen).sum() * vox, "final_outside_hyp_ml": (fin & ~hyp).sum() * vox,
               "core_rcbf20_ml": (hyp & (rcbf < 0.20)).sum() * vox, "core_rcbf38_ml": (hyp & (rcbf < 0.38)).sum() * vox,
               "hyp_tmax10_ml": (brain & (tmax > 10)).sum() * vox, "ref_cbf": ref, "side": side,
               "lvo_ml": (lvo > 0.5).sum() * vox if lvo is not None else np.nan}
        rows.append(row)
        print(i, r["subject_id"], {k: round(v, 1) for k, v in row.items() if k.endswith("_ml")}, flush=True)
    except Exception as e:
        log["errors"][i] = repr(e)[:300]; print("ERROR", i, e, flush=True)
    finally:
        if os.path.exists(p):
            os.remove(p)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "isles_tissue.csv"), index=False)
log["imaging_minutes"] = (time.time() - t0) / 60


# ---------------------------------------------------------------- phenotype (mTICI etc.) from Zenodo 7z
class Deadline(Exception):
    pass


class HTTPFile(io.RawIOBase):
    def __init__(self, url, deadline):
        self.url, self.pos, self.deadline = url, 0, deadline
        self.size = int(requests.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])
        self.fetched = 0
    def seekable(self): return True
    def readable(self): return True
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def tell(self): return self.pos
    def readinto(self, b):
        if time.time() > self.deadline:
            raise Deadline()
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        for k in range(5):
            try:
                rr = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=600, allow_redirects=True)
                data = rr.content; break
            except Exception:
                time.sleep(5 * (k + 1))
        b[:len(data)] = data; self.pos += len(data); self.fetched += len(data); return len(data)


try:
    import py7zr
    t1 = time.time()
    hf = HTTPFile("https://zenodo.org/records/17652035/files/train.7z?download=1", deadline=time.time() + 6 * 3600)
    with py7zr.SevenZipFile(io.BufferedReader(hf, buffer_size=64 << 20), "r") as z:
        names = z.getnames()
        targets = [n for n in names if n.startswith("train/phenotype/") and n.lower().endswith((".csv", ".xlsx", ".tsv", ".json"))]
        targets += [n for n in names if n.endswith("clinical_data-description.xlsx")]
        log["pheno_targets"] = len(targets)
        z.extract(path=os.path.join(OUT, "pheno_raw"), targets=targets)
    log["pheno_minutes"] = (time.time() - t1) / 60; log["pheno_gb_fetched"] = hf.fetched / 1e9
except Deadline:
    log["pheno_error"] = "time cap reached"
except Exception as e:
    log["pheno_error"] = repr(e)[:500]

json.dump(log, open(os.path.join(OUT, "run_log.json"), "w"), indent=1, default=str)
print(json.dumps(log, default=str)[:3000])
