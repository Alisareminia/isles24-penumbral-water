"""Kaggle probe for ISLES'24: inspect one Hugging Face subject and try to read the clinical (phenotype) files,
including mTICI, from the Zenodo 7z archive via HTTP range requests (no full download)."""
import io, os, gzip, json, time, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "py7zr", "nibabel", "pyarrow"], check=False)
import numpy as np, requests, pyarrow.parquet as pq, nibabel as nib

OUT = "/kaggle/working"
log = {}
t0 = time.time()
url = "https://huggingface.co/datasets/hugging-science/isles24-stroke/resolve/main/data/train-00000-of-00149.parquet"
r = requests.get(url, timeout=600); open("s0.parquet", "wb").write(r.content)
t = pq.read_table("s0.parquet")
log["schema"] = str(t.schema)
row = t.slice(0, 1).to_pylist()[0]


def to_img(v):
    b = v["bytes"] if isinstance(v, dict) else v
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    return nib.Nifti1Image.from_bytes(b)


info = {}
for k, v in row.items():
    if isinstance(v, (dict, bytes)) and v:
        try:
            im = to_img(v); a = np.asanyarray(im.dataobj)
            info[k] = {"shape": list(a.shape), "zooms": [float(z) for z in im.header.get_zooms()], "dtype": str(a.dtype),
                       "min": float(np.nanmin(a)), "p50": float(np.nanpercentile(a, 50)), "p99": float(np.nanpercentile(a, 99)),
                       "max": float(np.nanmax(a)), "affine_diag": [float(x) for x in np.diag(im.affine)[:3]]}
        except Exception as e:
            info[k] = {"error": str(e)[:200], "type": type(v).__name__, "keys": list(v.keys()) if isinstance(v, dict) else None}
    else:
        info[k] = v
log["subject0"] = info
log["hf_seconds"] = time.time() - t0


# ---- try reading phenotype files from the Zenodo 7z with range requests
class HTTPFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(requests.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])
        self.fetched = 0
    def seekable(self): return True
    def readable(self): return True
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def tell(self): return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        rr = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=300, allow_redirects=True)
        data = rr.content; b[:len(data)] = data; self.pos += len(data); self.fetched += len(data); return len(data)


try:
    import py7zr
    z_url = "https://zenodo.org/records/17652035/files/train.7z?download=1"
    hf = HTTPFile(z_url)
    t1 = time.time()
    with py7zr.SevenZipFile(io.BufferedReader(hf, buffer_size=8 << 20), "r") as z:
        names = z.getnames()
        log["7z_n_files"] = len(names)
        pheno = [n for n in names if "phenotype" in n]
        log["7z_pheno_examples"] = pheno[:8]; log["7z_n_pheno"] = len(pheno)
        log["7z_solid"] = bool(getattr(z, "archiveinfo", lambda: None)() and z.archiveinfo().solid)
        log["7z_header_bytes_fetched"] = hf.fetched
        log["7z_header_seconds"] = time.time() - t1
        log["7z_examples"] = names[:15]
except Exception as e:
    log["7z_error"] = repr(e)[:500]

json.dump(log, open(os.path.join(OUT, "probe.json"), "w"), indent=1, default=str)
print(json.dumps(log, indent=1, default=str)[:6000])
