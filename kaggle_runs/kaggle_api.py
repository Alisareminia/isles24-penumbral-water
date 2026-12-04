"""Minimal Kaggle API helper using the bearer token at ~/.kaggle/access_token (see ~/projects/KAGGLE_API.md).
Usage: python kaggle_api.py status <slug> | wait <slug> | output <slug> <dest_dir> | push <script.py> <slug> [internet] [gpu]"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import requests

BASE = "https://www.kaggle.com/api/v1"
H = {"Authorization": f"Bearer {open(os.path.expanduser('~/.kaggle/access_token')).read().strip()}"}
USER = "alisaremi"


def status(slug):
    r = requests.get(f"{BASE}/kernels/status", params={"userName": USER, "kernelSlug": slug}, headers=H, timeout=60)
    return r.json() if r.ok else {"status": f"HTTP {r.status_code}", "body": r.text[:200]}


def output(slug, dest):
    os.makedirs(dest, exist_ok=True)
    r = requests.get(f"{BASE}/kernels/output", params={"userName": USER, "kernelSlug": slug}, headers=H, timeout=120).json()
    for f in r.get("files", []):
        name = f.get("fileName") or f.get("name")
        path = os.path.join(dest, os.path.basename(name))
        if os.environ.get("OUTSKIP") and __import__("re").search(os.environ["OUTSKIP"], name):
            continue
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        for k in range(5):
            try:
                open(path, "wb").write(requests.get(f["url"], timeout=600).content)
                break
            except Exception:
                time.sleep(5 * (k + 1))
    print("files:", len(r.get("files", [])))
    if r.get("log"):
        open(os.path.join(dest, "kernel_log.txt"), "w").write(r["log"] if isinstance(r["log"], str) else json.dumps(r["log"]))
        print("saved log")


def push(script, slug, internet=True, gpu=False):
    body = {"slug": f"{USER}/{slug}", "newTitle": slug, "text": open(script).read(), "language": "python", "kernelType": "script",
            "isPrivate": True, "enableGpu": gpu, "enableInternet": internet, "datasetDataSources": [], "competitionDataSources": [],
            "kernelDataSources": [k for k in os.environ.get("KSRC", "").split(",") if k], "categoryIds": []}
    if os.environ.get("MSHAPE"):
        body["machineShape"] = os.environ["MSHAPE"]
    r = requests.post(f"{BASE}/kernels/push", headers={**H, "Content-Type": "application/json"}, data=json.dumps(body), timeout=120)
    print(r.status_code, r.text[:400])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        print(status(sys.argv[2]))
    elif cmd == "wait":
        while True:
            try:
                s = status(sys.argv[2])
            except Exception:
                time.sleep(60); continue  # transient network error: keep waiting
            st = str(s.get("status", "")).lower()
            if any(x in st for x in ["complete", "error", "cancel", "http"]):
                print(s); break
            time.sleep(30)
    elif cmd == "output":
        output(sys.argv[2], sys.argv[3])
    elif cmd == "push":
        push(sys.argv[2], sys.argv[3], internet=(len(sys.argv) <= 4 or sys.argv[4] != "nointernet"), gpu=(len(sys.argv) > 5 and sys.argv[5] == "gpu"))
