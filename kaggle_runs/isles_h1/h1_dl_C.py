"""Paper 2 Addendum H, H1 (written before running): deep-learning ablation of admission NCCT for penumbral fate.
2D U-Net (4 levels, 16-128 ch), loss BCE + soft Dice inside the ipsilateral hypoperfused tissue, 60 epochs, Adam 1e-3,
batch 16, up-down flip + rotation +/-10 deg + per-channel intensity jitter 0.9-1.1, 5-fold patient-grouped CV (same folds for
all arms), 3 seeds per arm averaged. Arms: A perfusion (Tmax, rCBF, rCBV, rMTT); B = A + NCCT + mirrored NCCT; C = A + NWU map.
Inputs: dl/*.npz from the K3 kernels (X [S,7,192,192]: tmax, rcbf, rcbv, rmtt, ncct, ncct_mirror, nwu; M [S,5,...]: brain,
hyp, core, pen, final). Outputs (per arm, out-of-fold, seed-averaged): predictions for every hypoperfused pixel."""
import glob, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("H1_SMOKE") == "1"
ROOT = os.environ.get("H1_ROOT", "/kaggle/input")
OUT = os.environ.get("H1_OUT", "/kaggle/working")
EPOCHS = 2 if SMOKE else 60
SEEDS = [0] if SMOKE else [0, 1, 2]
ARMS = {k: v for k, v in {"A": [0, 1, 2, 3], "B": [0, 1, 2, 3, 4, 5], "C": [0, 1, 2, 3, 6]}.items() if k == "C"}
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)

files = sorted(set(glob.glob(os.path.join(ROOT, "**", "sub-stroke*.npz"), recursive=True)), key=os.path.basename)
seen, P = set(), []
for f in files:
    sid = os.path.basename(f)[:-4]
    if sid in seen:
        continue
    seen.add(sid); d = np.load(f)
    P.append({"sid": sid, "X": torch.from_numpy(d["X"].astype(np.float16)), "M": torch.from_numpy(d["M"].astype(np.uint8)), "ml": float(d["ml_per_px"])})
print("patients", len(P), flush=True)
rng = np.random.default_rng(2026)
fold = rng.permutation(np.arange(len(P)) % 5)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin, ch=(16, 32, 64, 128)):
        super().__init__()
        self.enc = nn.ModuleList(); c = cin
        for o in ch:
            self.enc.append(block(c, o)); c = o
        self.mid = block(ch[-1], ch[-1])
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        for o in reversed(ch[:-1]):
            self.up.append(nn.ConvTranspose2d(c, o, 2, stride=2)); self.dec.append(block(2 * o, o)); c = o
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        sk = []
        for k, e in enumerate(self.enc):
            x = e(x)
            if k < len(self.enc) - 1:
                sk.append(x); x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for u, d in zip(self.up, self.dec):
            x = u(x); x = d(torch.cat([x, sk.pop()], 1))
        return self.head(x)


def augment(x, m):
    b = x.shape[0]
    fl = torch.rand(b, device=x.device) < 0.5
    x = torch.where(fl[:, None, None, None], x.flip(3), x); m = torch.where(fl[:, None, None, None], m.flip(3), m)
    ang = (torch.rand(b, device=x.device) * 20 - 10) * np.pi / 180
    th = torch.zeros(b, 2, 3, device=x.device); th[:, 0, 0] = torch.cos(ang); th[:, 0, 1] = -torch.sin(ang); th[:, 1, 0] = torch.sin(ang); th[:, 1, 1] = torch.cos(ang)
    g = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, g, mode="bilinear", align_corners=False); m = F.grid_sample(m, g, mode="nearest", align_corners=False)
    x = x * (0.9 + 0.2 * torch.rand(b, x.shape[1], 1, 1, device=x.device))
    return x, m


def loss_fn(logit, y, reg):
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    bce = (bce * reg).sum() / reg.sum().clamp(min=1)
    p = torch.sigmoid(logit) * reg; t = y * reg
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


def stack(ids, chans):
    X = torch.cat([P[i]["X"][:, chans] for i in ids]); M = torch.cat([P[i]["M"] for i in ids])
    keep = M[:, 1].flatten(1).any(1)
    return X[keep], M[keep]


res = {a: {} for a in ARMS}
t0 = time.time()
for arm, chans in ARMS.items():
    for f in range(5):
        tr = [i for i in range(len(P)) if fold[i] != f]; te = [i for i in range(len(P)) if fold[i] == f]
        Xtr, Mtr = stack(tr, chans); Xtr = Xtr.to(dev); Mtr = Mtr.to(dev)
        preds = {i: torch.zeros(P[i]["M"].shape[0], 192, 192) for i in te}
        for seed in SEEDS:
            torch.manual_seed(1000 * seed + 10 * f + len(chans)); g = torch.Generator(device="cpu").manual_seed(seed)
            net = UNet(len(chans)).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
            scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
            n = Xtr.shape[0]
            for ep in range(EPOCHS):
                net.train(); perm = torch.randperm(n, generator=g)
                for s in range(0, n, 16):
                    b = perm[s:s + 16].to(dev)
                    x, m = augment(Xtr[b].float(), Mtr[b].float())
                    with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
                        lo = net(x)
                    l = loss_fn(lo.float(), m[:, 4:5], m[:, 1:2])
                    opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update()
            net.eval()
            with torch.no_grad():
                for i in te:
                    x = P[i]["X"][:, chans].float().to(dev)
                    with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
                        pr = torch.sigmoid(net(x).float())[:, 0].cpu()
                    preds[i] += pr / len(SEEDS)
            print(f"arm {arm} fold {f} seed {seed} done, last loss {l.item():.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
        for i in te:
            M = P[i]["M"]; hyp = M[:, 1].bool()
            res[arm][P[i]["sid"]] = {"p": preds[i][hyp].numpy().astype(np.float16), "y": M[:, 4][hyp].numpy().astype(np.uint8),
                                     "pen": M[:, 3][hyp].numpy().astype(np.uint8), "core": M[:, 2][hyp].numpy().astype(np.uint8), "ml": P[i]["ml"]}
        del Xtr, Mtr; torch.cuda.empty_cache() if dev == "cuda" else None
    flat = {}
    for sid, d in res[arm].items():
        for k in ["p", "y", "pen", "core"]:
            flat[f"{sid}|{k}"] = d[k]
        flat[f"{sid}|ml"] = np.float32(d["ml"])
    np.savez_compressed(os.path.join(OUT, f"h1_pred_{arm}.npz"), **flat)
    print("saved arm", arm, flush=True)
json.dump({"patients": len(P), "fold": {P[i]["sid"]: int(fold[i]) for i in range(len(P))}, "minutes": (time.time() - t0) / 60, "epochs": EPOCHS, "seeds": SEEDS},
          open(os.path.join(OUT, "h1_log_C.json"), "w"), indent=1)
