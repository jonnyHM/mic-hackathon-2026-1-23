"""Train the AI-DIC network (dic.learn) on synthetic pairs, CPU.
python scripts/train_aidic.py [--n_train 24000] [--minutes 25]
Textures: speckle (generated) and crops of the two real reference images (data/real/*.npz 'ref' only; the
current images are never used). Writes models/aidic.pt and results/aidic_train.json (losses, calibration)."""
import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dic.learn import build_model, make_dataset  # noqa: E402

K90 = np.sqrt(2 * np.log(10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=12000)
    ap.add_argument("--n_val", type=int, default=800)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--textures", choices=["real", "semlike", "both"], default="real",
                    help="texture source besides speckle: crops of the real references, SEM-like synthetic textures "
                         "(dic.realistic, matched to the real images' spectrum and histogram), or both")
    ap.add_argument("--sem-aug", action="store_true", help="SEM augmentations: row-shift scan distortion, noise up to 0.08")
    ap.add_argument("--crack-gap", action="store_true", help="draw opened cracks as dark gaps in the current image")
    ap.add_argument("--extra-tex", default="", help="folder of extra real SEM images used as textures (training only, "
                    "never committed); the bottom 8 %% (info bar) is cut")
    ap.add_argument("--holdout", default="", help="comma-separated file-name substrings of --extra-tex images kept out")
    ap.add_argument("--tag", default="", help="suffix for models/aidic{tag}.pt and results/aidic_train{tag}.json")
    ap.add_argument("--large-strain", type=float, default=0.0, help="share of training pairs with large normal "
                    "strain (up to 15 %%, Poisson 0.2-0.5) on top of the usual +-3 %%")
    a = ap.parse_args()
    os.environ["AIDIC_LARGE_STRAIN"] = str(a.large_strain)  # read by dic.learn in the data workers
    torch.manual_seed(a.seed)
    real = [np.load(f)["ref"] for f in sorted((ROOT / "data" / "real").glob("*.npz"))]
    tex = list(real) if a.textures in ("real", "both") else []  # copy: the loop below iterates over real
    if a.textures in ("semlike", "both"):
        from dic.realistic import spectrum_stats, texture as semtex
        for i, r in enumerate(real):
            for k in range(3):  # three independent 2048 px textures per real image
                st = spectrum_stats(r)
                t = semtex(st, (1024, 1024), S=2, seed=500 + 10 * i + k)  # 2048 x 2048 values
                q = st["quantiles"]
                tex.append(np.interp(t, np.quantile(t, np.linspace(0, 1, 256)), q).astype(np.uint8))
    if a.extra_tex:
        import cv2
        hold = [h for h in a.holdout.split(",") if h]
        for f in sorted(Path(a.extra_tex).iterdir()):
            if f.suffix.lower() not in (".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp") or any(h in f.name for h in hold):
                continue
            im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            tex.append(np.ascontiguousarray(im[: int(im.shape[0] * 0.92)]))
            print("extra texture", f.name, tex[-1].shape, flush=True)
    t0 = time.time()
    # chunks are cached on disk so that a container restart does not lose the generated data
    cache = ROOT / "data" / "train_cache"; cache.mkdir(parents=True, exist_ok=True)
    chunks = 12
    todo = [i for i in range(chunks) if not (cache / f"{a.tag}_{i}.npz").exists()]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(2) as ex:
        futs = {ex.submit(make_dataset, a.n_train // chunks, 10_000 + i, tex, a.crack_gap, a.sem_aug): i for i in todo}
        for fu in futs:
            X_, Y_ = fu.result(); i = futs[fu]
            np.savez(cache / f"{a.tag}_{i}.npz", X=X_.astype(np.float16), Y=Y_)
            print("chunk", i, "saved", flush=True)
    parts = [np.load(cache / f"{a.tag}_{i}.npz") for i in range(chunks)]
    Xtr = np.concatenate([p["X"] for p in parts]); Ytr = np.concatenate([p["Y"] for p in parts])
    del parts
    vf = cache / f"{a.tag}_val.npz"
    if not vf.exists():
        Xva, Yva = make_dataset(a.n_val, 20_000, tex, a.crack_gap, a.sem_aug)
        np.savez(vf, X=Xva.astype(np.float16), Y=Yva)
    v = np.load(vf); Xva, Yva = v["X"].astype(np.float32), v["Y"]
    print(f"data {Xtr.shape} in {time.time() - t0:.0f} s; DIS residual rms train {np.sqrt((Ytr ** 2).mean()):.4f}",
          flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Colab GPU if present
    print("device", dev, flush=True)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xv, Yv = torch.from_numpy(Xva), torch.from_numpy(Yva)
    b = 8  # border excluded from the loss
    hist = []
    t1 = time.time(); step = 0; ep = 0
    best = (np.inf, None, None, None)
    total = a.minutes * 60
    ck = ROOT / "models" / f"aidic{a.tag}_ckpt.pt"
    if ck.exists():  # resume after a container restart: model, optimiser, history, time already spent
        st = torch.load(ck, weights_only=False, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); hist = st["hist"]
        ep, step = hist[-1]["epoch"], hist[-1]["step"]
        t1 = time.time() - hist[-1]["minutes"] * 60
        print("resumed at epoch", ep, flush=True)
    while time.time() - t1 < total:
        ep += 1
        perm = torch.randperm(len(Xt))
        model.train()
        for i in range(0, len(perm), 32):
            frac = (time.time() - t1) / total
            if frac >= 1:
                break
            for gr in opt.param_groups:
                gr["lr"] = 2e-3 * 0.5 * (1 + np.cos(np.pi * frac))  # cosine schedule over the time budget
            idx = perm[i:i + 32]
            d, lv = model(Xt[idx].float().to(dev))
            r = (d - Yt[idx].to(dev))[..., b:-b, b:-b]; lv = lv[..., b:-b, b:-b]
            nll = 0.5 * (lv + r ** 2 / lv.exp()).mean()
            l1 = r.abs().mean()
            loss = nll + (l1 if frac < 0.15 else 0.0)  # short L1 warm-up stabilises the variance head
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        model.eval()
        with torch.no_grad():  # validate in batches (one big batch ran out of memory)
            outs = [model(Xv[j:j + 64].to(dev)) for j in range(0, len(Xv), 64)]
            d = torch.cat([o[0].cpu() for o in outs]); lv = torch.cat([o[1].cpu() for o in outs])
        r = (d - Yv)[..., b:-b, b:-b].numpy(); lvn = lv[..., b:-b, b:-b].numpy()
        rms = float(np.sqrt((r ** 2).mean())); rms0 = float(np.sqrt((Yva[..., b:-b, b:-b] ** 2).mean()))
        hist.append(dict(epoch=ep, step=step, minutes=round((time.time() - t1) / 60, 1), val_rms=rms, dis_rms=rms0))
        print(hist[-1], flush=True)
        if rms < best[0]:  # keep the weights of the best validation epoch (saved at the end)
            best = (rms, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, r, lvn)
        (ROOT / "models").mkdir(exist_ok=True)  # checkpoint every epoch: the cloud container can restart mid-run
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), hist=hist), ck)
    if best[1] is not None:  # best validation epoch, not the last one
        model.load_state_dict(best[1]); r, lvn = best[2], best[3]
        print("best val_rms", round(best[0], 4), flush=True)
    model = model.cpu()
    # split-conformal scale for the radial sigma at 90 %
    e = np.sqrt((r ** 2).sum(1)).ravel(); s = np.sqrt(np.exp(lvn).sum(1)).ravel() / np.sqrt(2)
    scale = float(np.quantile(e / s, 0.9) / K90)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models" / f"aidic{a.tag}.pt")
    out = dict(large_strain=a.large_strain, textures=a.textures, crack_gap=a.crack_gap, sem_aug=a.sem_aug, history=hist, sigma_scale=scale, n_train=len(Xtr), n_val=len(Xva),
               params=int(sum(p.numel() for p in model.parameters())))
    (ROOT / "results" / f"aidic_train{a.tag}.json").write_text(json.dumps(out, indent=1))
    print("saved; sigma_scale", scale, "params", out["params"])


if __name__ == "__main__":
    main()
