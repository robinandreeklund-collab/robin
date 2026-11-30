"""Ersätter TalkingGaussians 3D-ansiktsspårning (Basel Face Model, kräver registrering) med MediaPipe + bundle adjustment.

TalkingGaussian behöver från spårningen bara kamerans läge per bildruta och en brännvidd (transforms_train.json och
transforms_val.json, som process.py --task 9 skriver). Konventionen (face_tracking/util.py): huvudet i origo, kameran
tittar längs -Z, Y uppåt; en punkt X i huvudets rum hamnar i bilden på x = -f X/Z + cx, y = f Y/Z + cy, där
(X, Y, Z) = R X + t. Kamerans läge: [R^T | -R^T t]. Allt i meter.

1. MediaPipe FaceLandmarker ger per bild 478 ansiktspunkter och ett startläge för huvudet (facial transformation matrix,
   metriskt, samma konvention).
2. Bara stela punkter används (panna, näsrygg, ögonvrår, kindben, tinningar: de rör sig inte när man pratar).
3. Bundle adjustment: huvudläge per bild, en gemensam brännvidd och de stela punkternas 3D-läge optimeras tillsammans
   så att punkterna projiceras på MediaPipes punkter i alla bilder (robust felmått + lite utjämning över tid).
   Brännvidden söks över ett spann (som BFM-spårningen gör) och den med minst fel behålls.
Första versionen (bara MediaPipes huvudläge) gav 3,8 px fel i median och ett utsmetat ansikte efter träningen.

  python mp_tracking.py data/robin --task face_landmarker.task
"""
import argparse
import glob
import json
import math
import os

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation, Slerp

VFOV = 63.0  # MediaPipes virtuella kamera, bara för startläget
# Stela MediaPipe-punkter: panna, näsrygg/näsa, ögonvrår, kindben, tinningar.
RIGID = [10, 151, 9, 8, 107, 336, 109, 338, 67, 297, 103, 332,
         168, 6, 197, 195, 5, 4, 45, 275, 48, 278,
         33, 133, 263, 362, 130, 359, 243, 463,
         116, 345, 117, 346, 123, 352, 50, 280,
         127, 356, 162, 389, 21, 251, 54, 284]


def detect(img_paths, task, cache):
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return list(d["mats"]), d["pts"]
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=task), running_mode=vision.RunningMode.VIDEO,
        num_faces=1, output_facial_transformation_matrixes=True))
    mats, pts = [], []
    for i, p in enumerate(img_paths):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), int(i * 40))
        if res.face_landmarks:
            mats.append(np.array(res.facial_transformation_matrixes[0]))
            pts.append(np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]], np.float32))
        else:
            mats.append(None)
            pts.append(np.full((478, 2), np.nan, np.float32))
    pts = np.stack(pts)
    np.savez(cache, mats=np.array(mats, dtype=object), pts=pts)
    return mats, pts


def init_poses(mats):
    n = len(mats)
    ok = [i for i, m in enumerate(mats) if m is not None]
    if len(ok) < n * 0.9:
        raise SystemExit(f"Ansiktet hittades bara i {len(ok)} av {n} bilder: för lite för att träna.")
    R = Rotation.from_matrix(np.stack([mats[i][:3, :3] for i in ok]))
    t = np.stack([mats[i][:3, 3] for i in ok]) / 100.0  # cm -> m
    times = np.arange(n)
    rots = Slerp(ok, R)(np.clip(times, ok[0], ok[-1])).as_rotvec()
    trans = np.stack([np.interp(times, ok, t[:, k]) for k in range(3)], 1)
    return rots, trans, n - len(ok)


def rotvec_to_mat(v):
    theta = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / theta
    K = torch.zeros(v.shape[0], 3, 3, device=v.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = theta.sin()[..., None], theta.cos()[..., None]
    return torch.eye(3, device=v.device) + s * K + (1 - c) * (K @ K)


def triangulate(R, t, f, cx, cy, P):
    """Linjär triangulering av varje stel punkt från alla bilder där den syns."""
    X = []
    for j in range(P.shape[1]):
        A, b = [], []
        for i in range(0, len(R), 2):
            if np.isnan(P[i, j, 0]):
                continue
            u, v = P[i, j, 0] - cx, P[i, j, 1] - cy
            A.append(u * R[i, 2] + f * R[i, 0]); b.append(-(u * t[i, 2] + f * t[i, 0]))
            A.append(v * R[i, 2] - f * R[i, 1]); b.append(-(v * t[i, 2] - f * t[i, 1]))
        X.append(np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0])
    return np.array(X)


def bundle_adjust(rv0, tr0, P, f0, cx, cy, steps, dev="cuda", verbose=False):
    rv = torch.tensor(rv0, dtype=torch.float32, device=dev, requires_grad=True)
    tr = torch.tensor(tr0, dtype=torch.float32, device=dev, requires_grad=True)
    logf = torch.tensor(math.log(f0), dtype=torch.float32, device=dev, requires_grad=True)
    R0 = rotvec_to_mat(rv).detach().cpu().numpy()
    X = torch.tensor(triangulate(R0, tr0, f0, cx, cy, P), dtype=torch.float32, device=dev, requires_grad=True)
    L = torch.tensor(np.nan_to_num(P), dtype=torch.float32, device=dev)
    valid = torch.tensor(~np.isnan(P[..., 0]), device=dev)
    center = X.detach().mean(0)

    def proj():
        cam = torch.einsum("nij,kj->nki", rotvec_to_mat(rv), X) + tr[:, None, :]
        f = logf.exp()
        return torch.stack([-f * cam[..., 0] / cam[..., 2] + cx, f * cam[..., 1] / cam[..., 2] + cy], -1)

    opt = torch.optim.Adam([{"params": [rv], "lr": 3e-3}, {"params": [tr], "lr": 2e-3},
                            {"params": [X], "lr": 1e-3}, {"params": [logf], "lr": 1e-2}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        opt.zero_grad()
        e = (proj() - L).norm(dim=-1)[valid]
        loss = torch.where(e < 2.0, 0.5 * e ** 2, 2.0 * (e - 1.0)).mean()  # Huber, 2 px
        loss = loss + 5.0 * ((rv[2:] - 2 * rv[1:-1] + rv[:-2]) ** 2).sum(-1).mean() \
            + 50.0 * ((tr[2:] - 2 * tr[1:-1] + tr[:-2]) ** 2).sum(-1).mean() \
            + 100.0 * ((X.mean(0) - center) ** 2).sum()   # huvudet stannar i origo
        loss.backward()
        opt.step()
        sched.step()
        if verbose and it % 1000 == 999:
            print(f"    steg {it + 1}: brännvidd {logf.exp().item():.0f}, median {e.median().item():.2f} px", flush=True)
    with torch.no_grad():
        e = (proj() - L).norm(dim=-1)[valid]
        stats = (e.median().item(), e.mean().item(), torch.quantile(e, 0.95).item())
        return rotvec_to_mat(rv).cpu().numpy(), tr.cpu().numpy(), logf.exp().item(), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="datamappen (med ori_imgs/)")
    ap.add_argument("--task", required=True, help="face_landmarker.task")
    a = ap.parse_args()
    imgs = sorted(glob.glob(os.path.join(a.base, "ori_imgs", "*.jpg")), key=lambda p: int(os.path.basename(p)[:-4]))
    h, w = cv2.imread(imgs[0]).shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mats, pts = detect(imgs, a.task, os.path.join(a.base, "mediapipe.npz"))
    rv0, tr0, missing = init_poses(mats)
    P = pts[:, RIGID]
    f_mp = (h / 2) / math.tan(math.radians(VFOV / 2))
    print(f"spårning: {len(imgs)} bilder, {missing} utan ansikte, {len(RIGID)} stela punkter", flush=True)

    # Brännvidden: kort optimering för varje kandidat (avståndet skalas så att huvudet behåller sin storlek i bild).
    best = None
    for f in [400, 500, 600, 700, 800, 1000, 1200, 1500]:
        tr = tr0 * np.array([1, 1, f / f_mp])
        tr[:, :2] *= f / f_mp
        *_, f_end, st = bundle_adjust(rv0, tr, P, f, cx, cy, steps=800)
        print(f"  brännvidd {f}: median {st[0]:.2f} px (slutade på {f_end:.0f})", flush=True)
        if best is None or st[0] < best[1]:
            best = (f, st[0])
    f = best[0]
    tr = tr0 * f / f_mp
    R, t, focal, st = bundle_adjust(rv0, tr, P, f, cx, cy, steps=6000, verbose=True)
    print(f"slutligt: brännvidd {focal:.0f} px, avstånd {(-t[:, 2]).mean():.2f} m, återprojektionsfel median "
          f"{st[0]:.2f}, medel {st[1]:.2f}, p95 {st[2]:.2f} px", flush=True)

    n = len(imgs)
    split = int(n * 10 / 11)
    for name, ids in (("train", range(0, split)), ("val", range(split, n))):
        frames = []
        for i in ids:
            pose = np.eye(4)
            pose[:3, :3] = R[i].T
            pose[:3, 3] = -R[i].T @ t[i]
            frames.append({"img_id": i, "aud_id": i, "transform_matrix": pose.tolist()})
        with open(os.path.join(a.base, f"transforms_{name}.json"), "w") as fp:
            json.dump({"focal_len": float(focal), "cx": cx, "cy": cy, "frames": frames}, fp, indent=2)

    # landmärken (.lms) som face_alignment inte hittade: interpolera mellan grannarna
    have = {int(os.path.basename(p)[:-4]): p.replace(".jpg", ".lms") for p in imgs if os.path.exists(p.replace(".jpg", ".lms"))}
    ids = sorted(have)
    for p in imgs:
        i = int(os.path.basename(p)[:-4])
        if i in have:
            continue
        lo = max([k for k in ids if k < i], default=None)
        hi = min([k for k in ids if k > i], default=None)
        a_, b_ = np.loadtxt(have[lo if lo is not None else hi]), np.loadtxt(have[hi if hi is not None else lo])
        wgt = 0.5 if lo is None or hi is None else (i - lo) / (hi - lo)
        np.savetxt(p.replace(".jpg", ".lms"), a_ * (1 - wgt) + b_ * wgt, "%f")


if __name__ == "__main__":
    main()
