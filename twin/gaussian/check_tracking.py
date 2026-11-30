"""Kontrollerar kamerapositionerna i transforms_*.json: trianguleras fasta ansiktspunkter (nästipp, ögonvrår ...) från
alla bildrutor och projiceras tillbaka. Stämmer positionerna blir felet några pixlar; annars mycket mer.

  python check_tracking.py data/robin
"""
import json
import os
import sys

import numpy as np

RIGID = list(range(27, 36)) + [36, 39, 42, 45]  # näsrygg, näsa, ögonvrår (68-punktsmodellen)


def load(base):
    frames, focal, cx, cy = [], None, None, None
    for name in ("train", "val"):
        d = json.load(open(os.path.join(base, f"transforms_{name}.json")))
        focal, cx, cy = d["focal_len"], d["cx"], d["cy"]
        frames += d["frames"]
    return frames, focal, cx, cy


def main(base):
    frames, f, cx, cy = load(base)
    Ps, L = [], []
    for fr in frames[::3]:
        c2w = np.array(fr["transform_matrix"])
        w2c = np.linalg.inv(c2w)
        lms = np.loadtxt(os.path.join(base, "ori_imgs", f"{fr['img_id']}.lms"))
        Ps.append(w2c[:3])
        L.append(lms)
    Ps, L = np.stack(Ps), np.stack(L)

    def project(X):  # konventionen i face_tracking/util.py: x = -f X/Z + cx, y = f Y/Z + cy
        cam = np.einsum("nij,j->ni", Ps[:, :, :3], X) + Ps[:, :, 3]
        return np.stack([-f * cam[:, 0] / cam[:, 2] + cx, f * cam[:, 1] / cam[:, 2] + cy], 1)

    errs = []
    for k in RIGID:
        # linjär triangulering: för varje bild två ekvationer i X
        A, b = [], []
        for P, l in zip(Ps, L[:, k]):
            R, t = P[:, :3], P[:, 3]
            u, v = l[0] - cx, l[1] - cy
            # u * Z = -f X ;  v * Z = f Y   (med kamerakoordinater = R X + t)
            A.append(u * R[2] + f * R[0]); b.append(-(u * t[2] + f * t[0]))
            A.append(v * R[2] - f * R[1]); b.append(-(v * t[2] - f * t[1]))
        X, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
        e = np.linalg.norm(project(X) - L[:, k], axis=1)
        errs.append(e)
    errs = np.stack(errs)
    print(f"återprojektionsfel för fasta punkter: median {np.median(errs):.1f} px, medel {errs.mean():.1f} px, "
          f"95:e percentil {np.percentile(errs, 95):.1f} px (bild {2 * cx:.0f} px)")


if __name__ == "__main__":
    main(sys.argv[1])
