"""Tidsåtgång per steg i ett talblock (10 bilder = 0,4 s): brusborttagning, justering, avkodning, detaljer,
utsnitt, kopiering till processorn och JPEG. Kör med servern avstängd (eget grafikminne).

  .venv\\Scripts\\python.exe profilera.py [bild]
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import af_motor as am  # noqa: E402


def tid(namn, fn, n=16, res=None):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        r = fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / n * 1000
    print(f"{namn:28s} {ms:7.1f} ms", flush=True)
    if res is not None:
        res[namn] = ms
    return r


def main():
    bild = sys.argv[1] if sys.argv[1:] else str(HERE / "private" / "robin_v5.jpg")
    import os
    m = am.Motor(bild, nfe=int(os.environ.get("NFE", "10")))
    if os.environ.get("KOMP"):
        for b in m.G.flow_transformer.blocks:
            b.forward = torch.compile(b.forward, dynamic=True)
    if os.environ.get("BELASTA"):  # språkmodellen skriver hela tiden under mätningen (som när den svarar)
        import json, threading, urllib.request
        def last():
            while True:
                try:
                    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:1234/v1/chat/completions", data=json.dumps(
                        {"model": "robin-hjarna", "messages": [{"role": "user", "content": "Skriv en lång berättelse om en skog."}],
                         "max_tokens": 600, "stream": True}).encode(), headers={"Content-Type": "application/json"}), timeout=120)
                    for _ in r:
                        pass
                except Exception as e:  # noqa: BLE001
                    print("belastning:", e, flush=True)
                    time.sleep(1)
        threading.Thread(target=last, daemon=True).start()
        time.sleep(3)
    s = am.Session(m, 0)
    rng = np.random.default_rng(0)
    pcm = (rng.standard_normal(24000 * 3) * 3000).astype("<i2").tobytes()
    s.lagg_ljud(pcm)
    win = m.fonster(s.avatar, 0, False)
    with torch.no_grad(), m._ac():
        cond = tid("villkor", lambda: m.villkor(win, None, None))
        x = tid("denoise (nfe)", lambda: m.denoise(s.x[:, -2:], cond, CLIP_POS))
        vis = x[:, -am.BLOCK:]
        lat = tid("justera", lambda: m.justera(vis, None, np.zeros(am.BLOCK)))
        img, flow = tid("_dec_flode", lambda: m._dec_flode(lat))
        side = m.box[2] - m.box[0]
        work = min(side, int(round(am.HEL_STORLEK / (1 - 2 * am.HEL_INSET))))
        tid("_detaljer", lambda: m._detaljer(img, flow, work))
        fr = tid("decode hela (inkl justera)", lambda: m.decode(vis, None, np.zeros(am.BLOCK)))
        tid("jpeg 10 st (cv2)", lambda: [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 88]) for f in fr])
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(10)
        tid("jpeg 10 st (trådar)", lambda: list(ex.map(lambda f: cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 88]), fr)))
        try:
            import torchvision
            from torchvision.io import encode_jpeg
            g = torch.from_numpy(np.stack(fr)[..., ::-1].copy()).cuda().permute(0, 3, 1, 2).contiguous()
            tid("jpeg 10 st (nvjpeg)", lambda: [b.cpu() for b in encode_jpeg(list(g), quality=88)])
        except Exception as e:  # noqa: BLE001
            print("nvjpeg:", type(e).__name__, e)
    print("grafikminne max", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GB")


CLIP_POS = am.CLIP - 2
if __name__ == "__main__":
    main()
