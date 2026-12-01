"""Mäter minerna ur de genererade uttrycksklippen (twin/private/video/nytt_material/) som Ditto-parametrar:
för varje klipp körs Dittos rörelseextraktor på alla bildrutor; klippen börjar i exakt samma bild som källbilden, så
uttrycket = exp(topp) - exp(första bilden). Toppen = bilden med störst uttrycksskillnad (utom läpparna, som talet
styr, för miner som inte har munnen som kärna). Sparas i private/uttryck.npz: namn -> (63,) och en kurva (hur
minen byggs upp och klingar av, normerad 0..1) för att efterlikna rörelsen i klippet.

  .venv\\Scripts\\python.exe uttryck.py
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE / "ditto-talkinghead"
SRC = HERE.parent / "private" / "video" / "nytt_material"
sys.path.insert(0, str(REPO))
os.chdir(REPO)
from stream_pipeline_offline import StreamSDK  # noqa: E402

MINER = {"le": "ZTuEs", "skratta": "t9iq7", "fundera": "gzttA", "forvanad": "whxq5", "chockad": "8f17B",
         "ledsen": "oFq2A", "skeptisk": "5KVBU", "hoja_ogonbrynen": "FKfIn", "blinka": "VVXdc", "sucka": "7RQKa",
         "missnojd": "VfAWt", "titta_upp": "5ehU8"}
LAPP = [6, 12, 14, 17, 19, 20]  # Dittos läppnyckelpunkter (talet styr dem)
OGON = [11, 13, 15, 16, 18]       # ögonlocken: blinkningar i klippen är större än minen, och blinkar gör Ditto själv
MED_OGON = {"blinka", "sucka"}
MED_MUN = {"le", "skratta", "chockad", "ledsen", "missnojd"}  # minen ÄR munnen


def main():
    sdk = StreamSDK("./checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "./checkpoints/ditto_pytorch")
    out = {}
    for namn, klipp in MINER.items():
        info = sdk.avatar_registrar(str(SRC / f"{klipp}.mp4"), n_frames=-1)
        exp = np.stack([x["exp"].reshape(-1) for x in info["x_s_info_lst"]])  # (T, 63)
        d = exp - exp[0]
        mask = np.ones((21, 3), np.float32)
        if namn not in MED_MUN:
            mask[LAPP] = 0
        if namn not in MED_OGON:
            mask[OGON] = 0
        mag = np.linalg.norm(d * mask.reshape(-1), axis=1)
        top = int(np.argmax(mag))
        out[namn] = d[top] * mask.reshape(-1)
        out[namn + "_kurva"] = (mag / max(mag[top], 1e-6)).astype(np.float32)
        print(f"{namn:16s} {klipp}: topp bild {top}/{len(d)}, styrka {mag[top]:.3f}", flush=True)
    np.savez(HERE / "private" / "uttryck.npz", **out)
    print("klart:", HERE / "private" / "uttryck.npz")


if __name__ == "__main__":
    main()
