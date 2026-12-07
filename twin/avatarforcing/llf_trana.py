"""Prov: Robins rörelsestil (LoRA, trana.py) tränad på inspelningsstationens tagningar (twin/llf, Live Link Face).

Använder trana_data.py och trana.py oförändrade, men med LLF-tagningarna som källa och en egen utmapp, så att
tvillingens nuvarande stil (private/trana/lora.pt) inte rörs:

  .venv\\Scripts\\python.exe llf_trana.py data   [dagsmapp]   -> private/trana_llf/data.npz
  .venv\\Scripts\\python.exe llf_trana.py trana  [steg] [r]   -> private/trana_llf/lora.pt
  .venv\\Scripts\\python.exe llf_trana.py jamfor [sekunder]   -> private/demo/llf_stil_jamforelse.mp4

Talavsnitten: telefonens .mov från tredje sekunden (där nedräkningen slutar, markeringen "instruktion_borjar")
till slutet. "Berätta ett minne" hålls utanför (heter prata_fritt_*, som trana.py:s kontroll) och används i
jämförelsevideon, så att den visar tal som modellen inte har sett.
Körs från huvudrepots twin/avatarforcing (vikterna och private/ finns där), AF_DIR pekar dit.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

AF = Path(os.environ.get("AF_DIR", r"C:\Users\robin\Documents\robin\twin\avatarforcing"))
sys.path.insert(0, str(AF))
os.chdir(AF)
LLF = AF.parent / "private" / "livelinkface"
UT = AF / "private" / os.environ.get("LLF_UT", "trana_llf")  # egen mapp per försök

# Tagningar med tal (namn i träningsdatan -> instruktions-id). Lyssnande, blinkningar och huvudrörelser är utan
# tal; LoRA:n används bara när tvillingen pratar, så de är inte med här.
TAL = {
    "prata_dag_llf": "fritt_sv_dag", "prata_fritt_minne": "fritt_sv_minne", "fritt_en": "fritt_en",
    "fragor_svar": "fragor_svar", "las_sv_1": "las_sv_1", "las_sv_2": "las_sv_2", "las_en_1": "las_en_1",
    "mbp_ord": "mbp_ord", "vokaler": "vokaler", "kanslor_sv": "kanslor_sv", "skratt": "skratt",
}


def senaste_tagningar(dag: Path):
    """Senaste godkända tagningen per instruktion (varv 2: ansiktet längre bort)."""
    ut = {}
    for d in sorted(dag.iterdir()):
        if not (d / "info.json").exists():
            continue
        info = json.loads((d / "info.json").read_text("utf-8"))
        slate, take = info["slate"], info["take"]
        mov = d / f"{slate}_{take}_iPhone.mov"
        if not mov.exists():
            continue
        if slate not in ut or take > ut[slate][2]:
            start = next((m["sek_fran_start"] for m in info.get("markeringar", []) if m["handelse"] == "instruktion_borjar"), 3.0)
            ut[slate] = (mov, start, take)
    return ut


def langd(f):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                                capture_output=True, text=True).stdout)


def data(dag):
    import trana_data as td
    tag = senaste_tagningar(dag)
    seg = []
    for namn, iid in TAL.items():
        if iid in tag:
            mov, start, take = tag[iid]
            seg.append((mov, round(start, 2), round(langd(mov) - 0.3, 2), namn))
            print(f"{namn}: {mov.parent.name} ({seg[-1][2] - seg[-1][1]:.0f} s)", flush=True)
    td.avsnitt = lambda: seg
    td.UT = UT
    # Halv upplösning redan vid avkodningen: utsnittet runt huvudet blir ca 500 px (skalas ändå till 512), och
    # beredningen går ca 4 gånger snabbare (den stora kostnaden är kanten och utsnittet per bild i full upplösning).
    hel = td.bilder
    td.bilder = lambda video, start, slut, bredd=540: hel(video, start, slut, bredd)
    td.main()


def data_hel(dag, ut_namn="data_hel.npz"):
    """Som data(), men utsnittet tas ur originalbilden i full upplösning av ffmpeg (crop + scale till 512, area).

    Geometrin (fast utsnitt per avsnitt, samma ansiktsstorlek och läge som referensen) räknas som i trana_data.py
    men på var femte bild i halv upplösning; själva rutorna som går in i rörelsekodaren är full upplösning. Utsnittet
    måste rymmas i bilden (varv 2: ansiktet ca 30 % av bredden), annars klipps det mot kanten och det skrivs ut.
    """
    import numpy as np
    import torch
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    import af_motor as am
    import trana_data as td

    tag = senaste_tagningar(dag)
    m = am.Motor(str(AF / "private" / "robin_v5.jpg"))
    side_ref = m.box[2] - m.box[0]
    g = m.still_geo
    fx, fy, fw = g[0] / side_ref, g[1] / side_ref, g[2] / side_ref
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(AF.parent / "gaussian" / "face_landmarker.task")), num_faces=1))
    G = m.G
    data = {}
    for namn, iid in TAL.items():
        if iid not in tag:
            continue
        mov, start, _ = tag[iid]
        slut = langd(mov) - 0.3
        dim = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                              "-of", "csv=p=0", str(mov)], capture_output=True, text=True).stdout.strip().split(",")
        W, H = int(dim[0]), int(dim[1])
        smal = td.bilder(mov, start, slut, bredd=540)
        k = W / 540
        geo = [td.ansikte(lm, smal[i]) for i in range(0, len(smal), 5)]
        geo = np.array([x for x in geo if x is not None]) * k
        cx, cy, w = np.median(geo, 0)
        side = int(round(w / fw))
        x0, y0 = int(round(cx - fx * side)), int(round(cy - fy * side))
        if x0 < 0 or y0 < 0 or x0 + side > W or y0 + side > H:
            print(f"  {namn}: utsnittet ({x0},{y0},{side}) går utanför bilden {W}x{H}, klipps", flush=True)
            side = min(side, W, H)
            x0, y0 = min(max(0, x0), W - side), min(max(0, y0), H - side)
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-to", str(slut), "-i", str(mov), "-vf",
                            f"fps={td.FPS},crop={side}:{side}:{x0}:{y0},scale=512:512:flags=area", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
        fr = np.frombuffer(r, np.uint8)
        fr = fr[:len(fr) // (512 * 512 * 3) * 512 * 512 * 3].reshape(-1, 512, 512, 3)
        a = td.ljud(mov, start, slut)
        n = min(len(fr), int(len(a) / 16000 * td.FPS))
        rd = []
        with torch.no_grad(), m._ac():
            for i in range(0, n, 50):
                x = torch.cat([m._user_tensor(f) for f in fr[i:min(n, i + 50)]]).cuda()
                rd.append(G.motion_autoencoder.dec.direction(G.motion_autoencoder.enc.enc_motion(x)).float().cpu())
            rd = torch.cat(rd).numpy()
            av = m.dp.wav2vec_preprocessor(a, sampling_rate=16000, return_tensors="pt").input_values
            wa = G.audio_encoder.inference(av.cuda(), seq_len=n)[0].float().cpu().numpy()
        if namn == "prata_dag_llf":
            import cv2
            cv2.imwrite(str(UT / "utsnitt_hel.jpg"), cv2.cvtColor(cv2.resize(fr[n // 2], (384, 384)), cv2.COLOR_RGB2BGR))
        data[namn + "_rd"] = rd.astype(np.float16)
        data[namn + "_wa"] = wa.astype(np.float16)
        print(f"{namn}: {n} bilder ({n / td.FPS:.0f} s), utsnitt {side} px ur {W}x{H}", flush=True)
    data["r_s"] = m.r_s.float().cpu().numpy()
    UT.mkdir(parents=True, exist_ok=True)
    np.savez(UT / ut_namn, **data)
    print("sparat", UT / ut_namn, flush=True)


def kombinera(gammal=AF / "private" / "trana" / "data.npz", ny=None, ut_namn="data.npz"):
    """Gamla videons avsnitt + LLF-avsnitten i en fil (r_s från den nya, samma referensbild robin_v5)."""
    import numpy as np
    ny = ny or UT / "data_hel.npz"
    a, b = np.load(gammal), np.load(ny)
    d = {k: a[k] for k in a.files if k != "r_s"}
    d.update({k: b[k] for k in b.files})
    np.savez(UT / ut_namn, **d)
    print(f"kombinerat: {len([k for k in d if k.endswith('_rd')])} avsnitt -> {UT / ut_namn}", flush=True)


VIKT = {"blink": 3.0, "huvud": 1.5, "mun": 1.0}  # extra vikt i förlusten för bilder med blinkning/huvudrörelse/mun


def vikter(dag, ut_namn="vikter.npz"):
    """Vikt per bild (25 bilder/s, samma rutor som data_hel) ur LLF:s blendshape-CSV: bilder där Robin blinkar,
    rör huvudet (vrider/nickar) eller rör munnen väger tyngre i träningen. Medelvikten är 1 per avsnitt."""
    import csv
    import numpy as np
    import trana_data as td
    tag = senaste_tagningar(dag)
    ut = {}
    for namn, iid in TAL.items():
        if iid not in tag:
            continue
        mov, start, take = tag[iid]
        f = mov.with_suffix(".csv")
        rader = list(csv.DictReader(open(f, encoding="utf-8")))
        k = lambda n: np.array([float(r[n]) for r in rader])
        fps = len(rader) / langd(mov)
        blink = np.maximum(k("EyeBlinkLeft"), k("EyeBlinkRight"))
        yaw, pitch, jaw = np.degrees(k("HeadYaw")), np.degrees(k("HeadPitch")), k("JawOpen")
        n = len(np.load(UT / "data_hel.npz")[namn + "_rd"]) if (UT / "data_hel.npz").exists() else None
        n = n or int((langd(mov) - 0.3 - start) * td.FPS)
        idx = np.clip(np.round((start + np.arange(n) / td.FPS) * fps).astype(int), 0, len(rader) - 1)
        b, y, p, j = blink[idx], yaw[idx], pitch[idx], jaw[idx]
        bl = (b > 0.45).astype(float)
        bl = np.maximum.reduce([np.roll(bl, s) for s in (-2, -1, 0, 1, 2)])  # hela blinkningen, inte bara toppen
        hu = np.hypot(np.gradient(y), np.gradient(p))
        mu = np.abs(np.gradient(j))
        norm = lambda x: np.clip(x / (np.percentile(x, 90) + 1e-6), 0, 2)
        w = 1 + VIKT["blink"] * bl + VIKT["huvud"] * norm(hu) + VIKT["mun"] * norm(mu)
        ut[namn] = (w / w.mean()).astype(np.float32)
        print(f"{namn}: {n} bilder, blinkning i {bl.mean():.0%}, vikt {w.min() / w.mean():.2f}–{w.max() / w.mean():.2f}",
              flush=True)
    np.savez(UT / ut_namn, **ut)
    print("sparat", UT / ut_namn, flush=True)


def trana(argv, viktad=False):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import trana as tr
    tr.UT = UT
    if viktad:
        # vikterna hittas via avsnittets rörelsekoder (trana.main bygger listan själv, utan namn)
        v = np.load(UT / "vikter.npz")
        d = np.load(UT / "data.npz")
        nyckel = lambda rd: (len(rd), rd[0, :8].astype(np.float32).tobytes())
        karta = {nyckel(d[k + "_rd"]): v[k] for k in v.files if k + "_rd" in d.files}
        senaste = {}
        forlust0 = tr.forlust

        def fonster(seg, rng, n):
            out, ws = [], []
            for _ in range(n):
                rd, wa = seg[rng.integers(len(seg))]
                i = rng.integers(0, len(rd) - tr.L + 1)
                out.append((rd[i:i + tr.L], wa[i:i + tr.L]))
                w = karta.get(nyckel(rd))
                ws.append(w[i:i + tr.L] if w is not None else np.ones(tr.L, np.float32))
            senaste["w"] = torch.from_numpy(np.stack(ws)).float().cuda()
            x0 = torch.from_numpy(np.stack([o[0] for o in out])).float().cuda()
            wa = torch.from_numpy(np.stack([o[1] for o in out])).float().cuda()
            return x0, wa

        def forlust(G, x0, wa, r_s, gen=None, t=None):
            if gen is not None:  # kontrollen mäts oviktad, jämförbar med de andra proven
                return forlust0(G, x0, wa, r_s, gen, t)
            B = x0.shape[0]
            t = G._get_timestep(0, G.num_train_timestep, B, tr.L, tr.BLOCK).float()
            s = (t / G.num_train_timestep)[..., None]
            brus = torch.randn(x0.shape, device="cuda")
            xt = (1 - s) * x0 + s * brus
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vv = G.flow_transformer(t, xt, wa.clone(), torch.zeros_like(wa), torch.zeros_like(wa),
                                        r_s.expand(B, -1).clone(), train=True)
            fel = F.mse_loss(vv.float(), brus - x0, reduction="none").mean(-1)
            w = senaste["w"]
            return (fel * w).sum() / w.sum()

        tr.fonster = fonster
        tr.forlust = forlust
        print(f"viktad träning: {len(karta)} avsnitt med vikter {VIKT}", flush=True)
    sys.argv = ["trana.py", *argv]
    tr.main()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    steg = sys.argv[1] if sys.argv[1:] else "data"
    if steg == "data":
        data(Path(sys.argv[2]) if sys.argv[2:] else LLF / "2026-12-07")
    elif steg == "data_hel":
        data_hel(Path(sys.argv[2]) if sys.argv[2:] else LLF / "2026-12-07")
    elif steg == "kombinera":
        kombinera()
    elif steg == "vikter":
        vikter(Path(sys.argv[2]) if sys.argv[2:] else LLF / "2026-12-07")
    elif steg == "trana":
        trana(sys.argv[2:])
    elif steg == "trana_viktad":
        trana(sys.argv[2:], viktad=True)
    elif steg == "jamfor":
        import llf_jamfor
        llf_jamfor.main(float(sys.argv[2]) if sys.argv[2:] else 25.0)
    else:
        sys.exit(__doc__)
