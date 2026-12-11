"""Del 3, steg 2: varför öppnar tvillingens mun sig bara ~halva Robins (baslinjen fore_20261207)? Samma riktiga
Robin-ljud genom motorn (som levande sessionen i af_server: lyssna 2 s, sedan tal) i varianter, mätt mot Robins riktiga
video av samma ljud med baslinje.py:s mått. Egen process med tak på grafikminnet (krockar inte med tvillingen).

  A  som live (men utan uppskalning/mun-SR/TRT/grafer: samma geometri, mindre minne)
  B  ljudvillkoret ur hela klippet (wav2vec över allt) i stället för glidande fönster
  C  a_cfg 3,0 (i stället för 2,5 som live)
  D  utan Robins rörelsestil (STIL 0)
  E  utan justeringen (gester, blinkspärr, tyst-stängning, lugnare huvud)
  F  ctx 100 bilder bakåt i ljudfönstret (38 idag)
  G  efterbehandlingen av: DARR_TAU 0, LUGN_STIL 1, DRIFT_K 0, GLID 0
  H  som G och utan justeringen (allt efter modellen av)
  I/J  a_cfg 4 / 5
  K  20 brussteg i tal i stället för 10
  M/N  munförstärkning 1,5 / 1,8 (a_cfg 2,5)    O/P  munförstärkning 1,3 / 1,5 med a_cfg 4
  T/U/V  del 2: första talblocket kräver 0 / 2 / 3 bilders framförhållning (idag 9 -> 0,68 s ljud)
  (DIAG_BIT_S: bitstorlek in, standard 0,4 s som appen)

  twin/avatarforcing/.venv/Scripts/python.exe <worktree>/twin/avatarforcing/diag_mun.py [klipp=minne] [varianter=ABCDEF]
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for k, v in {"AF_TRT": "0", "AF_GRAF": "0", "AF_KOMPILERA": "0", "AF_UPPSKALA": "0", "AF_MUNSR": "0",
             "AF_DETALJ": "0", "AF_UT_STORLEKAR": "720"}.items():
    os.environ.setdefault(k, v)
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROBIN = Path("C:/Users/robin/Documents/robin")
AF = ROBIN / "twin" / "avatarforcing"
WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # worktreens af_motor (private/ och AvatarForcing/ är kopplingar till huvudcheckouten)
sys.path.insert(0, str(WT / "eval"))
import baslinje as bl  # noqa: E402

UT = bl.UT / "diag_mun"
BL = ("_bl" + Path(os.environ["AF_BLOCK_LORA"]).stem if os.environ.get("AF_BLOCK_LORA") else "") + ("_eu" + os.environ["AF_EURO_BETA"] if os.environ.get("AF_EURO_BETA") else "") + ("_vsr" + os.environ["AF_VSR"].lower() if os.environ.get("AF_VSR") else "") + ("_u" + os.environ["DIAG_UT"] if os.environ.get("DIAG_UT") else "") + ("" if os.environ.get("AF_BLOCK", "10") == "10" else "_b" + os.environ["AF_BLOCK"]) +      ("_s" + os.environ["AF_SKARV"] if os.environ.get("AF_SKARV") else "")  # filnamn per blocklängd och skarv (Windows skiljer inte a/A)
BIT = int(float(os.environ.get("DIAG_BIT_S", "0.4")) * 24000)  # bitstorlek in till ansiktet (appen: 0,4 s; rösten: mindre)


def pcm_klipp(namn):
    kn, tag, a, b, sprak = next(k for k in bl.KLIPP if k[0] == namn)
    slate, nr = tag.rsplit("_", 1)
    mov = bl.LLF / tag / f"{slate}_{int(nr)}_iPhone.mov"
    return subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-to", str(b), "-i", str(mov), "-vn", "-ac", "1",
                           "-ar", "24000", "-f", "s16le", "-"], capture_output=True, check=True).stdout


MELLAN_UT: list = []  # AF_MELLAN=1: mellanbilderna (en före varje talbild), för en video i 50 bilder/s


def skriv_50(bilder, mellan, pcm, ut):
    """Bilder och mellanbilder omväxlande, 50 bilder/s, samma ljud."""
    import tempfile
    import cv2
    td = Path(tempfile.mkdtemp(prefix="mellan_"))
    k = 0
    for mb, b in zip(mellan, bilder):
        for f in (mb, b):
            cv2.imwrite(str(td / f"{k:06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
            k += 1
    (td / "a.pcm").write_bytes(pcm)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "50", "-i", str(td / "%06d.jpg"), "-f", "s16le", "-ar", "24000",
                    "-ac", "1", "-i", str(td / "a.pcm"), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(ut)], check=True)


def rendera(am, m, pcm, hel_feat=False):
    """Som af_server med lev=1: 2 s lyssnande i tystnad, talet i bitar om 0,4 s, final."""
    s = am.Session(m, 0)
    s.ut_w = int(os.environ.get("DIAG_UT", "720"))  # 1280 för att jämföra uppskalningen
    tyst = b"\0" * bl.BIT * 2
    m._fore = None
    for _ in range(5):
        s.lagg_ljud(tyst, "user")
        s.step(False, lyssna=True)
    s.__dict__.pop("mellan_ut", None)  # lyssnandet före talet syns inte i videon
    bilder, start = [], None
    for i in range(0, len(pcm), BIT * 2):
        bit = pcm[i:i + BIT * 2]
        sista = i + BIT * 2 >= len(pcm)
        if s.lage != "tal":
            if not s.vanta_tal(bit, sista, []):
                continue
            start = s.k
            if hel_feat:  # hela talets villkor i förväg: rad för bild f = ljudbild f - AV_SKIFT (som fonster)
                from scipy.signal import resample_poly
                x16 = resample_poly(np.frombuffer(pcm, "<i2").astype(np.float32) / 32768, 2, 3).astype(np.float32)
                buf = np.concatenate([np.zeros(start * am.HOP, np.float32), x16])
                nf = len(buf) // am.HOP + am.BLOCK
                m._hel = m._wa(np.pad(buf, (0, nf * am.HOP - len(buf))), nf)
            fr = s.step(sista, hel=True)
        else:
            s.lagg_ljud(bit, "avatar")
            fr = s.step(sista, hel=True)
        if fr and m._fore is None:
            m._fore = (i + len(bit)) / 2 / 24000  # ljud in före första talbilden
        bilder += fr
        MELLAN_UT.extend(s.__dict__.pop("mellan_ut", []))
    return bilder


def vila(am, m, sek=20):
    """Del 4: bara lyssnande i tystnad (som appens närvaro utan att användaren pratar), sek sekunder."""
    s = am.Session(m, 0)
    s.ut_w = 720
    tyst = b"\0" * bl.BIT * 2
    bilder = []
    for _ in range(int(sek / 0.4)):
        s.lagg_ljud(tyst, "user")
        bilder += s.step(False, lyssna=True)
    return bilder


def main_vila(varianter):
    import af_motor as am
    am.HERE = AF
    import cv2
    res = {}
    lm = bl.landmarker()
    for v in varianter:
        am.VILA_BRUS = {"W": 0.0, "X": -50.0, "Y": -40.0}.get(v, 0.0)
        am.LYSSNA_NICK = v in "NOPQRS"
        am.LYSS_STABIL = v in "QS"
        am.LYSS_GRUND = v in "RS"
        am.LYSS_LUGN = {"N": 1.0, "O": 0.65, "P": 0.4, "Q": 0.4, "R": 0.4, "S": 0.4}.get(v, 0.65)  # Robins riktiga lyssnarrörelse (nick_data.py)
        m = am.Motor(str(AF / "private" / "robin_v5.jpg"), a_cfg=2.5)
        torch.manual_seed(25)
        with torch.no_grad():
            bilder = vila(am, m)
        mp4 = UT / f"vila_{v}.mp4"
        bl.skriv_video([cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for f in bilder], b"", mp4)
        st = bl.spar(mp4, lm)
        j = st["jaw"][~np.isnan(st["jaw"])]
        p = st["pitch"][~np.isnan(st["pitch"])]
        res[v] = {"huvud_pitch_sd": round(float(p.std()), 2), "huvud_omfang": round(float(np.ptp(p)), 2), "mun_medel": round(float(j.mean()), 4), "mun_sd": round(float(j.std()), 4),
                  "mun_p95": round(float(np.percentile(j, 95)), 4), "mun_fart": round(float(np.abs(np.diff(j)).mean()), 4),
                  "nick_sd": bl.matt(st)["nick_sd"], "blink_per_min": bl.matt(st)["blink_per_min"]}
        print(v, res[v], flush=True)
        del m
        torch.cuda.empty_cache()
    r = bl.spar(bl.UT / "riktig_vila.mp4", lm) if (bl.UT / "riktig_vila.mp4").exists() else None
    if r is not None:
        j = r["jaw"][~np.isnan(r["jaw"])]
        print("riktig", {"huvud_pitch_sd": round(float(np.nanstd(r["pitch"])), 2), "huvud_omfang": round(float(np.nanmax(r["pitch"]) - np.nanmin(r["pitch"])), 2), "mun_medel": round(float(j.mean()), 4), "mun_sd": round(float(j.std()), 4),
              "mun_p95": round(float(np.percentile(j, 95)), 4), "mun_fart": round(float(np.abs(np.diff(j)).mean()), 4)})
    (UT / "vila.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def main():
    if sys.argv[1:2] == ["vila"]:
        torch.cuda.set_per_process_memory_fraction(5.5 / 32.6)
        sys.stdout.reconfigure(encoding="utf-8")
        UT.mkdir(parents=True, exist_ok=True)
        return main_vila(sys.argv[2] if sys.argv[2:] else "WXY")
    sys.stdout.reconfigure(encoding="utf-8")
    namn = sys.argv[1] if sys.argv[1:] else "minne"
    varianter = sys.argv[2] if sys.argv[2:] else "ABCDEF"
    torch.cuda.set_per_process_memory_fraction(5.5 / 32.6)
    import af_motor as am
    am.HERE = AF  # twin/gaussian/face_landmarker.task finns bara i huvudcheckouten
    import cv2
    m = am.Motor(str(AF / "private" / "robin_v5.jpg"), a_cfg=2.5)  # som tvilling_gpu.py
    print(f"motorn laddad, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    UT.mkdir(parents=True, exist_ok=True)
    pcm = pcm_klipp(namn)
    riktig = bl.UT / f"riktig_{namn}.mp4"
    lm = bl.landmarker()
    sr_ = bl.spar(riktig, lm)
    orig_villkor, orig_fonster = am.Motor.villkor, am.Motor.fonster
    std = {k: getattr(am, k) for k in ("DARR_TAU", "LUGN_STIL", "DRIFT_K", "GLID", "LUGN_PITCH_TAL")}
    steg_tal0 = m.steg_tal.clone()
    res = {}
    for v in varianter:
        m.a_cfg, am.STIL, m.gest_av, am.CTX_F = 2.5, 1.0, False, 38
        m.steg_tal = steg_tal0
        am.MUN_FORST = 1.0
        am.FORSTA_LA = am.LA_F + 4
        am.DARR_TAU, am.LUGN_STIL, am.DRIFT_K, am.GLID = std["DARR_TAU"], std["LUGN_STIL"], std["DRIFT_K"], std["GLID"]
        am.Motor.villkor, am.Motor.fonster = orig_villkor, orig_fonster
        am.LUGN_PITCH_TAL = std["LUGN_PITCH_TAL"]
        am.MUN_HALL_HUVUD = v in "efghij"
        if v in "ghij":  # mindre munförstärkning (Robin: "för stor, inte naturlig"), med huvudet låst
            am.FORSTA_LA, am.MUN_FORST = 3, {"g": 1.6, "h": 1.9, "i": 2.2, "j": 1.3}[v]
        if v in "abcdef":  # som live efter del 2 och 3 (MUN_FORST 2,6, FORSTA_LA 3), med dämpning av huvudet i tal
            am.MUN_FORST, am.FORSTA_LA = 2.6, 3
            am.LUGN_STIL, am.LUGN_PITCH_TAL = {"a": (0.85, 1.0), "b": (0.6, 1.0), "c": (0.85, 0.7), "d": (0.85, 0.5),
                                               "e": (0.85, 1.0), "f": (0.85, 0.7)}[v]
        if v == "B":
            def fonster(self, buf, k, final, _o=orig_fonster):
                self._k_nu = k
                return _o(self, buf, k, final)

            def villkor(self, avatar_win, user_win, user_motion, norm=None, _o=orig_villkor):
                if avatar_win is None or getattr(self, "_hel", None) is None:
                    return _o(self, avatar_win, user_win, user_motion, norm)
                k = self._k_nu
                idx = [min(max(0, j - am.AV_SKIFT), self._hel.shape[1] - 1) for j in range(k - 2, k + am.BLOCK)]
                a = self._hel[:, idx]
                mo = self.still_motion if user_motion is None else user_motion
                return self.G.prepare_cfg_condition(a, self.tyst12, mo, self.r_s, seq_len=am.BLOCK, context_len=2)
            am.Motor.fonster, am.Motor.villkor = fonster, villkor
        elif v == "C":
            m.a_cfg = 3.0
        elif v == "D":
            am.STIL = 0.0
        elif v == "E":
            m.gest_av = True
        elif v == "F":
            am.CTX_F = 100
        elif v == "I":
            m.a_cfg = 4.0
        elif v == "J":
            m.a_cfg = 5.0
        elif v == "K":  # dubbelt så många brussteg i tal (lärarens 10 -> 20)
            m.steg_tal = torch.tensor(np.linspace(m.G.opt.num_train_timestep if hasattr(m.G, "opt") else 1000, 0, 19).tolist())
        elif v in "MNOPQRS":  # munförstärkning (af_motor MUN_FORST), ev. med a_cfg
            am.MUN_FORST, m.a_cfg = {"M": (1.5, 2.5), "N": (1.8, 2.5), "O": (1.3, 4.0), "P": (1.5, 4.0), "Q": (2.2, 2.5), "R": (2.6, 2.5), "S": (3.0, 2.5)}[v]
        elif v in "TUV":  # del 2: första talblocket med kortare krav på framförhållning
            am.FORSTA_LA = {"T": 0, "U": 2, "V": 3}[v]
        elif v in "GH":  # efterbehandlingen av: darrfilter, huvuddämpning, driftrattning, glidning in i tal
            am.DARR_TAU, am.LUGN_STIL, am.DRIFT_K, am.GLID = 0.0, 1.0, 0.0, 0
            m.gest_av = v == "H"  # H: dessutom utan justeringen (gester, blinkspärr, tyst-stängning)
        m._hel = None
        t = time.perf_counter()
        torch.manual_seed(25)
        with torch.no_grad():
            if os.environ.get("DIAG_PROFIL"):  # var går tiden i rendera (cProfile, de 30 tyngsta)
                import cProfile
                import pstats
                pr = cProfile.Profile()
                pr.enable()
                bilder = rendera(am, m, pcm, hel_feat=(v == "B"))
                pr.disable()
                pstats.Stats(pr).sort_stats("cumulative").print_stats(30)
            else:
                bilder = rendera(am, m, pcm, hel_feat=(v == "B"))
        print(f"rendera: {time.perf_counter() - t:.1f} s för {len(bilder)} bilder", flush=True)
        mp4 = UT / f"{namn}_{v}{BL}.mp4"
        if MELLAN_UT:
            print(f"mellanbilder: {len(MELLAN_UT)} till {len(bilder)} bilder", flush=True)
            if len(MELLAN_UT) >= len(bilder):
                skriv_50(bilder, MELLAN_UT[:len(bilder)], pcm, UT / f"{namn}_{v}{BL}_50fps.mp4")
            MELLAN_UT.clear()
        bl.skriv_video([cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for f in bilder], pcm, mp4)
        st = bl.spar(mp4, lm)
        n = min(len(st["jaw"]), len(sr_["jaw"]))
        d = {"tvilling": bl.matt(st), "mun_mot_riktig_r": bl.bast_r(sr_["jaw"][:n], st["jaw"][:n], 6)[0],
             "sek": round(time.perf_counter() - t, 1), "ljud_fore_forsta_bild_s": m._fore,
             "mot_riktig_r_forsta_2s": bl.bast_r(sr_["jaw"][:50], st["jaw"][:50], 6)[0]}
        d["tvilling"]["lapp"] = bl.lappslut(mp4, next(k[4] for k in bl.KLIPP if k[0] == namn))
        res[v] = d
        tt = d["tvilling"]
        print(f"{v}: mun sd {tt['mun_sd']} (riktig {bl.matt(sr_)['mun_sd']}), mun under tal {tt['mun_tal_medel']} (riktig {bl.matt(sr_)['mun_tal_medel']}), mot riktig r "
              f"{d['mun_mot_riktig_r']}, mun-ljud r {tt['mun_ljud_r']}, nick {tt['nick_sd']}, läppslut {tt['lapp'].get('lappslut_mbp')}, "
              f"förskjutning {tt['lapp'].get('forskjutning_ms')} ms, ljud före första bild {d['ljud_fore_forsta_bild_s']} s, "
              f"första 2 s r {d['mot_riktig_r_forsta_2s']}, {d['sek']} s", flush=True)
        if am.EURO_FART:
            q = np.percentile(am.EURO_FART, [50, 90, 99])
            print(f"huvudets fart i darrfiltrets riktningar (enheter/s): median {q[0]:.3f}, p90 {q[1]:.3f}, p99 {q[2]:.3f}", flush=True)
    (UT / f"{namn}_{varianter}{BL}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
