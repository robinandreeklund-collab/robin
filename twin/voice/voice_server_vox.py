"""Talserver med VoxCPM2 (OpenBMB, Apache-2.0): Robins röst, svenska. Samma gränssnitt för tal som voice_server.py,
som nu bara sköter igenkänningen (--bara-igenkanning). Körs i prov_modeller/.venv_voxcpm (med triton-windows, så att
torch.compile fungerar: första ljudet 0,10 s och realtidsfaktor 0,24, mot 0,21 s och 0,85 utan).

Valdes 2026-12-02 i Robins blindtest (C av A/B/C) och låg närmast hans röst i talarverifieringen (0,955 mot
Chatterbox 0,940; taket, riktig Robin mot riktig Robin, 0,96). Rösten klonas ur referensklippet (+ dess utskrift);
humören från skills använder sitt eget klipp i ljud/humor/<humör>.wav när det finns.

  prov_modeller\\.venv_voxcpm\\Scripts\\python.exe voice_server_vox.py   (port 8797)

  POST /say_stream?humor=   text -> [4 byte längd][PCM16LE 24 kHz]... bit för bit
  POST /say                 text -> wav (24 kHz)
"""
import argparse
import io
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
# Referensen som modellen fortsätter från. Den måste sluta i en paus efter ett helt ord: det gamla klippet klipptes
# mitt i "hemmakväll" (15,00 s), och modellen gjorde färdigt ordet först, så varje svar började med "mhheh"
# (2026-12-02: 17,64 s, slutar efter "...för mig och barnen." i pausen; det gamla ligger kvar som *_15s_gammal).
LJUD = Path(__import__("os").environ.get("VOX_LJUD", str(HERE / "ljud")))
REF = LJUD / "referens_video.wav"
REF_TEXT = (LJUD / "referens_video.txt").read_text(encoding="utf-8").strip()
# VOX_PAUS_MS: så lång paus efter sista ordet i prompten (klippets egen är 270 ms), fylld med klippets egen rumston.
# 900: första ordet fel i 27 av 384 fraser mot 49, och talet börjar i bit 1,2 mot 2,4 (2026-12-10). 0 = klippet som det är.
PAUS_MS = int(__import__("os").environ.get("VOX_PAUS_MS", "900"))
NY_START = __import__("os").environ.get("VOX_NY_START", "1") == "1"  # klippningen före talet, se _talstart; 0 = som förut


def prompt_ref() -> str:
    """Promptens ljud, med längre slutpaus om VOX_PAUS_MS är satt (sparas bredvid klippet, i den gitignorerade mappen)."""
    if not PAUS_MS:
        return str(REF)
    ut = LJUD / f"{REF.stem}_paus{PAUS_MS}.wav"
    if not ut.exists() or ut.stat().st_mtime < REF.stat().st_mtime:
        w, sr = sf.read(REF, dtype="float32")
        h = sr // 100
        slut = (np.flatnonzero(np.sqrt((w[:len(w) // h * h].reshape(-1, h) ** 2).mean(1)) > 0.02)[-1] + 1) * h
        ton = w[slut + 5 * h:]
        n = PAUS_MS * sr // 1000
        ton = np.concatenate([ton, ton[::-1]] * (n // (2 * len(ton)) + 1))
        sf.write(ut, np.concatenate([w[:slut + 5 * h], ton])[:slut + n], sr)
    return str(ut)
HUMOR_DIR = LJUD / "humor"
SR_UT = 24000
LOCK = threading.Lock()
M = None
# Sparad röstprompt och färdiga CUDA-grafer (vox_snabb.py) i stället för paketets egen slinga: första ljud 93 -> 38 ms med
# hela tvillingen igång (2026-12-10, research/rost-tensorgrafer-2026-12-10.md). VOX_SNABB=0 ger den gamla vägen.
SNABB_PA = __import__("os").environ.get("VOX_SNABB", "1") == "1"
SNABB = None


def ref_for(humor: str) -> str:
    f = HUMOR_DIR / f"{humor}.wav"
    return str(f if f.exists() else REF)


KV_LANGD = int(__import__("os").environ.get("VOX_KV", "2048"))


def kort_cache(m):
    """VoxCPM2 lägger upp en statisk KV-cache på 8192 positioner, och varje ljudsteg räknar uppmärksamhet över alla och
    kopierar hela cachen per lager. Ett långt yttrande med referensen använder ~450 positioner. 2048 gav RTF 0,138 mot
    0,226 (39 % snabbare, research/stacken-under-huven-2026-12-06.md steg 2)."""
    tm = m.tts_model
    dt = tm.lm_to_dit_proj.weight.dtype
    tm.base_lm.setup_cache(1, KV_LANGD, tm.device, dt)
    tm.residual_lm.setup_cache(1, KV_LANGD, tm.device, dt)


# Röst-LoRA tränad på Robins egna inspelningar (twin/voice/lora/trana.py; vikterna i twin/private/, aldrig i git).
# Den slås ihop med basvikterna (W += B·A·alpha/r) i stället för att köras som extra lager: ingen extra räkning per
# steg, och det fungerar efter torch.compile eftersom vikterna ändras på plats. VOX_LORA=av stänger av den.
LORA_DIR = Path(__import__("os").environ.get("VOX_LORA", str(HERE.parent / "private" / "voice_lora" / "lora")))
# Hur mycket av röst-LoRA:n som bakas in. 0.5: ordfel 2,95 % mot 3,67 med 1, första ordet fel i 46 av 800 klipp mot 61,
# röstlikhet 0,911 mot 0,915 (twin/eval/prov_uttal.py 2026-12-10)
LORA_STYRKA = float(__import__("os").environ.get("VOX_LORA_STYRKA", "0.5"))
_LORA: list = []  # (vikt, basvikt på CPU, sammanslagen vikt på CPU)
LORA_PA = False


def las_lora(m) -> bool:
    global LORA_PA
    fil = LORA_DIR / "lora_weights.safetensors"
    if not fil.exists():
        return False
    import json
    from safetensors.torch import load_file
    c = json.loads((LORA_DIR / "lora_config.json").read_text(encoding="utf-8"))
    skala = c["alpha"] / c["r"] * LORA_STYRKA
    sd = load_file(str(fil))
    vikter = {n.replace("_orig_mod.", ""): p for n, p in m.tts_model.named_parameters()}
    with torch.no_grad():
        for k in sd:
            if not k.endswith(".lora_A"):
                continue
            bas = k[: -len("lora_A")]
            w = vikter[bas + "weight"]
            orig = w.data.float().cpu()
            ny = (orig + (sd[bas + "lora_B"].float() @ sd[k].float()) * skala).to(w.dtype)
            _LORA.append((w, orig.to(w.dtype).pin_memory(), ny.pin_memory()))
    satt_lora(True)
    print(f"röst-LoRA: {len(_LORA)} lager sammanslagna från {LORA_DIR}", flush=True)
    return True


def satt_lora(pa: bool):
    """Byter mellan basrösten och LoRA-rösten (bara för jämförelser, mat_rost.py --lora)."""
    global LORA_PA
    if not _LORA or pa == LORA_PA:
        return
    if not _LORA[0][0].numel():  # vikten är ersatt av en i 8 bitar med LoRA:n inbakad
        raise RuntimeError("röst-LoRA:n kan bara växlas med VOX_INT8=0")
    with torch.no_grad():
        for w, orig, ny in _LORA:
            w.data.copy_(ny if pa else orig, non_blocking=True)
    torch.cuda.synchronize()
    LORA_PA = pa
    if SNABB is not None:
        SNABB.glom()


def ladda():
    """Laddar modellen, röst-LoRA:n och graferna (om inte VOX_SNABB=0)."""
    global M, SNABB
    from voxcpm import VoxCPM
    M = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=not SNABB_PA, device="cuda")
    kort_cache(M)
    las_lora(M)
    if SNABB_PA:
        import vox_snabb
        t = time.time()
        SNABB = vox_snabb.Snabb(M.tts_model)
        SNABB.spela_in(STEG)
        torch.cuda.empty_cache()  # inspelningens arbetsminne
        print(f"röst: snabba vägen, grafer inspelade på {time.time() - t:.0f} s", flush=True)


_PROMPT: dict = {}  # (referens, utskrift, humörklipp) -> VoxCPM:s promptcache


# Brussteg per ljudbit (LocDiT). Med röst-LoRA:n (mat_rost.py 2026-12-07): 6 steg RTF 0,135, likhet 0,964, sv-likhet
# 0,977, WER 3,9 % (sv 0 %); 8 steg RTF 0,146, 0,961, 0,971, 4,7 % (sv 4,2 %); 5 steg WER 6,4 %. Förut 8 (lika bra som 10).
STEG = int(__import__('os').environ.get('VOX_STEG', '6'))
CFG = float(__import__('os').environ.get('VOX_CFG', '2.0'))


def _strom(text: str, kw: dict, steg: int | None = None, cfg: float | None = None):
    """Ljudbitar i 24 kHz. VoxCPM:s strömning med promptcachen byggd en gång per röst och humör. generate_streaming byggde om den vid
    varje fras: läste och kodade om referensklippet (17,6 s) och humörklippet genom ljudkodaren innan första ljudet."""
    import re as _re
    text = _re.sub(r"\s+", " ", text.replace("\n", " "))
    skickat = False
    try:
        nyckel = tuple(sorted(kw.items()))
        if kw and nyckel not in _PROMPT:
            with _kodare():
                _PROMPT[nyckel] = M.tts_model.build_prompt_cache(prompt_text=kw.get("prompt_text"),
                                                                 prompt_wav_path=kw.get("prompt_wav_path"),
                                                                 reference_wav_path=kw.get("reference_wav_path"))
        if SNABB is not None:
            for w in SNABB.tala(text, nyckel, _PROMPT.get(nyckel) if kw else None, steg or STEG, cfg or CFG):
                skickat = True
                yield w
            return
        gen = M.tts_model._generate_with_prompt_cache(target_text=text, prompt_cache=_PROMPT.get(nyckel) if kw else None,
                                                      min_len=2, max_len=4096, inference_timesteps=steg or STEG, cfg_value=cfg or CFG,
                                                      retry_badcase=False, streaming=True)
    except Exception as e:  # noqa: BLE001 - som förut om något i den interna vägen har ändrats
        if skickat:  # mitt i frasen: hellre ett avbrott än att den läses om från början
            raise
        print("röst: promptcachen gick inte, kör utan:", e, flush=True)
        if SNABB is not None:
            import vox_snabb
            vox_snabb.aterstall(M.tts_model)
            if M.tts_model.base_lm.kv_cache is None:
                kort_cache(M)
        for c in M.generate_streaming(text=text, cfg_value=cfg or CFG, inference_timesteps=steg or STEG, **kw):
            yield _till_24k(c)
        return
    try:
        for wav, _, _ in gen:
            yield _till_24k(wav.squeeze(0).cpu().numpy())
    finally:
        gen.close()


def _kodare():
    if SNABB is None:
        import contextlib
        return contextlib.nullcontext()
    import vox_snabb
    return vox_snabb.kodaren_pa_kortet(M.tts_model)


def _till_24k(c):
    w, sr = np.asarray(c, np.float32).squeeze(), M.tts_model.sample_rate
    return resample_poly(w, SR_UT, sr).astype(np.float32) if sr != SR_UT else w


def tala(text: str, humor: str = "neutral", roll: str = "robin", steg: int | None = None, cfg: float | None = None):
    """Ger ljudbitar (float32, 24 kHz) medan de genereras. roll: "robin" (hans klonade röst) eller en annan röst
    med ett eget referensklipp i ljud/roller/<roll>.wav (+ .txt); finns inget klipp används modellens egen röst."""
    text = text.strip()
    if text.endswith((",", ";")):
        text = text[:-1] + "."
    if roll == "robin":
        kw = dict(prompt_wav_path=prompt_ref(), prompt_text=REF_TEXT, reference_wav_path=ref_for(humor))
    else:
        rf = LJUD / "roller" / f"{roll}.wav"
        kw = dict(reference_wav_path=str(rf)) if rf.exists() else {}
    with LOCK, torch.no_grad():
        borjat, vant, fore = False, np.zeros(0, np.float32), np.zeros(0, np.float32)
        for w in _strom(text, kw, steg, cfg):
            if not borjat:  # tyst eller brusigt ljud före talet hoppas över
                if NY_START:
                    w = np.concatenate([fore, w])
                    start = _talstart(w)
                else:
                    t = _tal_index(w)
                    start = max(0, t[0] - int(0.06 * SR_UT)) if len(t) else None
                if start is None:
                    fore = w[-int(START_MAX * SR_UT):]
                    continue
                w = w[start:]
                borjat = True
            # Tystnad efter talet hålls tillbaka (högst SLUT_VANT s, så att uppspelningen aldrig svälter) tills nytt
            # tal kommer; tar frasen slut skickas bara SLUT_KVAR s av den. Fraserna genereras var för sig, och utan
            # detta lade röst-LoRA:n (tränad på klipp med marginaler) upp till 0,6 s tystnad i varje skarv.
            t = _tal_index(w)
            if len(t):
                ut, vant = np.concatenate([vant, w[: t[-1]]]), w[t[-1]:]
            else:
                ut, vant = np.zeros(0, np.float32), np.concatenate([vant, w])
            if len(vant) > SLUT_VANT * SR_UT:
                ut, vant = np.concatenate([ut, vant[: -int(SLUT_VANT * SR_UT)]]), vant[-int(SLUT_VANT * SR_UT):]
            if len(ut):
                yield ut
        if borjat and len(vant):
            # Slutet: ordets avklingning (under talgränsen 0,02 men över bruset) får vara kvar, sedan SLUT_KVAR s och en
            # mjuk uttoning. Förut klipptes allt 0,12 s efter sista starka ljudet, tvärt: "tell him" blev "tell h-",
            # och tvillingen hörde Sams fråga som "tell her" (Meet-videon 2026-12-07, Robin: "rösten bryts i slutet").
            t_svag = _tal_index(vant, SLUT_SVAG)
            # (vant börjar där det starka talet slutade; högst SLUT_MAX s, så att brus i slutet inte blir en paus)
            n = min(len(vant), (int(t_svag[-1]) if len(t_svag) else 0) + int(SLUT_KVAR * SR_UT), int(SLUT_MAX * SR_UT))
            slut = vant[:n].copy()
            f = min(len(slut), int(SLUT_TONA * SR_UT))
            if f:
                slut[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
            yield slut
        if SNABB is None:  # graferna har fast minne, inget att släppa
            torch.cuda.empty_cache()  # kortet delas med hjärnan, ansiktet och hörseln


# Början: 60 ms före talet, eller 20 ms före en svag ordbörjan (högst START_MAX s före talet), även när den ligger i en
# tidigare ljudbit. Förut söktes bara den bit där talet blev starkt: ungefär vart tredje klipp miste en del av sina
# 60 ms, och ett svagt "Okej" försvann helt (2026-12-10).
START_KVAR, START_SVAG, START_MAX = 0.06, 0.004, 0.2
SLUT_VANT, SLUT_KVAR = 0.4, 0.12
SLUT_SVAG, SLUT_TONA, SLUT_MAX = 0.004, 0.05, 0.3  # avklingningens nivågräns (RMS) och uttoningen i frasens slut (s)


def _tal_index(w: np.ndarray, troskel: float = 0.02) -> np.ndarray:
    """Sampelpositioner (slutet av varje 10 ms-ruta) där ljudnivån (RMS) är tal. Brus och andning före talet ligger
    under 0,02; LoRA-rösten kunde börja med 0,6-0,8 s brus på ~0,017 som den gamla gränsen (|x| > 0,003) släppte igenom."""
    h = SR_UT // 100
    n = len(w) // h
    if not n:
        return np.zeros(0, int)
    r = np.sqrt((w[: n * h].reshape(n, h) ** 2).mean(1))
    return (np.flatnonzero(r > troskel) + 1) * h


def _talstart(w: np.ndarray) -> int | None:
    """Sampelpositionen där ljudet ska börja, eller None om w inte har något tal än."""
    t = _tal_index(w)
    if not len(t):
        return None
    h = SR_UT // 100
    stark = borjan = int(t[0]) - h
    for s in reversed(_tal_index(w[:stark], START_SVAG) - h):  # bakåt genom svagt ljud, uppehåll på högst 30 ms
        if borjan - s > 4 * h:
            break
        borjan = int(s)
    return max(0, min(stark - int(START_KVAR * SR_UT), borjan - 2 * h), stark - int(START_MAX * SR_UT))


class Handler(BaseHTTPRequestHandler):
    # Öppna anslutningar: appen ber om en fras i taget. En ny anslutning per fras kostade 0,7 ms i median och ~16 ms
    # i vart tjugonde anrop på Windows (2026-12-07). /say_stream skickas därför i bitar (chunked) i stället för att
    # avslutas med att anslutningen stängs.
    protocol_version = "HTTP/1.1"
    timeout = 120

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"ok": true, "modell": "voxcpm2"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        u = urlparse(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        humor = parse_qs(u.query).get("humor", ["neutral"])[0]
        roll = parse_qs(u.query).get("roll", ["robin"])[0]
        steg = int(parse_qs(u.query)["steg"][0]) if "steg" in parse_qs(u.query) else None  # prov: mat_rost.py
        cfg = float(parse_qs(u.query)["cfg"][0]) if "cfg" in parse_qs(u.query) else None
        if "lora" in parse_qs(u.query):  # jämförelse bas/LoRA (mat_rost.py --lora); väntar på pågående tal
            try:
                with LOCK:
                    satt_lora(parse_qs(u.query)["lora"][0] == "1")
            except RuntimeError as e:
                return self.send_error(409, explain=str(e))
        if u.path == "/reload_humor":  # klippen läses vid varje anrop, inget att ladda om
            return self._json(b'{"ok": true}')
        if u.path not in ("/say_stream", "/say"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        text = body.decode("utf-8")
        t0, forsta, ljud_s = time.perf_counter(), None, 0.0
        if u.path == "/say_stream":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            hel = True
            for w in tala(text, humor, roll, steg, cfg):
                forsta = forsta or time.perf_counter() - t0
                ljud_s += len(w) / SR_UT
                pcm = (np.clip(w, -1, 1) * 32767).astype("<i2").tobytes()
                bit = struct.pack("<I", len(pcm)) + pcm
                try:
                    self.wfile.write(b"%x\r\n" % len(bit) + bit + b"\r\n")
                    self.wfile.flush()
                except OSError:  # mottagaren har kopplat ner (avbrott)
                    hel = False
                    break
            if hel:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    hel = False
            if not hel:
                self.close_connection = True
        else:
            delar = list(tala(text, humor, roll, steg, cfg))
            forsta = time.perf_counter() - t0
            w = np.concatenate(delar) if delar else np.zeros(1, np.float32)
            ljud_s = len(w) / SR_UT
            buf = io.BytesIO()
            sf.write(buf, w, SR_UT, format="WAV", subtype="PCM_16")
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        print(f"röst (voxcpm, {humor}): första {forsta or 0:.2f} s, {ljud_s:.1f} s ljud på "
              f"{time.perf_counter() - t0:.2f} s: {text[:50]}", flush=True)

    def _json(self, b):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8797)
    args = ap.parse_args()
    t = time.time()
    ladda()
    for h in ["neutral", "glad"]:  # uppvärmning och kompilering
        for _ in tala("Hej, nu är jag igång och redo att prata.", h):
            pass
    print(f"Talserver (VoxCPM2): http://127.0.0.1:{args.port}, redo på {time.time() - t:.0f} s", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
