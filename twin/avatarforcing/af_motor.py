"""Avatar Forcing som strömmande motor: ljud in i bitar, färdiga helbilder (v4-bilden) ut, block om 10 bilder.

Modellen (CVPR 2026) är blockkausal: varje block om 10 bilder räknas fram ur de föregående (KV-cache) och villkoren
för just de bildrutorna: avatarens ljud, användarens ljud och användarens rörelse. Därför går den att strömma:

  - Tomgång: Avatar Forcing själv på tystnad (andning, blick, små rörelser), 600 bilder, sömlös loop. Rörelsen
    (latenterna) sparas för varje bild.
  - Ett svar börjar i tomgångsbildens tillstånd: KV-cachen fylls med tomgångens senaste 50 latenter (som om de
    vore det första blocket), så det första talblocket fortsätter rörelsen utan hopp.
  - Ljudet: wav2vec2 över ett glidande fönster (1,5 s bakåt, 0,2 s framåt) för de 12 bildrutor blocket behöver.
  - Positionerna (RoPE, högst 1024) börjar om från 0 för varje svar; långa svar flyttas tillbaka (rebase).
  - Lyssnarläget: samma block med användarens ljud (mikrofonen) och rörelse (kameran), avatarens ljud tyst.
  - Ansiktsrutan (512 px) klistras in i v4-helbilden med mjuk kant.
"""
import hashlib
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PAD = 256  # px kant runt helbilden (se Motor.__init__)
UPP = 0.10  # rutans mitt så här mycket (av sidan) ovanför ansiktets mitt: plats för håret
HEL = True  # hela bilden ritas av modellen (inget inklistrat i stillbilden: då stod delar av tröjan still)
HEL_INSET = 0.04  # så mycket av rutan skärs bort runt om (döljer kanterna när stabiliseringen flyttar bilden)
UPPSKALA = os.environ.get("AF_UPPSKALA", "1") == "1"  # sr.py
DETALJ = float(os.environ.get("AF_DETALJ", "1.0"))  # finstruktur från källfotot (0 = av; då sr.py/bilinjär)
# Real-ESRGAN bara i munnen (8 % av bilden): skärpan i munnen 27 -> 43 % av originalvideons (twin/eval/mat.py),
# synk och identitet oförändrade, ~8 ms mer per block med alla tre igång (2026-12-06)
MUNSR = os.environ.get("AF_MUNSR", "1") == "1"
MUNSR_BLAND = float(os.environ.get("AF_MUNSR_BLAND", "1.0"))  # andel Real-ESRGAN i munnen (resten bikubisk)  # Real-ESRGAN (sr.py) bara i munnen, där fotots detaljer inte används
DETALJ_TOL = 0.10  # hur olika fotot och modellens bild får vara innan fotots detaljer tonas bort
HEL_STORLEK = int(os.environ.get("AF_STORLEK", "1280" if (UPPSKALA or DETALJ > 0) else "768"))  # px, kvadratisk bild
REPO = HERE / "AvatarForcing"
PRIV = HERE / "private"
sys.path.insert(0, str(REPO))
_cwd = os.getcwd()
os.chdir(REPO)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import inference as af  # noqa: E402

if os.environ.get("AF_BLOCK", "10") != "10":  # originalets KV-uppdatering flyttar alltid 10 rader: skrivs om för valfri blocklängd (rör inte 10)
    from models.avatarforcing import flow_transformer as _ft  # noqa: E402

    def _kv_upd(kv_cache, k_new, v_new):
        n = k_new.shape[2] - 2  # nya rader: som originalet tas alla utom de 2 sista
        if n + 2 >= kv_cache["k"].shape[2]:
            c = kv_cache["k"].shape[2]
            kv_cache["k"][:] = k_new[:, :, -c - 2:-2]
            kv_cache["v"][:] = v_new[:, :, -c - 2:-2]
            return
        for x, new in ((kv_cache["k"], k_new), (kv_cache["v"], v_new)):
            x[:, :, :-n] = x[:, :, n:].clone()
            x[:, :, -n:] = new[:, :, :-2]
    _ft.Attention.update_kv_cache = staticmethod(_kv_upd)
import sr  # noqa: E402
import lora  # noqa: E402
import graf  # noqa: E402

# CUDA-grafer för brusborttagningen (graf.py): hela blocket i ett paket, så att ansiktet hinner med realtid även när
# språkmodellen skriver samtidigt. AF_GRAF=0 kör den gamla vägen.
GRAF = os.environ.get("AF_GRAF", "1") == "1"
TRT = os.environ.get("AF_TRT", "1") == "1"  # bildavkodaren i TensorRT (trt_avkodare.py)
# Transformerns framåtsteg genom torch.compile (Triton slår ihop normering, adaLN, RoPE och elementvisa steg) innan
# brusborttagningen spelas in som CUDA-graf: 15,2 -> 10,0 ms per block (opt_brus.py, 2026-12-06). ~30 s mer vid start.
KOMPILERA = os.environ.get("AF_KOMPILERA", "1") == "1"
# Eleven (destill.py): 2 steg i en variant i stället för 8 steg i tre. "1" = private/destill/elev_k2.pt, eller en
# sökväg; "0" = läraren. Mätt 2026-12-06 (mat.py, mat_gpu alla3): identitet 0,64 = 0,64, skärpa 41 % (39), darr 99 %
# (110), synk 0,36 (0,37-0,45 mellan körningar); block 59-75 ms (79), hjärnan 27 tok/s (24) när alla tre räknar.
# 2026-12-07: läraren igen (AF_ELEV=0). Eleven kostade läppsynken: över tio mätklipp, parvis, synk r 0,256 mot lärarens
# 0,307 i samma grafväg (+0,051 +-0,015, bättre i 7/10) och originalet 0,348; munnen rörde sig ~15 % mindre och höll
# inte röstens takt (Robin: "stämmer inte med röstens takt"). Läraren kostar 14 ms brus per block i stället för 7.
ELEV = os.environ.get("AF_ELEV", "0")
# utstorlekar (px) som får en egen avkodningsgraf vid start, utöver AF_STORLEK: mobilen hämtar 600 px, mötesroboten 720
UT_STORLEKAR = [int(v) for v in os.environ.get("AF_UT_STORLEKAR", "600,720").split(",") if v.strip()]

os.chdir(_cwd)

FPS = 25
SR = 16000
HOP = SR // FPS          # 640 prov per bild
BLOCK = int(os.environ.get("AF_BLOCK", "10"))  # bilder per block (modellen är tränad på 10; 5 provas, README "What is next" 3)
CLIP = 50                # första blocket / kontextlängd
CTX_F = int(os.environ.get("AF_CTX_F", "38"))              # bildrutor bakåt i ljudfönstret
LA_F = int(os.environ.get("AF_LA_F", "5"))                # bildrutor framåt (framförhållning)
# Utvecklingsplanen del 2: första talblocket ritas när det finns ljud till BLOCK - AV_SKIFT + FORSTA_LA bilder; det som
# saknas av framförhållningen fylls med tystnad (bara första blocket). Standard = som förut (0,68 s ljud).
FORSTA_LA = int(os.environ.get("AF_FORSTA_LA", "3"))  # 3: 0,44 s ljud i st f 0,68; synken i början oförändrad, läppslut som förut (2 tappade läppsluten), del 2 2026-12-07
TOMGANG = 600
TOMGANG_DAMP = 0.55      # tomgångens rörelse mot neutralläget (latent 0 = v4-bilden)
GLID = 10                # bilder som glider från tomgången in i talet

# Gester och blinkspärr (riktningar.py mäter vilka rörelseriktningar som styr vad). Måtten: huvudets vinklar i grader
# (MediaPipe; pitch + = ner, yaw + = Robins vänster) och ansiktets blendshapes 0..1.
STYR = ["pitch", "yaw", "roll", "blink_v", "blink_h", "le", "bryn_upp", "bryn_ner", "titta_upp", "kak", "lapp", "blick_h",
        "blick_v"]
BLINK_STANGD = 0.45      # blendshape över det: ögat räknas som slutet
BLINK_MAX = int(os.environ.get("AF_BLINK_MAX", "12"))  # 2026-12-07: 6 -> 12, modellens egna blinkningar släpps igenom           # så många bilder i rad (240 ms) får ögonen vara slutna; längre öppnas de
BLINK_OPPEN = 0.30       # dit ögonen öppnas när spärren slår till
GEST_VIKT = 4.0          # gestens mål ska nås ...
GEST_HALL = 0.7          # ... medan övriga mått bara hålls ungefär still
DRIFT_TAU = 2.0          # s: rörelsens långsamma del (driften)
DRIFT_K = float(os.environ.get("AF_DRIFT_K", "0.6"))           # så mycket av driften som dras tillbaka per bild
LUGN = float(os.environ.get("AF_LUGN", "0.35"))  # så mycket av huvudets egna rörelse som behålls (1 = som modellen; 0,45 gav 9,3° vridning mot Robins 8,1°, modellen själv 17,6°)
KAK_STANGD = 0.02        # hakan (jawOpen) i tystnad
LAPP_STANGD = 0.0        # läppöppningen (inre läppar / ansiktshöjd) i tystnad (sikta på stängd; 0,008 landade på 0,022)
# wav2vec2:s förbehandling normaliserar ljudet (medel 0, varians 1) över det den får. Originalet ger den hela klippet;
# vi gav den bara blockets fönster (2,2 s), så varje block fick sin egen förstärkning: en paus eller ett mjukt
# meningsslut blåstes upp till "tal" (munnen halvöppen och i fel takt), och ett mjukt slut efter högt tal trycktes ner
# (munnen stannade medan rösten fortsatte). Nu: normaliseringen räknas över de senaste NORM_S sekunderna (0 = som förut).
NORM_S = float(os.environ.get("AF_NORM_S", "10"))
TYST_NIVA = float(os.environ.get("AF_TYST_NIVA", "0.012"))       # ljudets RMS (-1..1) under det: tyst
TYST_FORE, TYST_EFTER = 2, 2  # munnen öppnas 2 bilder före ljudet och stängs 2 bilder efter
TYST_RAMP = 3            # ... och glider stängd/öppen över 3 bilder (inte på en bild)
AV_SKIFT = 2             # bilder: modellen lägger munnen 120 ms före ljudet (uppmätt); ljudet förskjuts 2 bilder -> ca 40 ms
KONTAKT = 0.7            # ögonkontakt: så mycket av blicken som dras mot kameran (resten: modellens egna blickar)
BLICK_K_YAW = -0.0914    # Robins ögon mot huvudets vridning (blick per grad, uppmätt i hans video, r = -0,73)
BLICK_K_PITCH = 0.0545   # och mot nickningen (r = +0,68)
BLINK_SENAST = int(os.environ.get("AF_BLINK_SENAST", "40"))  # 125 -> 40 (1,6 s): Robin blinkar 14 gånger på 25 s (LLF)      # bilder (5 s) utan blinkning: då blinkar han
BLINK_KURVA = [0.35, 0.75, 0.85, 0.6, 0.25]
# 2026-12-07 med LLF-stilen: 0,85. Mätt på "Berätta ett minne" (25 s, utanför träningen), Robin / ny / förut:
# nick 0,75 / 0,71 / 0,62 grader, vridning 0,39 / 0,40 / 0,42, blinkningar 14 / 7 / 4, läppsynk r - / 0,43 / 0,33
# Nicken i tal: munförstärkningen (del 3) gav nick sd 0,79 -> 1,07 mot Robins 0,83 (eftermätningen 2026-12-07).
# LUGN_PITCH_TAL skalar dämpningen av just nicken i tal (1 = som LUGN_STIL, mindre = lugnare nick).
# Eftermätningen visade varför: med förstärkningen följde nicken munnen (r -0,56 till -0,78, Robin +0,1 till +0,3,
# före 0): munnens riktningar i rörelsen drar med sig huvudet bakåt vid varje stavelse. MUN_HALL_HUVUD tar bort det.
MUN_HALL_HUVUD = os.environ.get("AF_MUN_HALL_HUVUD", "1") == "1"
LUGN_PITCH_TAL = float(os.environ.get("AF_LUGN_PITCH_TAL", "1.0"))
LUGN_STIL = float(os.environ.get("AF_LUGN_STIL", "0.85"))  # dämpningen i tal med Robins stil (0,35 gav 5,4° mot hans 8,1°)
# Del 4: i lyssnarläget är avatarens ljudvillkor wav2vec av ren tystnad (nollor), som modellen aldrig såg i träningen
# (AvatarVoice: ger spökrörelser i munnen). VILA_BRUS = nivå i dBFS för rosa brus i stället (0 = av, nollor som förut).
VILA_BRUS = float(os.environ.get("AF_VILA_BRUS", "0"))
MUN_FORST = float(os.environ.get("AF_MUN_FORST", "1.6"))  # 1,6 (2026-12-07 kväll): Robin tyckte 2,6 var för stor; toppar 92 % av hans, nicken som hans  # del 3: modellens egen käk-/läppöppning i tal förstärks (1 = av). Munnen öppnade sig ~halva Robins; 2,6 gav 95-106 %, Robin godkände 2026-12-07
STIL = float(os.environ.get("AF_STIL", "1.0"))  # Robins egen rörelsestil (trana.py) i tal: 0 = av
JAMN = 0.0               # utjämning av huvudvinklarna: av (provat 0,7 med STAB_G 0,4: ryck 0,13 -> 0,20, stabiliseringen släpade)
JAMN_G = 0.45            # medlets snabbhet per bild (lägre = jämnare men trögare)
STAB_G = 1.0             # stabiliseringens utjämning per bild: 1 = ingen (den måste följa huvudet direkt)
SKARV = int(os.environ.get("AF_SKARV", "5"))              # bilder som ett hopp vid blockskarven tonas bort över
# AF_MELLAN=1: en mellanbild före varje bild (50 bilder/s). Mellanbildens rörelse är medel av grannarnas latenter
# (efter justering och darrfilter) och ritas av samma avkodare: en riktig pose, inte en övertoning i pixlar.
# Session.mellan_ut får mellanbilderna parallellt med bilderna (samma antal), så allt som räknar tid i bilder är orört.
MELLAN = os.environ.get("AF_MELLAN", "0") == "1"
# AF_VSR=<kvalitet> (t.ex. HIGH, ULTRA): modellens 512-bild förstoras av NVIDIA:s videouppskalning (nvidia-vfx,
# Tensor-kärnor) i stället för fotots detaljer och Real-ESRGAN. Tom = av. Grafer stängs av för den vägen.
VSR = "" if os.environ.get("AF_VSR", "") in ("", "0") else os.environ["AF_VSR"]  # AF_VSR=0 = av
# Lyssnarbilderna med ULTRA tog kortet från hjärnan när en tur började (2026-12-11, hel_kedja: "hörs" p50 0,613 mot
# 0,504 utan ULTRA; kortet 53 % upptaget medan tvillingen bara lyssnade). Därför vilar ULTRA för lyssnarbilderna från
# att användaren tystnat (VSR_TYST_S tyst efter tal inom VSR_FONSTER_S) tills hen pratar igen eller talet börjar; de
# bilderna ritas då som utan VSR (i grafen) och släpps ändå oftast när talet börjar (k_fran). Talbilderna har alltid VSR.
VSR_TYST_S = float(os.environ.get("AF_VSR_TYST_S", "0.25"))
VSR_FONSTER_S = float(os.environ.get("AF_VSR_FONSTER_S", "4"))
VSR_LYSS = os.environ.get("AF_VSR_LYSS", "vila")  # vila (standard), alltid, aldrig: ULTRA på lyssnarbilderna
# SKARV får vara längre än ett block: det som återstår av rättelsen räknas då med i nästa skarvs hopp (rättelsen
# utgår alltid från det som visats). Med 5 bilder per block räcker 5 inte för att tona bort hoppet mjukt.
# Darrfilter: modellen darrar i sidled i tre-fyra alfa-riktningar (yaw-kopplade 4, 15, 16 och inre brynen 13):
# 1,5-2,6x så ryckigt och 1,6-3,5x så snabbt som Robins riktiga video i samma kodning, medan mun, ögon och nickar
# låg på riktig nivå (analysera_ryck.py riktningar). Ett kausalt lågpass (en pol, DARR_TAU bilder) på just dem tog
# stela ansiktspunkters ryck från 0,118 till 0,08 (riktig video 0,075), utan fördröjning i munnen.
DARR = [4, 13, 15, 16]
DARR_TAU = float(os.environ.get("AF_DARR_TAU", "2.5"))
# One Euro-filter i stället för det fasta (AF_EURO_BETA > 0): utjämningen följer farten. Nära stillastående jämnas
# det hårdare (AF_EURO_MIN Hz; det fasta filtret motsvarar cirka 1,6 Hz), snabba rörelser släpps igenom med mindre
# fördröjning. BETA är per enhet fart i darrfiltrets riktningar (enheter/s).
EURO_BETA = float(os.environ.get("AF_EURO_BETA", "0"))
EURO_MIN = float(os.environ.get("AF_EURO_MIN", "1.0"))
EURO_FART: list = []  # farten per bild (för att välja BETA; diag_mun skriver ut fördelningen)
REPRIS_IN, REPRIS_UT = 4, 8  # bilder: in i Robins riktiga rörelse (skratt) och tillbaka till modellens
# Riktiga nickar (Robin 2026-12-07: "våran modell gör ju ingen nick, utan är mer som någon tic"): när tvillingen
# lyssnar spelas Robins riktiga lyssnarrörelse (nick_data.py: stycken om 2-5 s ur lyssna_nicka-tagningarna, med nickar,
# småleenden och munnen som den var) varvat med korta stunder av modellens egen rörelse. 0 = av.
LYSSNA_NICK = os.environ.get("AF_LYSSNA_NICK", "1") == "1"  # på: Robin godkände v2 2026-12-07
LYSS_IN, LYSS_UT = 8, 10        # bilder: in i och ut ur ett stycke (längre än skrattets: huvudet ska inte rycka)
LYSS_PAUS = (5, 25)             # bilder med modellens rörelse mellan styckena
# Telefonen filmade nära: hans vinklar blev större i modellen (nick 1,2 mot 0,82, vridning 1,6 mot 0,79, mätt med
# samma MediaPipe). Huvudets vinklar i styckena dras därför mot vilovinkeln, som LUGN gör med modellens egna.
# Storlek och läge under styckena: han lutade sig ibland mot telefonen (ansiktet växte); stabiliseras helt som skrattet.
LYSS_STABIL = os.environ.get("AF_LYSS_STABIL", "0") == "1"
# Grundläget: koderna ur tagningarna bär telefonens utsnitt (ansiktet en annan storlek än modellens, stabiliseringen
# skalade 1,22x och ansiktet zoomade ändå 8 % in och ut vid varje byte, Robin 2026-12-07). Styckets median byts mot
# modellens tomgångsmedel, så att bara hans rörelse (nickar, leenden, blinkningar) följer med.
LYSS_GRUND = os.environ.get("AF_LYSS_GRUND", "1") == "1"
# Kvar efter grundläget: modellen ritar hans koder ca 6 % mindre än sin egen rörelse (stabiliseringens skattning
# ser det inte), mätt med MediaPipe (kind till kind) i diag_mun.py vila. Rättas under styckena, i takt med intoningen.
LYSS_SKALA = float(os.environ.get("AF_LYSS_SKALA", "1.06"))
LYSS_GRUND_SATT = os.environ.get("AF_LYSS_GRUND_SATT", "geo")  # geo: bara storlek/läge; annars allt utom mun och ögon
LYSS_LUGN = float(os.environ.get("AF_LYSS_LUGN", "0.4"))  # 0,4: nick 0,91 mot 0,82, omfång 8,9° mot 8,0°
REPRIS_STABIL = float(os.environ.get("AF_REPRIS_STABIL", "1.0"))  # stabilisering av storlek/läge under skrattet
GEST_TAK = 3.2          # största ändring, i riktningarnas spridningar (en blick 18° åt sidan är ca 2,8)


def _kuvert(upp, topp, ner):
    a, b, c = int(upp * FPS), int(topp * FPS), int(ner * FPS)
    s = lambda k: 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, max(k, 1)))  # noqa: E731
    return np.concatenate([s(a), np.ones(b), s(c)[::-1]])


def _svang(sek, cykler, amp):
    t = np.linspace(0, 1, int(sek * FPS))
    return amp * np.sin(np.pi * t) ** 0.7 * np.sin(2 * np.pi * cykler * t)


def _skratt_kak():
    e = _kuvert(0.25, 1.6, 0.8)
    t = np.arange(len(e)) / FPS
    return e * (0.15 + 0.1 * np.sin(2 * np.pi * 4.0 * t))  # "ha-ha-ha", ca 4 per sekund


def _h(kuv, **kan):
    e = _kuvert(*kuv)
    return {k: v * e for k, v in kan.items()}


GESTER_AF = {
    "nicka": lambda: {"pitch": _svang(1.6, 2, 6.0)},
    "skaka_huvudet": lambda: {"yaw": _svang(1.8, 2, 10.0)},
    "titta_hoger": lambda: _h((0.45, 1.0, 0.55), yaw=-18.0),
    "titta_vanster": lambda: _h((0.45, 1.0, 0.55), yaw=18.0),
    "titta_upp": lambda: _h((0.4, 1.0, 0.5), pitch=-9.0, titta_upp=0.25),
    "luta_huvudet": lambda: _h((0.5, 1.4, 0.6), roll=8.0),
    "le": lambda: _h((0.35, 1.8, 0.7), le=0.45),
    "skratta": lambda: {**_h((0.25, 1.6, 0.8), le=0.6, pitch=-3.0), "kak": _skratt_kak()},
    "fundera": lambda: _h((0.5, 1.6, 0.6), bryn_ner=0.25, titta_upp=0.2, yaw=6.0, roll=4.0),
    "forvanad": lambda: _h((0.2, 1.0, 0.6), bryn_upp=0.07, bryn_ner=-0.15, blink_v=-0.08, blink_h=-0.08, kak=0.15),
    "chockad": lambda: _h((0.15, 1.0, 0.7), bryn_upp=0.09, bryn_ner=-0.2, blink_v=-0.1, blink_h=-0.1, kak=0.4, pitch=-3.0),
    "ledsen": lambda: _h((0.6, 1.8, 0.8), pitch=6.0, blink_v=0.12, blink_h=0.12, le=-0.1),
    "skeptisk": lambda: _h((0.4, 1.4, 0.6), bryn_ner=0.2, roll=5.0, yaw=-6.0, le=0.1),
    "hoja_ogonbrynen": lambda: _h((0.25, 0.9, 0.5), bryn_upp=0.08, bryn_ner=-0.15),
    "blinka": lambda: _h((0.12, 0.25, 0.2), blink_h=0.7),
    "sucka": lambda: _h((0.5, 1.0, 0.8), pitch=5.0, blink_v=0.25, blink_h=0.25),
    "missnojd": lambda: _h((0.5, 1.4, 0.6), bryn_ner=0.25, le=-0.1, pitch=3.0),
    # små gester (appen lägger in dem av sig själv efter vad han säger; samma namn som Dittos)
    "nick_liten": lambda: {"pitch": 3.5 * np.sin(np.pi * np.linspace(0, 1, int(0.6 * FPS))) ** 1.5},
    "le_liten": lambda: _h((0.3, 0.8, 0.5), le=0.25),
    "hoja_liten": lambda: _h((0.2, 0.5, 0.35), bryn_upp=0.05, bryn_ner=-0.1),
    "luta_liten": lambda: _h((0.4, 0.8, 0.5), roll=4.0),
    "fundera_liten": lambda: _h((0.4, 0.9, 0.5), bryn_ner=0.12, titta_upp=0.12, yaw=3.0),
}
MAXPOS = 1000


class Motor:
    def __init__(self, bild: str, nfe: int = 10, a_cfg: float = 2.0, u_cfg: float = 1.0, seed: int = 25,
                 halv: bool = True):
        os.chdir(REPO)
        opt = OmegaConf.merge(OmegaConf.load("configs/inference.yaml"), OmegaConf.create({
            "mae_ckpt_path": "pretrained_dir/motion_autoencoder.pth", "ckpt_path": "pretrained_dir/flow_transformer.pth",
            "result_dir": str(PRIV), "rank": 0, "ngpus": 1, "num_frames_per_block": BLOCK}))
        af.opt = opt
        agent = af.InferenceAgent(opt)
        os.chdir(_cwd)
        self.agent, self.G, self.dp = agent, agent.G, agent.data_processor
        # Ansiktsdetektorn (face_alignment, SFD) sätter torch.backends.cudnn.benchmark = True i VARJE anrop, och flaggan
        # gäller hela processen: efter första kamerabilden med ett ansikte provkörde rösten algoritmer för varje ny
        # mening (första ljudet 2,8 s i stället för 0,13) och detektorns eget anrop tog 5-8 s (503 från proxyn, första
        # frågan i ett möte 5 s sen). Kroken stänger av flaggan igen precis innan nätet räknar. (2026-12-07)
        try:
            self.dp.fa.face_detector.face_detector.register_forward_pre_hook(
                lambda *_: setattr(torch.backends.cudnn, "benchmark", False))
        except AttributeError as e:
            print("OBS: kunde inte kroka ansiktsdetektorn (cudnn.benchmark kan slås på):", e, flush=True)
        torch.backends.cudnn.benchmark = False
        # Mindre grafikminne (kortet delas med språkmodellen): ansiktsdetektorns landmärkesmodell används aldrig (bara
        # rutan behövs), och vikterna kan ligga i bf16 (allt körs ändå under bf16-autocast).
        self.dp.fa.face_alignment_net = None
        if halv:  # bara bildavkodaren: hela modellen i bf16 gjorde om transformerns RoPE-tabell (komplexa tal) till
            # reella tal, och munrörelsen sjönk till hälften (mätt: 0,027 mot 0,056)
            self.G.motion_autoencoder.to(torch.bfloat16)
            self.G.motion_autoencoder.dec.direction.float()  # QR-uppdelningen finns inte i bf16
        # Robins egen rörelsestil (trana.py): LoRA på rörelsetransformern, används när han pratar (STIL), aldrig när
        # han lyssnar eller i tomgången
        self.stil = False
        # AF_STIL_FIL: annan rörelsestil, t.ex. private/trana_llf_vikt/lora.pt (bara Robins LLF-inspelningar)
        # standard sedan 2026-12-07: LLF-stilen om den finns (gamla: AF_STIL_FIL=private/trana/lora.pt)
        lf = Path(os.environ.get("AF_STIL_FIL") or next((f for f in (PRIV / "trana_llf_vikt" / "lora.pt",
                                                                     PRIV / "trana" / "lora.pt") if f.exists())))
        if not lf.is_absolute():
            lf = HERE / lf
        if STIL > 0 and lf.exists():
            ck = torch.load(lf, map_location="cpu", weights_only=False)
            lora.ladda(self.G.flow_transformer, ck["sd"], r=ck["r"], alpha=ck["r"])
            self.stil = True
            print(f"rörelsestil: {lf.name} (steg {ck['steg']}, kontroll {ck['kontroll']:.4f} mot {ck['fore']:.4f})", flush=True)
        # Eleven (destill.py): K steg och en variant i stället för 8 steg i tre (AF_ELEV=sökväg, eller 1 = standardfilen)
        self.elev_steg = None
        ef = ELEV if ELEV not in ("", "0", "1") else (str(PRIV / "destill" / "elev_k2.pt") if ELEV == "1" else "")
        if ef and Path(ef).exists():
            import elev
            ck = torch.load(ef, map_location="cpu", weights_only=False)
            elev.lagg_till(self.G.flow_transformer, ck["r"], float(ck["r"]))
            elev.ladda(self.G.flow_transformer, ck["dl"])
            self.elev_steg = [float(t) for t in ck["steg"]]
            print(f"elev: {Path(ef).name}, {len(self.elev_steg)} steg {self.elev_steg}", flush=True)
        # 5-block-eleven (destill5.py): LoRA som gör två halvblock som lärarens hela block. Alltid på med AF_BLOCK=5;
        # AF_BLOCK_LORA=0 kör modellen utan den (nollprovet), eller en sökväg till en annan fil.
        bl = os.environ.get("AF_BLOCK_LORA", "1")
        bf = (str(PRIV / "destill" / f"block{BLOCK}.pt") if bl == "1" else bl) if BLOCK != 10 and bl != "0" else ""
        if bf and Path(bf).exists():
            import elev
            ck = torch.load(bf, map_location="cpu", weights_only=False)
            elev.lagg_till(self.G.flow_transformer, ck["r"], float(ck["r"]))
            elev.ladda(self.G.flow_transformer, ck["dl"])
            if self.elev_steg is None and os.environ.get("AF_BLOCK_LORA_IHOP", "1") == "1":
                n = elev.sla_ihop(self.G.flow_transformer)  # alltid på: in i vikterna, ingen extra kostnad
                print(f"5-block-elev: {Path(bf).name}, ihopslagen i {n} lager", flush=True)
            else:
                elev.DLinear.PA[0] = True
                print(f"5-block-elev: {Path(bf).name}", flush=True)
        lora.SKALA[0] = 0.0
        torch.cuda.empty_cache()
        self.nfe, self.a_cfg, self.u_cfg = nfe, a_cfg, u_cfg
        torch.manual_seed(seed)
        # lyssnarbilderna med färre steg (räcker för nickar och blick, och lyssnarströmmen måste hinna med realtid
        # bredvid hörseln och språkmodellen); talet med fulla steg (läpparna)
        self.steg_tal = torch.tensor(np.linspace(opt.num_train_timestep, 0, nfe - 1).tolist())
        self.steg_lyssna = torch.tensor(np.linspace(opt.num_train_timestep, 0, max(3, nfe // 2) - 1).tolist())
        # Första talblocket med färre steg (6 i stället för 9): det är det som står mellan rösten och första bilden.
        # Lyssnandet ritas redan med 4 steg; resten av talet med alla.
        self.steg_forsta = torch.tensor(np.linspace(opt.num_train_timestep, 0, max(4, nfe // 2 + 2) - 1).tolist())
        self.G.denoising_step_list = self.steg_tal
        self._brus: dict = {}
        self._graf_pool = torch.cuda.graph_pool_handle() if GRAF else None
        if GRAF:
            graf.installera(self.G)
            if KOMPILERA:
                ftm = self.G.flow_transformer
                ftm.forward_with_precomputed = torch.compile(ftm.forward_with_precomputed, dynamic=False)
        self._wa_graf = None  # wav2vec2 som CUDA-graf för blockens fasta längd (_wa)
        graf.lappa_avkodare()  # koordinatnätet på kortet (snabbare även utan grafer)

        # helbilden och ansiktsrutan (samma utsnitt som repots preprocess_face, men vi sparar var den sitter)
        self.full = cv2.imread(bild)
        # Bilden förlängs med kanten (enfärgad bakgrund) så att ansiktsrutan får sin fulla storlek även när håret går
        # nästan upp till bildkanten. Annars klipptes rutan där, och hårtoppen kom från stillbilden och stod still.
        self.fullp = cv2.copyMakeBorder(self.full, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
        # Rutan: lika stor som repots utsnitt (då ritar modellen ansiktet i stillbildens storlek), men flyttad
        # uppåt i den förlängda bilden så att hela håret ryms med marginal.
        if HEL:  # repots utsnitt, centrerat på ansiktet (som modellen är tränad på); hela rutan blir bilden
            self.box = self._ruta(self.fullp)
        else:
            bx0, by0, bx1, by1 = self._ruta(self.full)
            side = bx1 - bx0
            fx0, fy0, fx1, fy1 = self._ruta(self.fullp, ansikte=True)
            cx, cy = (fx0 + fx1) // 2, (fy0 + fy1) // 2 - int(UPP * side)
            self.box = (cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side)
        x0, y0, x1, y1 = self.box
        print(f"ansiktsruta {self.box} (med {PAD} px kant), bild {self.full.shape[1]}x{self.full.shape[0]}", flush=True)
        crop = cv2.cvtColor(self.fullp[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        ref = self.dp.transform(image=cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA))["image"][None]
        with torch.no_grad(), self._ac():
            s_r, r_s_lambda, feats = self.G.encode_image_into_latent(ref.cuda())
            self.r_s = self.G.motion_autoencoder.dec.direction(r_s_lambda)
        self.s_r = s_r.unsqueeze(1)
        self.feats1 = feats  # en uppsättning (TensorRT-motorn upprepar själv: 10 gånger mindre inbakat)
        self.feats10 = [f.repeat_interleave(BLOCK, dim=0) for f in feats]
        self._trt = None
        if TRT:  # bildavkodaren i TensorRT (trt_avkodare.py): 8,8 i stället för 24 ms per block, närmare fp32
            try:
                import trt_avkodare
                self._trt = trt_avkodare.ladda(self, hashlib.md5(open(bild, "rb").read()).hexdigest()[:10])
            except Exception as e:  # noqa: BLE001 - PyTorch-vägen fungerar alltid
                print(f"TensorRT-avkodaren gick inte ({type(e).__name__}: {e}), kör PyTorch", flush=True)
        side = x1 - x0
        # Stillbildens ansikte i rutan (mitt, bredd, haka): stabiliseringen siktar hit, och masken byggs runt det.
        self.still_geo = self._geo(crop)
        self.mun_ruta = self._mun_ruta(crop) if MUNSR and sr.VIKTER.exists() else None
        if self.mun_ruta is not None:
            sr.modell_mun()
            mx0, my0, mx1, my1 = self.mun_ruta
            sr.forbered_mun_trt((BLOCK, 3, my1 - my0, mx1 - mx0))
        m = np.zeros((side, side), np.float32)
        k = max(8, side // 14)  # mjuk kant så att ansiktsrutan smälter in i bilden runt om
        top = 0 if y0 < PAD else k  # överkanten ligger i den förlängda bakgrunden: ingen kant där (håret ska med)
        m[top:-k, k:-k] = 1
        mask = cv2.GaussianBlur(m, (0, 0), k / 2)
        # Huvud och hals rör sig, axlarna tonar över till stillbilden: modellen ritar kroppen i en annan storlek
        # än stillbilden, och utan det blev det en suddig skarv över tröjan.
        chin = self.still_geo[3]
        yy = np.arange(side, dtype=np.float32)
        b = min(chin + 0.25 * side, side - 1.5 * k)
        a = min(chin + 0.08 * side, b - 0.08 * side)
        ramp = np.clip((b - yy) / (b - a), 0, 1)
        ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
        self.mask = (mask * ramp[:, None])[..., None]

        # tysta villkor (användaren tyst och stilla i ett svar; avataren tyst i lyssnarläget)
        self.still_frame = self._user_tensor(crop)  # stillastående "användare": neutralt ansikte (Robins eget)
        with torch.no_grad(), self._ac():
            self.tyst12 = self._wa(np.zeros((CTX_F + BLOCK + 2 + LA_F) * HOP, np.float32), CTX_F + BLOCK + 2 + LA_F)[
                :, CTX_F:CTX_F + BLOCK + 2]
            self.vila12 = None
            if VILA_BRUS < 0:  # 5 s rosa brus (1/sqrt(f), fast frö), kodat en gång; blocken läser det i tur och ordning
                rng = np.random.default_rng(42)
                n = 5 * SR
                spek = np.fft.rfft(rng.standard_normal(n))
                f = np.fft.rfftfreq(n, 1 / SR)
                spek[1:] /= np.sqrt(f[1:])
                spek[0] = 0
                x = np.fft.irfft(spek, n)
                x = (x / np.sqrt(np.mean(x ** 2)) * 10 ** (VILA_BRUS / 20)).astype(np.float32)
                nf = n // HOP
                self.vila12 = self._wa(x, nf)  # (1, nf, 512)
                self._vila_i = 0
            # samma bild varje gång: koda en gång och upprepa (50 bilder på en gång tog 1,5 GB i kodaren)
            self.still_row = self.G.encode_user_motion([self.still_frame])  # (1,1,D)
            self.still_motion = self.still_row.expand(1, BLOCK + 2, -1)
        self.stabil = None
        self.gest_av = os.environ.get("AF_GEST_AV") == "1"  # prov: utan gester, blinkspärr och dämpning
        # Repriser: Robins riktiga ansiktsrörelse bild för bild (skratt_data.py), spelas i takt med det riktiga ljudet
        self.repriser = {}
        if (PRIV / "skratt" / "skratt.npz").exists():
            _rp = np.load(PRIV / "skratt" / "skratt.npz")
            self.repriser = {k: torch.from_numpy(_rp[k].astype(np.float32)).cuda() for k in _rp.files}
            print("repriser:", {k: len(v) for k, v in self.repriser.items()}, flush=True)
        self.lyssnar = []
        if (PRIV / "nick" / "nick.npz").exists():
            _ln = np.load(PRIV / "nick" / "nick.npz")
            self.lyssnar = [torch.from_numpy(_ln[k].astype(np.float32)).cuda() for k in sorted(_ln.files)]
            print(f"lyssnarstycken: {len(self.lyssnar)} ({sum(len(x) for x in self.lyssnar) / FPS:.0f} s)"
                  f"{'' if LYSSNA_NICK else ', av (AF_LYSSNA_NICK)'}", flush=True)
        self._sluten = 0  # hur många bilder i rad ögonen har varit slutna (blinkspärren)
        rf = PRIV / f"riktningar_{hashlib.md5(open(bild, 'rb').read()).hexdigest()[:10]}.npz"
        self.rk = dict(np.load(rf)) if rf.exists() else None  # riktningar.py: alfa -> huvudets vinklar och miner
        if self.rk is not None and not set(STYR) <= set(self.rk["namn"]):
            print("riktningar: gammal mätning (saknar", sorted(set(STYR) - set(self.rk["namn"])), "), kör riktningar.py", flush=True)
            self.rk = None
        if self.rk is not None:
            self.rk_i = {n: i for i, n in enumerate(self.rk["namn"])}
            A = self.rk["B"][:20, [self.rk_i[n] for n in STYR]]           # (20, |STYR|): alfa -> mått
            self._sd_a = self.rk["alfa_std"].astype(np.float64)                  # riktningarnas naturliga spridning
            self._sd_m = self.rk["std"][[self.rk_i[n] for n in STYR]].astype(np.float64)
            self._An = A * self._sd_a[:, None] / self._sd_m[None, :]           # i spridningar på båda sidor
        self.idle_lat, self.idle_frames = self._tomgang()
        fil = PRIV / f"stabil_{hashlib.md5(open(bild, 'rb').read()).hexdigest()[:10]}_p{PAD}u{UPP}{'h2' if HEL else ''}.npy"
        if fil.exists():
            self.stabil = np.load(fil)
        else:
            self.stabil = self.stabil_fit(self.idle_frames, self.idle_lat)
            np.save(fil, self.stabil)
        with torch.no_grad(), self._ac():  # tomgången igen, nu stabiliserad
            self.idle_frames = [f for i in range(0, TOMGANG, BLOCK)
                                for f in self.decode(self.idle_lat[:, i:i + BLOCK], tyst=np.ones(BLOCK))]

    # ---------- delar ----------
    @staticmethod
    def _ac():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def _ruta(self, img, ansikte=False):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mult = 360. / h
        small = cv2.resize(rgb, (0, 0), fx=mult, fy=mult, interpolation=cv2.INTER_AREA)
        b = [x for x in self.dp.fa.face_detector.detect_from_image(small) if x[4] > 0.95][0]
        x1, y1, x2, y2 = [int(v / mult) for v in b[:4]]
        if ansikte:
            return x1, y1, x2, y2
        bs = int(max((y2 - y1) / 2, (x2 - x1) / 2) * 2.0)
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        X0, Y0, X1, Y1 = max(mx - bs, 0), max(my - bs, 0), min(mx + bs, w), min(my + bs, h)
        mx, my = (X0 + X1) // 2, (Y0 + Y1) // 2
        bs = min(X1 - X0, Y1 - Y0) // 2
        return mx - bs, my - bs, mx + bs, my + bs

    def _snitt(self):
        """Bildutsnittet (x, y, bredd, höjd) i rutan när hela bilden ritas: stående 3:4, centrerat på ansiktet."""
        side = self.box[2] - self.box[0]
        i = int(side * HEL_INSET)
        n = (side - 2 * i) // 2 * 2
        return i, i, n, n

    def _geo(self, rgb_crop):
        """Ansiktets mitt (x, y), bredd och haka (y) i rutans pixlar, med samma mått som stabil_fit."""
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(HERE.parent / "gaussian" / "face_landmarker.task")),
            num_faces=1))
        p, s = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_crop))).face_landmarks[0],             rgb_crop.shape[0]
        return np.array([(p[234].x + p[454].x) / 2 * s, (p[33].y + p[263].y + p[152].y) / 3 * s,
                         (p[454].x - p[234].x) * s, p[152].y * s], np.float32)

    def _mun_ruta(self, rgb_crop, marg: float = 0.85):
        """Fast ruta runt munnen i modellens 512-bild (x0, y0, x1, y1, delbara med 4): läpparnas mitt ± marg ·
        munbredden åt sidorna, och mer nedåt (käken öppnas nedåt). Ur källfotot en gång; huvudet rör sig lite i rutan,
        så marginalen täcker det."""
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(HERE.parent / "gaussian" / "face_landmarker.task")),
            num_faces=1))
        p = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_crop))).face_landmarks[0]
        cx, cy = (p[61].x + p[291].x) / 2 * 512, (p[13].y + p[14].y) / 2 * 512
        mw = abs(p[291].x - p[61].x) * 512
        x0, x1 = cx - marg * mw - mw / 2, cx + marg * mw + mw / 2
        y0, y1 = cy - 0.6 * mw, cy + 1.1 * mw
        q = lambda v: int(min(512, max(0, round(v / 4) * 4)))
        ruta = (q(x0), q(y0), q(x1), q(y1))
        print(f"munruta {ruta} i 512-bilden ({(ruta[2] - ruta[0]) * (ruta[3] - ruta[1]) / 512 ** 2:.0%} av ytan)", flush=True)
        return ruta

    def _user_tensor(self, rgb_face):
        return self.dp.transform(image=rgb_face)["image"][None]

    def _wa(self, audio16: np.ndarray, n_frames: int, norm: tuple[float, float] | None = None):
        """wav2vec2-villkor för n_frames bildrutor ur ljudet (16 kHz). -> (1, n_frames, 512). norm: (medel, std) att
        normalisera med i stället för fönstrets egna (se NORM_S)."""
        if norm is None:
            a = self.dp.wav2vec_preprocessor(audio16, sampling_rate=SR, return_tensors="pt").input_values
        else:
            a = torch.from_numpy(((audio16 - norm[0]) / norm[1]).astype(np.float32))[None]
        need = n_frames * HOP
        a = a[:, :need] if a.shape[1] >= need else F.pad(a, (0, need - a.shape[1]))
        if GRAF and n_frames == CTX_F + BLOCK + 2 + LA_F:
            # blockens villkor har alltid samma längd: som CUDA-graf 6,7 -> 2,3 ms, samma resultat (opt_brus.py)
            if self._wa_graf is None:
                self._wa_graf = graf.Inspelad(lambda x: self.G.audio_encoder.inference(x, seq_len=n_frames),
                                              pool=self._graf_pool)
            return self._wa_graf(a.cuda(non_blocking=True)).clone()  # grafens utdata skrivs över vid nästa anrop
        return self.G.audio_encoder.inference(a.cuda(), seq_len=n_frames)

    def fonster(self, buf: np.ndarray, k: int, final: bool) -> np.ndarray | None:
        """Ljudfönstret för blocket som börjar på bild k (rader k-2 .. k+10). None om ljudet inte räcker än."""
        s = (k - 2 - CTX_F - AV_SKIFT) * HOP
        e = (k + BLOCK + LA_F - AV_SKIFT) * HOP
        if e > len(buf) and not final:
            return None
        seg = buf[max(0, s):e]
        seg = np.concatenate([np.zeros(max(0, -s), np.float32), seg])
        return np.pad(seg, (0, (e - s) - len(seg)))

    def villkor(self, avatar_win, user_win, user_motion, norm=None):
        """Villkoren för ett block (12 rader: 2 kontext + 10 nya)."""
        n = CTX_F + BLOCK + 2 + LA_F
        if avatar_win is None and getattr(self, "vila12", None) is not None:  # del 4: rosa brus i stället för nollor
            N = self.vila12.shape[1]
            a = self.vila12[:, [(self._vila_i + j) % N for j in range(BLOCK + 2)]]
            self._vila_i = (self._vila_i + BLOCK) % N
        else:
            a = self.tyst12 if avatar_win is None else self._wa(avatar_win, n, norm)[:, CTX_F:CTX_F + BLOCK + 2]
        u = self.tyst12 if user_win is None else self._wa(user_win, n, norm)[:, CTX_F:CTX_F + BLOCK + 2]
        mo = self.still_motion if user_motion is None else user_motion
        if GRAF:
            return ("graf", self._brus_for().villkor(a, u, mo))
        return self.G.prepare_cfg_condition(a, u, mo, self.r_s, seq_len=BLOCK, context_len=2)

    # ---- flera strömmar samtidigt (t.ex. laptop och mobil): varje session har sitt eget modellminne (KV) ----
    def _kv_lista(self) -> list[torch.Tensor]:
        return [d[k] for s_, c in self.G.kv_cache for d in (s_, c) for k in ("k", "v")]

    def byt_till(self, sess):
        """Lägger sessionens eget KV-minne i modellen (kopior på plats: graferna pekar på samma minne). Förut delade
        alla sessioner modellens enda minne, och två samtidiga strömmar blandade ihop varandras rörelser."""
        akt = getattr(self, "_aktiv", None)
        if akt is sess or getattr(self.G, "kv_cache", None) is None:
            self._aktiv = sess
            return
        kv = self._kv_lista()
        if akt is not None:
            if getattr(akt, "_kv", None) is None:
                akt._kv = [t.clone() for t in kv]
            else:
                for d, t in zip(akt._kv, kv):
                    d.copy_(t)
        if sess is not None and getattr(sess, "_kv", None) is not None:
            for t, src in zip(kv, sess._kv):
                t.copy_(src)
        self._aktiv = sess

    def forvarm(self):
        """Spelar in graferna för lyssnande och tal direkt vid start (annars fick första svaret vänta på inspelningen)."""
        t = time.perf_counter()
        x = (np.random.default_rng(0).standard_normal(16000 * 2) * 1000).astype("<i2")
        self._varmar = True
        for ut in [None] + UT_STORLEKAR:  # avkodningens graf per utstorlek (1280 och mötets 600)
            for lyssna in (True, False):
                s = Session(self, 0)
                s.ut_w = ut
                pcm = np.repeat(x, 3)[::2].tobytes()  # ~2 s, 24 kHz
                s.lagg_ljud(pcm, "user" if lyssna else "avatar")
                # talets första block har egna steg (steg_forsta) och därmed en egen graf. Med läraren (AF_ELEV=0)
                # spelades den annars in mitt i första svaret, och inspelningen krockade med rösten i samma process:
                # båda dog med "Offset increment outside graph capture" (Meet-tagningen 2026-12-07)
                s._forsta_tal = not lyssna
                s.step(False, lyssna=lyssna)
                if lyssna and VSR and VSR_LYSS != "alltid":  # avkodningens graf för lyssnarbilderna utan ULTRA
                    s._vsr_tvinga = True
                    s.lagg_ljud(pcm, "user")
                    s.step(False, lyssna=True)
        self._varmar = False
        lora.SKALA[0] = 0.0
        print(f"förvärmning (grafer för lyssnande och tal): {time.perf_counter() - t:.1f} s", flush=True)

    def _brus_for(self, dim: int | None = None) -> "graf.Brus":
        """Grafen för läget som gäller nu (stegen och LoRA-skalan är inbakade)."""
        if self.elev_steg is not None:
            key = ("elev", lora.SKALA[0])
            b = self._brus.get(key)
            if b is None:
                b = self._brus[key] = graf.BrusElev(self.G, self.elev_steg, self.r_s, BLOCK, 2,
                                                    dim or self.r_s.shape[-1], pool=self._graf_pool)
            return b
        key = (tuple(round(float(t), 3) for t in self.G.denoising_step_list), lora.SKALA[0])
        b = self._brus.get(key)
        if b is None:
            if not getattr(self, "_varmar", False):  # ska inte hända: en inspelning i drift krockar med rösten
                print(f"VARNING: brusgraf spelas in under drift ({key[0][:2]}.., skala {key[1]})", flush=True)
            b = self._brus[key] = graf.Brus(self.G, self.G.denoising_step_list, self.r_s, self.a_cfg, self.u_cfg, BLOCK,
                                            2, dim or self.r_s.shape[-1], pool=self._graf_pool)
        return b

    def denoise(self, x_prev2, cond, start_pos):
        """Ett block: brus -> 10 nya latenter (med 2 kontextlatenter först)."""
        if isinstance(cond, tuple) and len(cond) == 2 and cond[0] == "graf":
            return self._brus_for(x_prev2.shape[-1]).kor(x_prev2, cond[1], start_pos)
        G = self.G
        x_t = torch.cat([x_prev2, torch.randn(1, BLOCK, x_prev2.shape[-1], device="cuda")], dim=1)
        pc, pw, pa = cond
        steps = G.denoising_step_list
        for i, ts in enumerate(steps):
            x_t = G.solve_cfg(B=1, index=i, current_timestep=ts, x_t=x_t, precomputed_c=pc, precomputed_wr=pw,
                              precomputed_adaLN=pa, start_pos=start_pos, context_len=2, use_kv_cache=True,
                              a_cfg_scale=self.a_cfg, u_cfg_scale=self.u_cfg)
        G.update_kv_cache(final_latents=x_t, precomputed_c=pc, precomputed_wr=pw, precomputed_adaLN=pa,
                          start_pos=start_pos)
        return x_t

    def init_cache(self, lat50: torch.Tensor):
        """KV-cachen fylld med 50 givna latenter (positionerna 0..49), som om de var det första blocket."""
        G = self.G
        G.initialize_kv_cache(batch_size=1, dtype=torch.float32, device="cuda")
        a = self._wa(np.zeros(CLIP * HOP, np.float32), CLIP)
        mo = self.still_row.expand(1, CLIP, -1)
        pc, pw, pa = G.prepare_cfg_condition(a, a, mo, self.r_s, seq_len=CLIP, context_len=0)
        G.update_kv_cache(final_latents=lat50, precomputed_c=pc, precomputed_wr=pw, precomputed_adaLN=pa, start_pos=0)

    # ---- gester och blinkspärr i rörelsens riktningar (riktningar.py) ----
    def _alfa_mal(self, mal: np.ndarray) -> np.ndarray:
        """Önskade ändringar i måtten (n, |STYR|) -> ändring i alfa (n, 20). Måtten med ett mål ska nås (vikt
        GEST_VIKT), de andra hålls ungefär still (vikt GEST_HALL), och ändringen hålls liten i riktningarnas naturliga
        spridning (ridge) med ett tak (GEST_TAK). Att hålla allt exakt still krävde 3-4 spridningar för att öppna ögonen,
        och då blev ansiktet suddigt och förvrängt."""
        An, out = self._An, np.zeros((len(mal), 20))
        for j, t in enumerate(mal):
            if not t.any():
                continue
            w2 = np.where(np.abs(t) > 1e-6, GEST_VIKT, GEST_HALL) ** 2
            tn = t / self._sd_m
            z = np.linalg.solve(An @ (w2[:, None] * An.T) + np.eye(20), An @ (w2 * tn))
            nz = np.linalg.norm(z)
            if nz > GEST_TAK:
                z *= GEST_TAK / nz
            out[j] = z * self._sd_a
        return out

    def _mat(self, alfa: np.ndarray, namn: str) -> np.ndarray:
        B = self.rk["B"]
        return np.c_[alfa, np.ones(len(alfa))] @ B[:, self.rk_i[namn]]

    def justera(self, lat10: torch.Tensor, gest: np.ndarray | None = None, tyst: np.ndarray | None = None,
                fri: np.ndarray | None = None) -> torch.Tensor:
        """Lägger gesterna (mål i måtten, (10, |STYR|)) på rörelsen, och blinkspärren: ögonen får blinka (högst
        BLINK_MAX bilder i rad) men inte vara slutna längre, och blicken himlar inte uppåt av sig själv."""
        if self.rk is None or self.gest_av:
            return lat10
        Q = self._Q()
        with torch.autocast("cuda", enabled=False):
            alfa = (lat10[0].float() @ Q).cpu().numpy()
        mal = np.zeros((len(alfa), len(STYR)), np.float32) if gest is None else gest.astype(np.float32).copy()
        lugn = LUGN_STIL if lora.SKALA[0] > 0 else LUGN  # med Robins stil behövs mindre dämpning
        if lugn < 1:  # lugnare huvud: modellens egna vinklar (inte gesternas) dras mot vilovinkeln, munnen lämnas
            for n in ("pitch", "yaw", "roll"):
                base = self._mat(alfa, n)
                l_ = lugn * LUGN_PITCH_TAL if (n == "pitch" and lora.SKALA[0] > 0) else lugn
                mal[:, STYR.index(n)] += -(1 - l_) * (base - self.rk["p50"][self.rk_i[n]])
        if JAMN > 0:  # jämnare huvud: modellens vinklar darrade lite från bild till bild; dras mot ett glidande medel
            ema = getattr(self, "_vinkel_ema", None)
            for j in range(len(alfa)):
                v = np.array([self._mat(alfa[j:j + 1], n)[0] + mal[j, STYR.index(n)] for n in ("pitch", "yaw", "roll")])
                ema = v if ema is None else ema + JAMN_G * (v - ema)
                for k, n in enumerate(("pitch", "yaw", "roll")):
                    mal[j, STYR.index(n)] += JAMN * (ema[k] - v[k])
            self._vinkel_ema = ema
        a2 = alfa + self._alfa_mal(mal)
        if KONTAKT > 0:  # ögonkontakt: ögonen vrids mot huvudets rörelse så att blicken stannar på kameran
            B0 = self.rk["B"][-1]  # neutralläget (stillbilden tittar in i kameran)
            yaw, pitch = self._mat(a2, "yaw"), self._mat(a2, "pitch")
            gh, gv = self._mat(a2, "blick_h"), self._mat(a2, "blick_v")
            mal_h = B0[self.rk_i["blick_h"]] + BLICK_K_YAW * (yaw - B0[self.rk_i["yaw"]])
            mal_v = B0[self.rk_i["blick_v"]] + BLICK_K_PITCH * (pitch - B0[self.rk_i["pitch"]])
            fri_h = np.zeros(len(alfa), bool) if gest is None else np.abs(gest[:, STYR.index("yaw")]) > 0.5
            fri_v = np.zeros(len(alfa), bool) if gest is None else gest[:, STYR.index("titta_upp")] > 0.01
            mal[:, STYR.index("blick_h")] += np.where(fri_h, 0.0, KONTAKT * (mal_h - gh))
            mal[:, STYR.index("blick_v")] += np.where(fri_v, 0.0, KONTAKT * (mal_v - gv))
            a2 = alfa + self._alfa_mal(mal)
        bv, bh = self._mat(a2, "blink_v"), self._mat(a2, "blink_h")
        upp = self._mat(a2, "titta_upp")
        iv, ih, iu = STYR.index("blink_v"), STYR.index("blink_h"), STYR.index("titta_upp")
        for j in range(len(alfa)):
            b = max(bv[j], bh[j])
            # naturlig blinkning om det har gått BLINK_SENAST bilder utan någon
            self._sedan = 0 if b > BLINK_STANGD else getattr(self, "_sedan", 0) + 1
            inj = getattr(self, "_inj", [])
            if not inj and self._sedan > BLINK_SENAST:
                inj = list(BLINK_KURVA)
                self._sedan = 0  # (utan den lades en ny blinkning till var femte bild, i all evighet)
            if inj:
                self._sedan = 0
                v = inj.pop(0)
                mal[j, iv] += max(0.0, v - bv[j])
                mal[j, ih] += max(0.0, v - bh[j])
                self._sluten = 0
                self._inj = inj
                continue
            self._inj = inj
            vill_blunda = gest is not None and (gest[j, iv] > 0.2 or gest[j, ih] > 0.2)
            self._sluten = self._sluten + 1 if b > BLINK_STANGD else 0
            if self._sluten > BLINK_MAX and not vill_blunda:
                mal[j, iv] += min(0.0, BLINK_OPPEN - bv[j])
                mal[j, ih] += min(0.0, BLINK_OPPEN - bh[j])
            if upp[j] > self.rk["p95"][self.rk_i["titta_upp"]] and (gest is None or gest[j, iu] <= 0):
                mal[j, iu] += self.rk["p95"][self.rk_i["titta_upp"]] - upp[j]
        if MUN_FORST != 1.0 and tyst is not None and (tyst < 1).any():  # del 3: förstärk munnen där det låter
            tal = 1.0 - tyst  # (tystnaden stängs nedan som förut; i tal skalas modellens egen öppning, takten behålls)
            mal0 = mal.copy()
            a_ = alfa + self._alfa_mal(mal)
            B0 = self.rk["B"][-1]  # neutralläget (stillbilden, stängd mun)
            for n in ("kak", "lapp"):
                if n in self.rk_i:
                    v = self._mat(a_, n)
                    mal[:, STYR.index(n)] += tal * (MUN_FORST - 1) * np.maximum(0.0, v - B0[self.rk_i[n]])
            if MUN_HALL_HUVUD:  # förstärkningen fick inte tippa huvudet: det som munnens mål ändrar i vinklarna tas bort
                a1, a0 = alfa + self._alfa_mal(mal), alfa + self._alfa_mal(mal0)
                for n in ("pitch", "yaw", "roll"):
                    mal[:, STYR.index(n)] -= self._mat(a1, n) - self._mat(a0, n)
        if tyst is not None and tyst.any():  # tyst: munnen stängd (tomgången och pauserna hade den halvöppen)
            kak = self._mat(alfa + self._alfa_mal(mal), "kak")
            ik = STYR.index("kak")
            mal[:, ik] += tyst * np.minimum(0.0, KAK_STANGD - kak)
            if "lapp" in self.rk_i:
                lp = self._mat(alfa + self._alfa_mal(mal), "lapp")
                mal[:, STYR.index("lapp")] += tyst * np.minimum(0.0, LAPP_STANGD - lp)
        lf = getattr(self, "_lugn_fri", None)
        if fri is not None:  # Robins riktiga rörelse (ett skratt): kisande ögon, huvudet bakåt och munnen mellan
            hall = np.repeat((1.0 - fri.astype(np.float32))[:, None], len(STYR), 1)  # "ha"-stötarna som i videon
            if lf is not None and KONTAKT > 0:  # lyssnandet: han tittade ibland på skärmen, tvillingen ska se på en
                for n in ("blick_h", "blick_v"):
                    hall[:, STYR.index(n)] = 1.0
            mal *= hall
        if lf is not None and LYSS_LUGN < 1:  # riktiga nickar: hans vinklar lite mindre (se LYSS_LUGN)
            for n in ("pitch", "yaw", "roll"):
                mal[:, STYR.index(n)] += lf * -(1 - LYSS_LUGN) * (self._mat(alfa, n) - self.rk["p50"][self.rk_i[n]])
        if not mal.any():
            return lat10
        d = torch.from_numpy(self._alfa_mal(mal).astype(np.float32)).cuda() @ Q.T   # (10, 512)
        return lat10 + d[None].to(lat10.dtype)

    def gest_kurvor(self, namn: str) -> np.ndarray | None:
        """En gest som mål i måtten bild för bild, (n, |STYR|), eller None om den inte finns."""
        g = GESTER_AF.get(namn.lstrip("!"))
        if g is None:
            return None
        kanaler = g()
        n = max(len(c) for c in kanaler.values())
        out = np.zeros((n, len(STYR)), np.float32)
        for k, c in kanaler.items():
            out[:len(c), STYR.index(k)] += c
        return out

    def _dec_flode(self, lat10: torch.Tensor, feats10: list | None = None):
        """Som G.decode_block, men ger också avkodarens finaste rörelsefält (10, 512, 512, 2): för varje pixel i
        bilden, var i källbilden (normerat -1..1) den hämtas. Repots avkodare räknar ut det men lämnar bara 64x64."""
        dec = self.G.motion_autoencoder.dec
        wa = (self.s_r + lat10).reshape(lat10.shape[1], -1)
        latent = wa.unsqueeze(1).repeat(1, dec.n_latent, 1)
        out = dec.input(latent)
        out = dec.conv1(out, latent[:, 0])
        i, skip, skip_flow, flow = 1, None, None, None
        for conv1, conv2, to_rgb, to_flow, feat in zip(dec.convs[::2], dec.convs[1::2], dec.to_rgbs, dec.to_flows,
                                                       self.feats10 if feats10 is None else feats10):
            out = conv1(out, latent[:, i])
            out = conv2(out, latent[:, i + 1])
            if out.size(2) == 8:
                out_warp, out, skip_flow, flow = to_flow(out, latent[:, i + 2], feat)
                skip = to_rgb(out_warp)
            else:
                out_warp, out, skip_flow, flow = to_flow(out, latent[:, i + 2], feat, skip_flow)
                skip = to_rgb(out_warp, skip)
            i += 2
        return skip, flow

    def _detaljer(self, img: torch.Tensor, flow: torch.Tensor, side: int) -> torch.Tensor:
        """Modellens bild (10,3,512,512) förstorad till side, med finstrukturen från källfotot i full upplösning:
        fotot flyttas med avkodarens rörelsefält, och det som är finare än modellens 512 px (hårstrån, porer, tyg)
        läggs på. Där fotot inte stämmer med det modellen ritar (öppen mun, tänder, slutna ögon) används bara
        modellens bild."""
        hi = self.__dict__.setdefault("_src_hi_d", {})  # per storlek: graferna (en per utstorlek) pekar på sin egen
        if side not in hi:
            x0, y0, x1, y1 = self.box
            src = cv2.cvtColor(self.fullp[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            if src.shape[0] != side:
                src = cv2.resize(src, (side, side), interpolation=cv2.INTER_AREA)
            hi[side] = (torch.from_numpy(src).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1)
        src_hi = hi[side]
        with torch.autocast("cuda", enabled=False):
            img = img.float()
            grid = F.interpolate(flow.float().permute(0, 3, 1, 2), size=(side, side), mode="bilinear",
                                 align_corners=False).permute(0, 2, 3, 1)
            warped = F.grid_sample(src_hi.expand(len(img), -1, -1, -1), grid, mode="bilinear",
                                   padding_mode="border", align_corners=False)
            lag = F.interpolate(F.interpolate(warped, size=(512, 512), mode="area"), size=(side, side), mode="bicubic",
                                align_corners=False)
            bas = F.interpolate(img, size=(side, side), mode="bicubic", align_corners=False)
            # hur väl det flyttade fotot (i modellens upplösning) stämmer med modellens bild
            k = max(3, side // 64) | 1
            diff = F.avg_pool2d((lag - bas).abs().mean(1, keepdim=True), k, 1, k // 2)
            m = torch.exp(-(diff / DETALJ_TOL) ** 2)
            m = F.avg_pool2d(m, k, 1, k // 2)
            ut = bas + DETALJ * m * (warped - lag)
            if self.mun_ruta is not None:  # munnen: Real-ESRGAN i stället för bikubisk där fotots detaljer inte används
                x0, y0, x1, y1 = self.mun_ruta
                f = side / 512
                X0, Y0, X1, Y1 = round(x0 * f), round(y0 * f), round(x1 * f), round(y1 * f)
                hw = X1 - X0, Y1 - Y0
                skarp = sr.skala_rekt(img[:, :, y0:y1, x0:x1], hw, MUNSR_BLAND)
                kd = self.__dict__.setdefault("_mun_kant_d", {})
                if hw not in kd:
                    yy = torch.linspace(0, 1, hw[1], device=img.device)[:, None]
                    xx = torch.linspace(0, 1, hw[0], device=img.device)[None, :]
                    kant = lambda t: torch.clamp(torch.minimum(t, 1 - t) / 0.2, 0, 1)
                    kd[hw] = (kant(yy) * kant(xx))[None, None]
                v = kd[hw] * (1 - m[:, :, Y0:Y1, X0:X1])
                ut[:, :, Y0:Y1, X0:X1] = ut[:, :, Y0:Y1, X0:X1] + v * (skarp - bas[:, :, Y0:Y1, X0:X1])
            return ut.clamp(-1, 1)

    def _decode_hel(self, lat10: torch.Tensor, side: int, S: int = HEL_STORLEK) -> list[np.ndarray]:
        """Helbilden helt på grafikkortet: avkodning, fotots detaljer (i arbetsstorleken, inte hela rutans 1828 px med
        v5), och sedan stabilisering, utsnitt och förminskning till HEL_STORLEK i ett enda grid_sample. Med v5 i 1280
        px tog det förut 43-46 ms/bild (warpAffine och resize på processorn i full rutstorlek). Grafikkortsdelen är
        en CUDA-graf (graf.Inspelad): ett paket i stället för hundratals anrop, som annars fick vänta bakom
        språkmodellen (145 ms i stället för 55 när den skrev samtidigt)."""
        n = lat10.shape[1]
        _t = _tid(None)
        Ms = self.stabil_M(lat10[0]) if getattr(self, "stabil", None) is not None else None
        if Ms is None:
            sc, tx, ty = np.ones(n), np.zeros(n), np.zeros(n)
        else:
            Mn = np.stack(Ms)
            st = getattr(self, "_stab_ema", None)
            for j in range(len(Mn)):  # jämnare stabilisering: samma darr fanns i förflyttningen bild för bild
                st = Mn[j].copy() if st is None else st + STAB_G * (Mn[j] - st)
                Mn[j] = st
            self._stab_ema = st
            sc, tx, ty = Mn[:, 0, 0], Mn[:, 0, 2], Mn[:, 1, 2]
        stt = torch.from_numpy(np.stack([sc, tx, ty]).astype(np.float32)).cuda()
        vsr = bool(VSR) and getattr(self, "_vsr_nu", True)  # se VSR_TYST_S: lyssnarbilderna kan rita utan
        if GRAF and not vsr:  # NVIDIA:s uppskalning (AF_VSR) går inte att spela in i en CUDA-graf
            # en graf per utstorlek (mötet 600 px, datorn 1280): bilden ritas direkt i den storlek mottagaren vill ha.
            # Förut alltid 1280 och sedan förminskning på processorn: graf 27, kopia 5 och JPEG 8 ms per block.
            # Grafer spelas bara in under uppvärmningen (forvarm): en inspelning mitt i drift krockar med röstens
            # räkning i samma process. Storlekar som inte är inspelade ritas i 1280 och förminskas av servern.
            gd = self.__dict__.setdefault("_hel_grafer", {})
            if S not in gd:
                if S == HEL_STORLEK or getattr(self, "_varmar", False):  # (1280 spelas in redan när tomgången ritas)
                    gd[S] = graf.Inspelad(lambda l, s3, S=S: self._hel_gpu(l, s3, side, S, vsr=False), pool=self._graf_pool)
                else:
                    S = HEL_STORLEK
            _t = _tid(_t, "avk:stabil")
            arr = gd[S](lat10.float(), stt)
            _t = _tid(_t, "avk:graf")
        else:
            arr = self._hel_gpu(lat10, stt, side, S, vsr=vsr)
        ut = list(arr.cpu().numpy())
        _tid(_t, "avk:kopia")
        return ut

    def _vsr(self, img: torch.Tensor, ut: int) -> torch.Tensor:
        """(n,3,512,512) i [-1,1] -> (n,3,ut,ut) i [-1,1] med NVIDIA:s videouppskalning, en bild i taget i ordning."""
        import nvvfx
        d = self.__dict__.setdefault("_vsr_eff", {})
        if ut not in d:
            e = nvvfx.VideoSuperRes(quality=getattr(nvvfx.VideoSuperRes.QualityLevel, VSR))
            e.output_width = e.output_height = ut
            e.load()
            d[ut] = e
        ut_b = []
        with torch.autocast("cuda", enabled=False):
            for x in img.float():
                r = d[ut].run(((x + 1) * 0.5).clamp(0, 1).contiguous())
                ut_b.append(torch.from_dlpack(r.image).clone())
        return torch.stack(ut_b) * 2 - 1

    def _hel_gpu(self, lat10: torch.Tensor, stt: torch.Tensor, side: int, S: int = HEL_STORLEK,
                 vsr: bool | None = None) -> torch.Tensor:
        """lat10 (1,10,D), stt (3,10): skala, dx, dy (stabiliseringen i rutans pixlar) -> (10, S, S, 3) uint8 BGR."""
        work = min(side, int(round(S / (1 - 2 * HEL_INSET))))
        if (bool(VSR) if vsr is None else vsr):
            img = self._vsr(self.G.decode_block(lat10, self.s_r, self.feats10, lat10.shape[1], 1), min(work, 2048))
            if img.shape[-1] != work:
                img = F.interpolate(img, size=(work, work), mode="bilinear", align_corners=False)
        elif DETALJ > 0:
            img, flow = self._trt(lat10.float()) if self._trt is not None else self._dec_flode(lat10)
            img = self._detaljer(img, flow, work)
        else:
            img = self.G.decode_block(lat10, self.s_r, self.feats10, BLOCK, 1)
            img = F.interpolate(img.float(), size=(work, work), mode="bilinear", align_corners=False)
        r = work / side
        i0 = HEL_INSET * work
        nw = work - 2 * i0
        u = (torch.arange(S, device="cuda", dtype=torch.float32) + 0.5) * nw / S + i0 - 0.5  # målpixel i arbetsrutan
        gy, gx = torch.meshgrid(u, u, indexing="ij")
        sc, tx, ty = stt[0], stt[1] * r, stt[2] * r
        sx = (gx[None] - tx[:, None, None]) / sc[:, None, None]   # källpixel = (mål - t) / skala
        sy = (gy[None] - ty[:, None, None]) / sc[:, None, None]
        grid = torch.stack([(2 * sx + 1) / work - 1, (2 * sy + 1) / work - 1], -1)
        with torch.autocast("cuda", enabled=False):
            # i de små utstorlekarna är omsamplingen 1:1 med delpixelförskjutning (stabiliseringen): bikubiskt, annars
            # blev munnen mjukare än när 1280-bilden förminskades (skärpa 24 mot 26 %, mat.py)
            ut = F.grid_sample(img.float(), grid, mode="bilinear" if S >= HEL_STORLEK else "bicubic",
                               padding_mode="border", align_corners=False)
        return ((ut.clamp(-1, 1) + 1) * 127.5).round().byte().flip(1).permute(0, 2, 3, 1).contiguous()

    def decode(self, lat10: torch.Tensor, gest: np.ndarray | None = None, tyst: np.ndarray | None = None,
               filt: dict | None = None, ut: int | None = None, fri: np.ndarray | None = None,
               stab_fri: np.ndarray | None | bool = True, lugn_fri: np.ndarray | None = None) -> list[np.ndarray]:
        """10 latenter -> 10 helbilder (BGR, v4-bildens storlek), stabiliserade (se stabil_fit). filt: darrfiltrets
        tillstånd för en ström (efter justera: dess vinkelkorrigering per bild lade själv till darr, 0,08 -> 0,10).
        fri: 0..1 per bild, hur mycket av bilden som är Robins riktiga rörelse (repris) och lämnas orörd."""
        _t = _tid(None)
        self._sista_mellan = None
        self._lugn_fri = lugn_fri
        self._stab_lf = lugn_fri  # stabil_M: lyssnarstyckenas skalrättning (LYSS_SKALA)
        lat10 = self.justera(lat10, gest, tyst, fri)
        self._lugn_fri = None
        self._stab_fri = fri if stab_fri is True else stab_fri  # stabil_M: skrattets huvudrörelse stabiliseras helt (se REPRIS_STABIL)
        if filt is not None:
            lat10, filt["st"] = self.darr(lat10, filt.get("st"))
        _tid(_t, "avk:justera+darr")
        x0, y0, x1, y1 = self.box
        side = x1 - x0
        if HEL:
            S = HEL_STORLEK if not ut or ut >= HEL_STORLEK else max(256, int(ut) // 2 * 2)
            self._sista_mellan = None
            if MELLAN and filt is not None:
                fore = filt.get("mellan_fore")
                fore = lat10[:, :1] if fore is None else fore.to(lat10.dtype)
                mid = 0.5 * (torch.cat([fore, lat10[:, :-1]], 1) + lat10)  # mitt emellan förra bilden och denna
                filt["mellan_fore"] = lat10[:, -1:].detach()
                ema = getattr(self, "_stab_ema", None)
                self._sista_mellan = self._decode_hel(mid, side, S)
                self._stab_ema = ema  # stabiliseringens tillstånd följer bara de riktiga bilderna
            return self._decode_hel(lat10, side, S)
        if DETALJ > 0:  # finstrukturen från källfotot (se _detaljer)
            img, flow = self._dec_flode(lat10)
            img = self._detaljer(img, flow, side)
        else:
            img = self.G.decode_block(lat10, self.s_r, self.feats10, BLOCK, 1)  # (10,3,512,512) i [-1,1]
        if DETALJ > 0:
            pass
        elif UPPSKALA and sr.VIKTER.exists():  # Real-ESRGAN (sr.py) i stället för bilinjär förstoring av 512-bilden
            img = torch.cat([sr.skala(img[i:i + 5], side) for i in range(0, len(img), 5)])
        else:
            img = F.interpolate(img.float(), size=(side, side), mode="bilinear", align_corners=False)
        arr = ((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        Ms = self.stabil_M(lat10[0]) if getattr(self, "stabil", None) is not None else [None] * len(arr)
        out = []
        bas = self.fullp[y0:y1, x0:x1].astype(np.float32)
        self._bas_u8 = np.ascontiguousarray(self.fullp[y0:y1, x0:x1])
        if not hasattr(self, "_kant"):  # den ritade bildens egen mjuka kant, flyttas med stabiliseringen
            kk = max(8, side // 20)
            km = np.zeros((side, side), np.float32)
            km[kk:-kk, kk:-kk] = 1
            self._kant = cv2.GaussianBlur(km, (0, 0), kk / 2)
        if HEL:
            xc, yc, cw, ch = self._snitt()
            for im, M in zip(arr, Ms):
                im = np.ascontiguousarray(im[..., ::-1])
                if M is not None:
                    im = cv2.warpAffine(im, M, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                out.append(cv2.resize(im[yc:yc + ch, xc:xc + cw], (HEL_STORLEK, HEL_STORLEK), interpolation=cv2.INTER_AREA))
            return out
        H, W = self.full.shape[:2]
        # rutan i originalbildens koordinater, klippt mot bilden
        ox0, oy0 = max(x0 - PAD, 0), max(y0 - PAD, 0)
        ox1, oy1 = min(x1 - PAD, W), min(y1 - PAD, H)
        cx0, cy0 = ox0 - (x0 - PAD), oy0 - (y0 - PAD)
        for im, M in zip(arr, Ms):
            im = im[..., ::-1]
            if M is not None:  # flytta tillbaka och zooma om ansiktet; kanterna fylls med bakgrunden
                # kanterna (bilden krymps till stillbildens storlek) fylls med stillbilden, inte med upprepad kantrad
                im = cv2.warpAffine(np.ascontiguousarray(im), M, (side, side), dst=self._bas_u8.copy(),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
                wm = cv2.warpAffine(self._kant, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
            else:
                wm = 1.0
            f = self.full.copy()
            al = self.mask * wm
            comp = (al * im + (1 - al) * bas).astype(np.uint8)
            f[oy0:oy1, ox0:ox1] = comp[cy0:cy0 + oy1 - oy0, cx0:cx0 + ox1 - ox0]
            out.append(f)
        return out

    # ---- stabilisering: Avatar Forcing (LIA) flyttar och zoomar hela huvudet i rutan (tomgång: 111 px i sidled,
    # ±7 % storlek; Ditto: 19 px). Ansiktets mitt och bredd följer rörelsens 20 riktningar linjärt (R² 0,99-1,00),
    # så de räknas ur latenterna för varje bild och kompenseras (STABIL av förflyttningen/zoomen). Vridningar, blick
    # och miner är kvar. Anpassningen mäts en gång på tomgången (MediaPipe) och sparas.
    STABIL = 0.6         # förflyttningen (mer: kroppen och tröjan gled runt i bilden)
    STABIL_SKALA = 0.6   # storleken

    def _lyss_skift(self, r: torch.Tensor) -> torch.Tensor:
        """Flytt (512,) som tar ett lyssnarstyckes grundläge till modellens (tomgångens medel) i allt utom munnen och
        ögonen: storlek, läge, huvudets hållning och bryn följer modellen, medan hans mun (stängd), leende, blinkningar
        och blick är kvar. Hela flytten gav halvöppen mun och inga blinkningar (tomgången har munnen halvöppen)."""
        Q = self._Q()
        with torch.autocast("cuda", enabled=False):
            d = ((self._lyss_bas - r.float().median(0).values) @ Q).cpu().numpy()  # (20,) i alfa
        if LYSS_GRUND_SATT == "geo" and getattr(self, "stabil", None) is not None:
            S = self.stabil[:len(d)]  # (20, 3): alfa -> ansiktets mitt och bredd (stabil_fit)
            d = S @ np.linalg.lstsq(S.T @ S, S.T @ d, rcond=None)[0]  # bara det som flyttar storlek och läge
        elif self.rk is not None:
            behall = [n for n in ("blink_v", "blink_h", "le", "kak", "lapp", "blick_h", "blick_v") if n in self.rk_i]
            M = self.rk["B"][:len(d), [self.rk_i[n] for n in behall]]  # (20, k): alfa -> de måtten
            # minsta ändring av d som gör M^T d = 0 (de måtten oförändrade)
            d = d - M @ np.linalg.lstsq(M.T @ M, M.T @ d, rcond=None)[0]
        with torch.autocast("cuda", enabled=False):
            return torch.from_numpy(d.astype(np.float32)).cuda() @ Q.T

    def _Q(self):
        if not hasattr(self, "_Qm"):
            W = self.G.motion_autoencoder.dec.direction.weight.float()
            self._Qm, _ = torch.linalg.qr(W + 1e-8)
        return self._Qm

    def stabil_fit(self, frames, lat):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(HERE.parent / "gaussian" / "face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_faces=1))
        x0, y0, x1, y1 = self.box
        y, keep = [], []
        for i, im in enumerate(frames):
            if HEL:  # bilderna är redan utsnittet: räkna tillbaka till rutans koordinater
                ox, oy, n, _ = self._snitt()
                crop = np.ascontiguousarray(im)
                sk = n / crop.shape[1]  # bilden är förminskad till HEL_STORLEK
            else:
                ox = oy = 0
                sk = 1.0
                im = cv2.copyMakeBorder(im, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
                crop = np.ascontiguousarray(im[y0:y1, x0:x1])
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), i * 40)
            if r.face_landmarks:
                p, sw, sh = r.face_landmarks[0], crop.shape[1], crop.shape[0]
                y.append([(p[234].x + p[454].x) / 2 * sw * sk + ox, (p[33].y + p[263].y + p[152].y) / 3 * sh * sk + oy,
                          (p[454].x - p[234].x) * sw * sk])
                keep.append(i)
        with torch.autocast("cuda", enabled=False):
            a = (lat[0, keep].float() @ self._Q()).cpu().numpy()
        X = np.c_[a, np.ones(len(a))]
        B, *_ = np.linalg.lstsq(X, np.array(y), rcond=None)  # (21, 3): mitt x, mitt y, bredd
        pred = X @ B
        r2 = 1 - ((np.array(y) - pred) ** 2).sum(0) / ((np.array(y) - np.array(y).mean(0)) ** 2).sum(0)
        print(f"stabilisering: R² mitt x {r2[0]:.2f}, mitt y {r2[1]:.2f}, bredd {r2[2]:.2f}", flush=True)
        return B

    def stabil_M(self, lat: torch.Tensor) -> list[np.ndarray]:
        """Affina matriser (2x3) per bild som flyttar tillbaka ansiktets mitt och bredd mot referensbilden."""
        with torch.autocast("cuda", enabled=False):  # (autocast gör annars matmul i bf16)
            a = (lat.float() @ self._Q()).cpu().numpy()
        X = np.c_[a, np.ones(len(a))]
        p = X @ self.stabil
        ref = self.stabil[-1]  # alfa = 0: modellens neutralläge (inte riktigt stillbildens storlek och läge)
        g = ref if HEL else self.still_geo  # dit ansiktet ska i genomsnitt (helbild: modellens eget neutralläge)
        fri = getattr(self, "_stab_fri", None)
        lf = getattr(self, "_stab_lf", None)
        Ms = []
        for i, (cx, cy, w) in enumerate(p):
            # Skrattet (repris): Robin lutade sig bakåt i videon, och i modellen blev det att hela huvudet krympte i
            # rutan, som en kamera som zoomar ut (Robin 2026-12-07). Under reprisen tas storlek och läge bort helt.
            f = float(fri[i]) if fri is not None and i < len(fri) else 0.0
            k = self.STABIL + (REPRIS_STABIL - self.STABIL) * f
            ks = self.STABIL_SKALA + (REPRIS_STABIL - self.STABIL_SKALA) * f
            # storlek: modellens neutralläge -> stillbildens, och STABIL_SKALA av rörelsen runt det
            s = (g[2] / ref[2]) * (ref[2] / w) ** ks
            if lf is not None and i < len(lf):
                s *= LYSS_SKALA ** float(lf[i])
            # läge: stillbildens mitt plus (1 - STABIL) av rörelsen runt neutralläget
            tx, ty = g[0] + (cx - ref[0]) * (1 - k), g[1] + (cy - ref[1]) * (1 - k)
            Ms.append(np.array([[s, 0, tx - s * cx], [0, s, ty - s * cy]], np.float32))
        return Ms

    def _tomgang(self):
        t0 = time.time()
        with torch.no_grad(), self._ac():
            self.init_cache(torch.zeros(1, CLIP, 512, device="cuda"))
            x = torch.zeros(1, CLIP, 512, device="cuda")
            lat = []
            pos = CLIP
            while len(lat) * BLOCK < TOMGANG + 60:
                if pos + BLOCK + 2 > MAXPOS:  # flytta tillbaka positionerna
                    self.init_cache(torch.cat(lat, 1)[:, -CLIP:])
                    pos = CLIP
                x = self.denoise(x[:, -2:], self.villkor(None, None, None), pos - 2)
                lat.append(x[:, -BLOCK:])
                pos += BLOCK
            L = torch.cat(lat, 1)[:, 60:60 + TOMGANG] * TOMGANG_DAMP  # första 60: inkörning från nollrörelsen
            # (dämpad mot neutralläget: tomgången svävade runt mycket, och talet börjar i neutralläget)
            n = 20  # sömlös loop: sista n glider mot de första
            a = torch.linspace(0, 1, n, device="cuda")[None, :, None]
            L[:, -n:] = L[:, -n:] * (1 - a) + L[:, :n] * a
            L = self._darr_loop(L)
            frames = []
            for i in range(0, TOMGANG, BLOCK):
                frames += self.decode(L[:, i:i + BLOCK])
        print(f"tomgång: {len(frames)} bilder på {time.time() - t0:.0f} s", flush=True)
        return L, frames

    def darr(self, lat10: torch.Tensor, st: torch.Tensor | None):
        """Darrfiltret (DARR) på bilderna som visas. st: filtrets tillstånd (alfa i DARR) från förra blocket."""
        if DARR_TAU <= 0 or not DARR:
            return lat10, st
        Q = self._Q()
        g = 1.0 / (1.0 + DARR_TAU)
        with torch.autocast("cuda", enabled=False):
            a = lat10[0].float() @ Q                     # (n, 20)
            ad = a[:, DARR]
            ut = torch.empty_like(ad)
            if EURO_BETA > 0:
                s_, ds = (ad[0], torch.zeros_like(ad[0])) if st is None else st
                fps, tp = 25.0, 2 * math.pi
                ad_ = 1.0 / (1.0 + fps / (tp * 1.0))  # fartens eget filter, 1 Hz
                for i in range(len(ad)):
                    ds = ds + ad_ * ((ad[i] - s_) * fps - ds)
                    EURO_FART.append(float(ds.abs().mean()))
                    fc = EURO_MIN + EURO_BETA * ds.abs()
                    al = 1.0 / (1.0 + fps / (tp * fc))
                    s_ = s_ + al * (ad[i] - s_)
                    ut[i] = s_
                d = (ut - ad) @ Q[:, DARR].T
                return lat10 + d[None].to(lat10.dtype), (s_, ds)
            s_ = ad[0] if st is None else st
            for i in range(len(ad)):
                s_ = s_ + g * (ad[i] - s_)
                ut[i] = s_
            d = (ut - ad) @ Q[:, DARR].T
        return lat10 + d[None].to(lat10.dtype), s_

    def _darr_loop(self, L: torch.Tensor) -> torch.Tensor:
        """Tomgångsloopen: samma utjämning, men tvåsidig och runt loopen (ingen söm)."""
        if DARR_TAU <= 0 or not DARR:
            return L
        from scipy.ndimage import gaussian_filter1d
        Q = self._Q()
        with torch.autocast("cuda", enabled=False):
            a = (L[0].float() @ Q).cpu().numpy()
            a2 = a.copy()
            a2[:, DARR] = gaussian_filter1d(a[:, DARR], DARR_TAU * 0.8, axis=0, mode="wrap")
            d = torch.from_numpy(a2 - a).float().cuda() @ Q.T
        return L + d[None].to(L.dtype)

    def nearest_idle(self, lat_row: torch.Tensor) -> int:
        d = (self.idle_lat[0] - lat_row.reshape(1, -1)).float().pow(2).mean(1)
        return int(d.argmin())


TID = os.environ.get("AF_TID") == "1"  # tid per del i varje block (profilering i den riktiga servern)
_TIDER: dict = {}


def _tid(t0, namn=None, slut=False):
    if not TID:
        return None
    torch.cuda.synchronize()
    t = time.perf_counter()
    if namn:
        _TIDER.setdefault(namn, []).append((t - t0) * 1000)
    if slut and len(_TIDER["avkoda"]) % 20 == 0:
        print("AF_TID " + " ".join(f"{k} {np.median(v[-20:]):.0f}/{np.percentile(v[-20:], 95):.0f}"
                                   for k, v in _TIDER.items()), flush=True)
    return t


class Session:
    """Ett svar (eller en lyssnarstund) som börjar i tomgångsbild c."""

    def __init__(self, m: Motor, c: int):
        self.m, self.c = m, c
        # Modellens minne (KV) börjar i neutralläget, inte i tomgångens rörelse: tomgången är framräknad på tystnad,
        # och fortsatte talet från den var munnen tydligt mindre (mätt: 0,056 mot 0,072). Själva bilden glider i
        # stället från tomgångsbilden in i talet (GLID bilder).
        self.x = torch.zeros(1, CLIP, m.idle_lat.shape[-1], device="cuda")
        self._kv = None
        m.byt_till(None)  # en annan aktiv sessions minne sparas först
        with torch.no_grad(), m._ac():
            m.init_cache(self.x)
        m._aktiv = self
        self.pos = CLIP
        self.k = 0                      # nästa bild (lokalt)
        self.avatar = np.zeros(0, np.float32)
        self.user = np.zeros(0, np.float32)
        self.user_motion: list = []     # användarens ansiktsrutor (tensorer) per bild, från kameran
        self.t = time.time()
        self.last_lat = self.x[:, -1]
        self.gester: list[tuple[int, np.ndarray]] = []  # (startbild, kurvor) i måtten
        self.repris: list[tuple[int, torch.Tensor]] = []  # (startbild, Robins riktiga rörelse bild för bild)
        self.lyss: list[tuple[int, torch.Tensor]] = []    # (startbild, Robins riktiga lyssnarrörelse), LYSSNA_NICK
        self._lyss_slut, self._lyss_nasta, self._lyss_senast = -10 ** 6, None, -1
        self._lyss_rng = np.random.default_rng(c)
        self._fri_l = None
        # Levande session (hela samtalet i en ström): "lyssna" eller "tal" styr vilket ljud som driver rörelsen.
        # Båda ljuden ligger på samma tidslinje (bild k = k/25 s), så bytet sker utan klippbyte och utan frysning.
        self.lage: str | None = None
        self._filt: dict = {}  # darrfiltrets tillstånd (Motor.darr), följer med genom hela strömmen

    def till_tal(self):
        """Talet börjar på nästa bild som ritas: avatarens ljud läggs från bild k (tystnad före)."""
        n = self.k * HOP
        self.avatar = np.concatenate([self.avatar[:n], np.zeros(max(0, n - len(self.avatar)), np.float32)])
        self.lage = "tal"
        self._forsta_tal = True
        self.k_fran = None
        v = getattr(self, "k_visas", None)  # bilden som visas när talet kommer fram (räknad av appen)
        h = getattr(self, "_hist", None)
        if v is not None and h and h[0][0] < v < self.k:
            # Färdiga lyssnarbilder från och med v visas aldrig: skarven räknas från det som syns i stället
            rad = dict(h)
            if v - 1 in rad and v - 2 in rad:
                self._visad = torch.stack([rad[v - 2], rad[v - 1]], 1)
                self.k_fran = v
        self.k_visas = None

    def vanta_tal(self, pcm24: bytes, final: bool, gester: list[str]) -> bool:
        """Levande session: talets ljud samlas tills första talblocket kan ritas (0,5 s ljud). Under tiden fortsätter
        lyssnandet, så att strömmen aldrig står still i bytet. -> True när talet har börjat."""
        from scipy.signal import resample_poly
        if pcm24:
            x = resample_poly(np.frombuffer(pcm24, "<i2").astype(np.float32) / 32768, 2, 3).astype(np.float32)
            self._tal_vant = np.concatenate([getattr(self, "_tal_vant", np.zeros(0, np.float32)), x])
        fore = len(getattr(self, "_tal_vant", ())) - (len(x) if pcm24 else 0)  # där den här bitens ljud börjar
        self._gest_vant = getattr(self, "_gest_vant", []) + [(g, fore) for g in gester]
        if len(getattr(self, "_tal_vant", ())) < (BLOCK - AV_SKIFT + FORSTA_LA) * HOP and not final:
            return False
        self.till_tal()
        self.avatar = np.concatenate([self.avatar, getattr(self, "_tal_vant", np.zeros(0, np.float32))])
        self._tal_vant = np.zeros(0, np.float32)
        for g, off in self._gest_vant:
            if g.startswith("repris:"):
                self.lagg_repris(g[7:], self.k + off // HOP)
            else:
                self.lagg_gest(g)
        self._gest_vant = []
        return True

    def till_lyssna(self, lead_s: float = 0.0):
        """Tillbaka till lyssnande från bild k, med lead_s tystnad direkt (så att nästa bilder kan ritas med en gång)."""
        n = self.k * HOP
        self.user = np.concatenate([self.user[:n], np.zeros(max(0, n - len(self.user)) + int(lead_s * SR), np.float32)])
        self.user_motion = self.user_motion[:self.k]
        self.lage = "lyssna"

    def _skarv(self, vis: torch.Tensor) -> torch.Tensor:
        """Mjuk skarv mellan blocken: modellen ritar 10 bilder i taget, och det nya blocket började inte exakt där det
        förra slutade (huvudet hoppade var 10:e bild: 1,6x så stort ryck vid skarven, 2,4x med drifträttningen). Hoppet
        (första bilden mot fortsättningen av de två senaste visade, med blockens fart) tonas bort över SKARV bilder.
        Bara det som visas; modellens eget minne lämnas."""
        v = vis.float()
        p = getattr(self, "_visad", None)
        if p is not None and SKARV > 0:
            fart = 0.5 * ((p[:, -1] - p[:, -2]) + (v[:, 1] - v[:, 0]))
            hopp = v[:, 0] - (p[:, -1] + fart)
            w = torch.tensor([0.5 + 0.5 * math.cos(math.pi * j / SKARV) for j in range(SKARV)] +
                             [0.0] * max(0, v.shape[1] - SKARV), device=v.device)[:v.shape[1]]
            v = v - w[None, :, None] * hopp[:, None, :]
        self._visad = v[:, -2:].detach()
        if self.lage == "lyssna":  # de senaste visade bilderna, för talet som börjar mitt i kön (till_tal)
            h = self.__dict__.setdefault("_hist", [])
            h += [(self.k + j, v[:, j].detach()) for j in range(v.shape[1])]
            del h[:-40]
        return v.to(vis.dtype)

    def _mot_drift(self, blk: torch.Tensor) -> torch.Tensor:
        """Modellen glider sakta iväg i långa svar (ansiktet flyttas 80-100 px och krymper; stabiliseringen fick då
        zooma in och bilden blev suddig). Den långsamma delen av rörelsen (medel över DRIFT_TAU s) dras mot
        neutralläget, och det rättade blocket är det modellen fortsätter från. Snabba rörelser (mun, nick) är kvar."""
        if DRIFT_K <= 0:
            return blk
        Q = self.m._Q()
        with torch.autocast("cuda", enabled=False):
            a = blk[0].float() @ Q                                    # (10, 20)
            g = 1.0 / (DRIFT_TAU * FPS)
            if not hasattr(self, "_ema"):
                self._ema = torch.zeros(a.shape[1], device=a.device)
            corr = torch.empty_like(a)
            for j in range(len(a)):
                self._ema = self._ema * (1 - g) + a[j] * g
                corr[j] = -DRIFT_K * self._ema
            d = corr @ Q.T
        return blk + d[None].to(blk.dtype)

    def lagg_gest(self, namn: str) -> bool:
        """En gest (nicka, le, titta_hoger ...) som börjar med nästa bild som ritas. Den läggs ovanpå det modellen
        gör, i rörelsens riktningar, så att den smälter in utan klippbyte."""
        k = self.m.gest_kurvor(namn)
        if k is None:
            return False
        self.gester.append((self.k, k))
        return True

    def lagg_repris(self, namn: str, start_k: int | None = None) -> bool:
        """Robins riktiga rörelse (ett skratt ur hans video) från bild start_k: där det riktiga ljudet börjar i
        talets ljud, så att mun, ögon och huvud följer ljudet som i videon."""
        namn, _, hopp = namn.partition("@")  # "namn@5": de fem första bilderna (tystnaden före skrattet) hoppas över
        r = self.m.repriser.get(namn)
        if r is None:
            return False
        r = r[int(hopp or 0):]
        self.repris.append((max(self.k, self.k if start_k is None else start_k), r))
        return True

    def _repris(self, vis: torch.Tensor, k0: int) -> torch.Tensor:
        """Blockets rörelse med reprisen inlagd: modellens egen rörelse tonas ut över REPRIS_IN bilder, den riktiga
        spelas, och modellen tonas in igen över REPRIS_UT bilder (inget hopp i huvudet)."""
        self._fri = None
        if not self.repris:
            return vis
        v = vis.float().clone()
        self._fri = np.zeros(v.shape[1], np.float32)
        for s0, r in self.repris:
            n = len(r)
            for j in range(v.shape[1]):
                i = k0 + j - s0
                if 0 <= i < n:
                    w = min(1.0, (i + 1) / REPRIS_IN, (n - i) / REPRIS_UT)
                    w = 0.5 - 0.5 * math.cos(math.pi * w)
                    v[0, j] = v[0, j] * (1 - w) + r[i].to(v.dtype) * w
                    self._fri[j] = max(self._fri[j], w)
        self.repris = [(s0, r) for s0, r in self.repris if s0 + len(r) > k0 + v.shape[1]]
        return v.to(vis.dtype)

    def _lyssnarrorelse(self, vis: torch.Tensor, k0: int, lyssna: bool) -> torch.Tensor:
        """LYSSNA_NICK: Robins riktiga lyssnarrörelse i stycken, med LYSS_PAUS bilder av modellens rörelse emellan.
        När talet börjar tonas ett pågående stycke ut över LYSS_UT bilder. self._fri_l: hur mycket av varje bild
        som är Robins (justera rättar den inte: munnen och blicken är hans)."""
        self._fri_l = None
        m = self.m
        if not (LYSSNA_NICK and m.lyssnar):
            return vis
        n_b = vis.shape[1]
        if lyssna:
            if self._lyss_slut <= k0 + n_b:
                if self._lyss_nasta is None:
                    self._lyss_nasta = max(k0, self._lyss_slut) + int(self._lyss_rng.integers(LYSS_PAUS[0], LYSS_PAUS[1] + 1))
                if self._lyss_nasta < k0 + n_b:
                    val = [i for i in range(len(m.lyssnar)) if i != self._lyss_senast] or [0]
                    i = int(self._lyss_rng.choice(val))
                    if getattr(m, "_lyss_bas", None) is None:  # modellens eget grundläge (tomgångens medel)
                        m._lyss_bas = m.idle_lat[0].float().mean(0)
                    r = m.lyssnar[i]
                    if LYSS_GRUND:  # styckets grundläge -> modellens; hans rörelse runt det behålls
                        r = r + m._lyss_skift(r)
                    self.lyss.append((self._lyss_nasta, r))
                    self._lyss_slut, self._lyss_nasta, self._lyss_senast = self._lyss_nasta + len(m.lyssnar[i]), None, i
        else:
            self.lyss = [(s0, r[:max(1, min(len(r), k0 - s0 + LYSS_UT))]) for s0, r in self.lyss if k0 - s0 < len(r)]
            self._lyss_slut = min(self._lyss_slut, k0 + LYSS_UT)
            self._lyss_nasta = None
        if not self.lyss:
            return vis
        v = vis.float().clone()
        fri = np.zeros(n_b, np.float32)
        for s0, r in self.lyss:
            n = len(r)
            for j in range(n_b):
                i = k0 + j - s0
                if 0 <= i < n:
                    w = min(1.0, (i + 1) / LYSS_IN, (n - i) / LYSS_UT)
                    w = 0.5 - 0.5 * math.cos(math.pi * w)
                    v[0, j] = v[0, j] * (1 - w) + r[i].to(v.dtype) * w
                    fri[j] = max(fri[j], w)
        self.lyss = [(s0, r) for s0, r in self.lyss if s0 + len(r) > k0 + n_b]
        self._fri_l = fri
        return v.to(vis.dtype)

    def repris_kvar(self) -> int:
        return max([s0 + len(r) - self.k for s0, r in self.repris] + [0])

    def _gest(self, k0: int, n: int = BLOCK) -> np.ndarray | None:
        out, hit = np.zeros((n, len(STYR)), np.float32), False
        for s0, c in self.gester:
            i0, i1 = max(k0, s0), min(k0 + n, s0 + len(c))
            if i1 > i0:
                out[i0 - k0:i1 - k0] += c[i0 - s0:i1 - s0]
                hit = True
        return out if hit else None

    def _tyst(self, k0: int, n: int = BLOCK) -> np.ndarray:
        """Hur tyst (0..1) det är kring varje bild k0..k0+n i talet: munnen ska vara stängd i tystnad och öppnas
        strax innan ljudet kommer (TYST_FORE bilder före, TYST_EFTER efter)."""
        # Mjuk övergång (TYST_RAMP bilder, cosinus): den var 0/1, och när ljudet tystnade stängdes käken på EN bild
        # (bild-till-bild-skillnaden 2,8x medianen exakt där talet slutade, och vid varje paus mitt i en mening).
        # Räckvidden framåt (TYST_FORE + TYST_RAMP = 5) ryms i motorns framförhållning (LA_F), så ljudet finns redan.
        a = self.avatar
        nf = len(a) // HOP
        fore, efter = TYST_FORE + TYST_RAMP, TYST_EFTER + TYST_RAMP
        lo = max(0, k0 - efter)
        hogt = [i for i in range(lo, k0 + n + fore)
                if i < nf and np.sqrt(np.mean(a[i * HOP:(i + 1) * HOP] ** 2)) >= TYST_NIVA]
        out = np.ones(n, np.float32)
        for j in range(n):
            k = k0 + j
            t = 1.0
            for i in hogt:
                d = (k - i - TYST_EFTER) if i <= k else (i - k - TYST_FORE)  # bilder utanför hållzonen
                t = min(t, max(0.0, d / TYST_RAMP) if TYST_RAMP else (0.0 if d <= 0 else 1.0))
            out[j] = 0.5 - 0.5 * math.cos(math.pi * min(1.0, t))
        return out

    def gest_kvar(self) -> int:
        return max([s0 + len(c) - self.k for s0, c in self.gester] + [0])

    def _vsr_vila(self) -> bool:
        """True när lyssnarbilderna ska ritas utan ULTRA (se VSR_TYST_S): användaren har tystnat efter tal nyss."""
        if not VSR or VSR_LYSS == "alltid":
            return False
        if VSR_LYSS == "aldrig" or getattr(self, "_vsr_tvinga", False):
            return True
        u = self.user[-int(VSR_FONSTER_S * SR):]
        if len(u) < int(VSR_TYST_S * SR):
            return False
        n = int(0.05 * SR)  # 50 ms-bitar
        r = np.sqrt((u[:len(u) // n * n].reshape(-1, n) ** 2).mean(1))
        tal = r > 0.01
        sist = int(VSR_TYST_S / 0.05)
        return bool(tal[:-sist].any() and not tal[-sist:].any())

    def lagg_ljud(self, pcm24: bytes, vem: str = "avatar"):
        from scipy.signal import resample_poly
        if not pcm24:
            return
        x = np.frombuffer(pcm24, "<i2").astype(np.float32) / 32768
        x = resample_poly(x, 2, 3).astype(np.float32)
        if vem == "avatar":
            self.avatar = np.concatenate([self.avatar, x])
        else:
            self.user = np.concatenate([self.user, x])

    def lagg_kamera(self, jpeg: bytes):
        """En kamerabild av användaren (den tvillingen lyssnar på): ansiktsrutan -> rörelsevillkoret från bildrutan som
        motsvarar ljudet hittills. Ansiktet söks var femte bild (rutan återanvänds däremellan)."""
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        self._kn = getattr(self, "_kn", 0) + 1
        if self._kn % 5 == 1 or not hasattr(self, "_kbox"):
            try:
                self._kbox = self.m._ruta(img)
            except IndexError:  # inget ansikte
                return
        x0, y0, x1, y1 = self._kbox
        face = cv2.cvtColor(img[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2RGB)
        if face.size == 0:
            return
        t = self.m._user_tensor(cv2.resize(face, (512, 512), interpolation=cv2.INTER_AREA))
        mal = len(self.user) // HOP
        last = self.user_motion[-1] if self.user_motion else t
        while len(self.user_motion) < mal:
            self.user_motion.append(last)
        self.user_motion.append(t)

    def step(self, final: bool, lyssna: bool = False, hel: bool = False) -> list[np.ndarray]:  # noqa: C901
        """Bilderna som ljudet hittills räcker till. hel: även sista blocket lämnas helt (levande session: allt
        modellen ritat visas, annars hoppade rörelsen fram vid bytet till lyssnande)."""
        m = self.m
        out = []
        self.t = time.time()
        m.byt_till(self)
        if self.lage is None:
            self.lage = "lyssna" if lyssna else "tal"
        m.G.denoising_step_list = m.steg_lyssna if lyssna else m.steg_tal
        buf = self.user if lyssna else self.avatar
        lora.SKALA[0] = 0.0 if lyssna else STIL  # Robins rörelsestil bara i tal
        n_tot = math.ceil(len(buf) / HOP) if final else None
        while True:
            if final and self.k >= n_tot:
                break
            forsta = not lyssna and getattr(self, "_forsta_tal", False)
            win = m.fonster(buf, self.k, final or forsta)  # första talblocket: saknad framförhållning = tystnad (del 2)
            if win is None:
                break
            m.G.denoising_step_list = m.steg_forsta if forsta else (m.steg_lyssna if lyssna else m.steg_tal)
            self._forsta_tal = False
            with torch.no_grad(), m._ac():
                if self.pos + BLOCK + 2 > MAXPOS:
                    m.init_cache(self.x[:, -CLIP:])
                    self.pos = CLIP
                mo = None
                if lyssna and self.user_motion:
                    fr = [self.user_motion[max(0, min(i, len(self.user_motion) - 1))] for i in range(self.k - 2, self.k + BLOCK)]
                    # Varje kamerabild kodas en gång (en bild i taget, fast form) och raden sparas: förut kodades
                    # blockets 12 rutor om varje gång fast kameran ger en ny bild varannan sekund, och det allra
                    # första anropet tog 8 s (cuDNN valde algoritm för 12 bilder): första frågan i ett möte fick
                    # vänta 5 s (repetition 13).
                    mc = self.__dict__.setdefault("_mo_rad", {})
                    rader = []
                    for f in fr:
                        if f is None:
                            rader.append(m.still_row)
                            continue
                        r = mc.get(id(f))
                        if r is None:
                            if len(mc) > 64:
                                mc.clear()
                            r = mc[id(f)] = (f, m.G.encode_user_motion([f]))  # (bilden hålls kvar: id() får inte återanvändas)
                        rader.append(r[1])
                    mo = torch.cat(rader, 1)
                _t = _tid(None)
                norm = None
                if NORM_S > 0:  # samma förstärkning för alla block: normaliserat över de senaste NORM_S s (fönstrets slut)
                    e = min(len(buf), (self.k + BLOCK + LA_F - AV_SKIFT) * HOP)
                    bit = buf[max(0, e - int(NORM_S * SR)):e]
                    if len(bit) > SR // 2 and float(np.std(bit)) > 1e-4:
                        norm = (float(np.mean(bit)), float(np.sqrt(np.var(bit) + 1e-7)))
                cond = m.villkor(None if lyssna else win, win if lyssna else None, mo, norm)
                _t = _tid(_t, "villkor")
                x = m.denoise(self.x[:, -2:], cond, self.pos - 2)
                _t = _tid(_t, "brus")
                x = torch.cat([x[:, :-BLOCK], self._mot_drift(x[:, -BLOCK:])], 1)
                self.x = torch.cat([self.x, x[:, -BLOCK:]], 1)[:, -CLIP:]
                vis = x[:, -BLOCK:]
                if self.k < GLID:  # början: glid från tomgångens fortsättning in i talets rörelse
                    N = m.idle_lat.shape[1]
                    idle_fort = m.idle_lat[:, [(self.c + 1 + self.k + j) % N for j in range(BLOCK)]]
                    w = torch.tensor([min(1.0, 0.5 - 0.5 * math.cos(math.pi * (self.k + j + 1) / GLID))
                                      for j in range(BLOCK)], device="cuda")[None, :, None]
                    vis = idle_fort * (1 - w) + vis.float() * w
                vis = self._lyssnarrorelse(vis, self.k, lyssna)
                if not lyssna:
                    vis = self._repris(vis, self.k)
                vis = self._skarv(vis)
                _t = _tid(_t, "drift+skarv")
                fri_s = None if lyssna else getattr(self, "_fri", None)  # skrattet: stabiliseras helt (REPRIS_STABIL)
                fri = fri_s if self._fri_l is None else (self._fri_l if fri_s is None else np.maximum(fri_s, self._fri_l))
                m._vsr_nu = not (lyssna and self._vsr_vila())
                frames = m.decode(vis, self._gest(self.k), np.ones(BLOCK) if lyssna else self._tyst(self.k), self._filt,
                                  ut=getattr(self, "ut_w", None), fri=fri, stab_fri=fri if LYSS_STABIL else fri_s,
                                  lugn_fri=self._fri_l)
                _tid(_t, "avkoda", slut=True)
            take = BLOCK if (not final or hel) else min(BLOCK, n_tot - self.k)
            out += frames[:take]
            if MELLAN:
                self.mellan_ut = getattr(self, "mellan_ut", []) + list((m._sista_mellan or frames)[:take])
            self.last_lat = vis[:, take - 1].to(x.dtype)  # det som visades (avslutningen glider därifrån)
            self.k += BLOCK
            self.pos += BLOCK
        return out

    def avsluta(self, n: int = 15) -> tuple[list[np.ndarray], int]:
        """Mjuk väg tillbaka till tomgången: rörelsen (latenterna) glider från sista talbilden till närmaste
        tomgångsbilds rörelse under n bilder, så att huvudet inte hoppar. -> (bilder, tomgångsbild att fortsätta på)"""
        m = self.m
        n = max(n, self.gest_kvar())  # en gest som inte hann bli klar får göra klart
        N = m.idle_lat.shape[1]
        r = m.nearest_idle(self.last_lat)
        idx = [(r + j) % N for j in range(n)]
        w = torch.tensor([0.5 - 0.5 * math.cos(math.pi * (j + 1) / n) for j in range(n)], device="cuda")[None, :, None]
        lat = self.last_lat[:, None] * (1 - w) + m.idle_lat[:, idx] * w
        out, mel = [], []
        with torch.no_grad(), m._ac():
            for i in range(0, n, BLOCK):
                blk = lat[:, i:i + BLOCK]
                if blk.shape[1] < BLOCK:
                    blk = torch.cat([blk, blk[:, -1:].expand(1, BLOCK - blk.shape[1], -1)], 1)
                out += m.decode(blk, self._gest(self.k + i), np.ones(BLOCK), self._filt, ut=getattr(self, "ut_w", None))
                if MELLAN:
                    mel += list(m._sista_mellan or [])
        if MELLAN:
            self.mellan_ut = getattr(self, "mellan_ut", []) + mel[:n]
        return out[:n], (r + n) % N
