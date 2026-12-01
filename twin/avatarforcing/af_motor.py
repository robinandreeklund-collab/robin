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
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE / "AvatarForcing"
PRIV = HERE / "private"
sys.path.insert(0, str(REPO))
_cwd = os.getcwd()
os.chdir(REPO)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import inference as af  # noqa: E402

os.chdir(_cwd)

FPS = 25
SR = 16000
HOP = SR // FPS          # 640 prov per bild
BLOCK = 10               # bilder per block
CLIP = 50                # första blocket / kontextlängd
CTX_F = 38               # bildrutor bakåt i ljudfönstret
LA_F = 5                 # bildrutor framåt (framförhållning)
TOMGANG = 600
MAXPOS = 1000


class Motor:
    def __init__(self, bild: str, nfe: int = 10, a_cfg: float = 2.0, u_cfg: float = 1.0, seed: int = 25,
                 halv: bool = True):
        os.chdir(REPO)
        opt = OmegaConf.merge(OmegaConf.load("configs/inference.yaml"), OmegaConf.create({
            "mae_ckpt_path": "pretrained_dir/motion_autoencoder.pth", "ckpt_path": "pretrained_dir/flow_transformer.pth",
            "result_dir": str(PRIV), "rank": 0, "ngpus": 1}))
        af.opt = opt
        agent = af.InferenceAgent(opt)
        os.chdir(_cwd)
        self.agent, self.G, self.dp = agent, agent.G, agent.data_processor
        # Mindre grafikminne (kortet delas med språkmodellen): ansiktsdetektorns landmärkesmodell används aldrig (bara
        # rutan behövs), och vikterna kan ligga i bf16 (allt körs ändå under bf16-autocast).
        self.dp.fa.face_alignment_net = None
        if halv:
            self.G.to(torch.bfloat16)
            self.G.motion_autoencoder.dec.direction.float()  # QR-uppdelningen finns inte i bf16
        torch.cuda.empty_cache()
        self.nfe, self.a_cfg, self.u_cfg = nfe, a_cfg, u_cfg
        torch.manual_seed(seed)
        self.G.denoising_step_list = torch.tensor(np.linspace(opt.num_train_timestep, 0, nfe - 1).tolist())

        # helbilden och ansiktsrutan (samma utsnitt som repots preprocess_face, men vi sparar var den sitter)
        self.full = cv2.imread(bild)
        self.box = self._ruta(self.full)
        x0, y0, x1, y1 = self.box
        crop = cv2.cvtColor(self.full[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        ref = self.dp.transform(image=cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA))["image"][None]
        with torch.no_grad(), self._ac():
            s_r, r_s_lambda, feats = self.G.encode_image_into_latent(ref.cuda())
            self.r_s = self.G.motion_autoencoder.dec.direction(r_s_lambda)
        self.s_r = s_r.unsqueeze(1)
        self.feats10 = [f.repeat_interleave(BLOCK, dim=0) for f in feats]
        side = x1 - x0
        m = np.zeros((side, side), np.float32)
        k = max(8, side // 14)  # mjuk kant så att ansiktsrutan smälter in i bilden runt om
        m[k:-k, k:-k] = 1
        self.mask = cv2.GaussianBlur(m, (0, 0), k / 2)[..., None]

        # tysta villkor (användaren tyst och stilla i ett svar; avataren tyst i lyssnarläget)
        self.still_frame = self._user_tensor(crop)  # stillastående "användare": neutralt ansikte (Robins eget)
        with torch.no_grad(), self._ac():
            self.tyst12 = self._wa(np.zeros((CTX_F + BLOCK + 2 + LA_F) * HOP, np.float32), CTX_F + BLOCK + 2 + LA_F)[
                :, CTX_F:CTX_F + BLOCK + 2]
            # samma bild varje gång: koda en gång och upprepa (50 bilder på en gång tog 1,5 GB i kodaren)
            self.still_row = self.G.encode_user_motion([self.still_frame])  # (1,1,D)
            self.still_motion = self.still_row.expand(1, BLOCK + 2, -1)
        self.idle_lat, self.idle_frames = self._tomgang()

    # ---------- delar ----------
    @staticmethod
    def _ac():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def _ruta(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mult = 360. / h
        small = cv2.resize(rgb, (0, 0), fx=mult, fy=mult, interpolation=cv2.INTER_AREA)
        b = [x for x in self.dp.fa.face_detector.detect_from_image(small) if x[4] > 0.95][0]
        x1, y1, x2, y2 = [int(v / mult) for v in b[:4]]
        bs = int(max((y2 - y1) / 2, (x2 - x1) / 2) * 2.0)
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        X0, Y0, X1, Y1 = max(mx - bs, 0), max(my - bs, 0), min(mx + bs, w), min(my + bs, h)
        mx, my = (X0 + X1) // 2, (Y0 + Y1) // 2
        bs = min(X1 - X0, Y1 - Y0) // 2
        return mx - bs, my - bs, mx + bs, my + bs

    def _user_tensor(self, rgb_face):
        return self.dp.transform(image=rgb_face)["image"][None]

    def _wa(self, audio16: np.ndarray, n_frames: int):
        """wav2vec2-villkor för n_frames bildrutor ur ljudet (16 kHz). -> (1, n_frames, 512)"""
        a = self.dp.wav2vec_preprocessor(audio16, sampling_rate=SR, return_tensors="pt").input_values
        need = n_frames * HOP
        a = a[:, :need] if a.shape[1] >= need else F.pad(a, (0, need - a.shape[1]))
        return self.G.audio_encoder.inference(a.cuda(), seq_len=n_frames)

    def fonster(self, buf: np.ndarray, k: int, final: bool) -> np.ndarray | None:
        """Ljudfönstret för blocket som börjar på bild k (rader k-2 .. k+10). None om ljudet inte räcker än."""
        s = (k - 2 - CTX_F) * HOP
        e = (k + BLOCK + LA_F) * HOP
        if e > len(buf) and not final:
            return None
        seg = buf[max(0, s):e]
        seg = np.concatenate([np.zeros(max(0, -s), np.float32), seg])
        return np.pad(seg, (0, (e - s) - len(seg)))

    def villkor(self, avatar_win, user_win, user_motion):
        """Villkoren för ett block (12 rader: 2 kontext + 10 nya)."""
        n = CTX_F + BLOCK + 2 + LA_F
        a = self.tyst12 if avatar_win is None else self._wa(avatar_win, n)[:, CTX_F:CTX_F + BLOCK + 2]
        u = self.tyst12 if user_win is None else self._wa(user_win, n)[:, CTX_F:CTX_F + BLOCK + 2]
        mo = self.still_motion if user_motion is None else user_motion
        return self.G.prepare_cfg_condition(a, u, mo, self.r_s, seq_len=BLOCK, context_len=2)

    def denoise(self, x_prev2, cond, start_pos):
        """Ett block: brus -> 10 nya latenter (med 2 kontextlatenter först)."""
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

    def decode(self, lat10: torch.Tensor) -> list[np.ndarray]:
        """10 latenter -> 10 helbilder (BGR, v4-bildens storlek)."""
        img = self.G.decode_block(lat10, self.s_r, self.feats10, BLOCK, 1)  # (10,3,512,512) i [-1,1]
        x0, y0, x1, y1 = self.box
        side = x1 - x0
        img = F.interpolate(img.float(), size=(side, side), mode="bilinear", align_corners=False)
        arr = ((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        out = []
        bas = self.full[y0:y1, x0:x1].astype(np.float32)
        for im in arr:
            f = self.full.copy()
            f[y0:y1, x0:x1] = (self.mask * im[..., ::-1] + (1 - self.mask) * bas).astype(np.uint8)
            out.append(f)
        return out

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
            L = torch.cat(lat, 1)[:, 60:60 + TOMGANG]  # första 60: inkörning från nollrörelsen
            n = 20  # sömlös loop: sista n glider mot de första
            a = torch.linspace(0, 1, n, device="cuda")[None, :, None]
            L[:, -n:] = L[:, -n:] * (1 - a) + L[:, :n] * a
            frames = []
            for i in range(0, TOMGANG, BLOCK):
                frames += self.decode(L[:, i:i + BLOCK])
        print(f"tomgång: {len(frames)} bilder på {time.time() - t0:.0f} s", flush=True)
        return L, frames

    def nearest_idle(self, lat_row: torch.Tensor) -> int:
        d = (self.idle_lat[0] - lat_row.reshape(1, -1)).float().pow(2).mean(1)
        return int(d.argmin())


class Session:
    """Ett svar (eller en lyssnarstund) som börjar i tomgångsbild c."""

    def __init__(self, m: Motor, c: int):
        self.m, self.c = m, c
        N = m.idle_lat.shape[1]
        idx = [(c - CLIP + 1 + i) % N for i in range(CLIP)]
        self.x = m.idle_lat[:, idx].clone()
        with torch.no_grad(), m._ac():
            m.init_cache(self.x)
        self.pos = CLIP
        self.k = 0                      # nästa bild (lokalt)
        self.avatar = np.zeros(0, np.float32)
        self.user = np.zeros(0, np.float32)
        self.user_motion: list = []     # användarens ansiktsrutor (tensorer) per bild, från kameran
        self.t = time.time()
        self.last_lat = self.x[:, -1]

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

    def step(self, final: bool, lyssna: bool = False) -> list[np.ndarray]:
        m = self.m
        out = []
        buf = self.user if lyssna else self.avatar
        n_tot = math.ceil(len(buf) / HOP) if final else None
        while True:
            if final and self.k >= n_tot:
                break
            win = m.fonster(buf, self.k, final)
            if win is None:
                break
            with torch.no_grad(), m._ac():
                if self.pos + BLOCK + 2 > MAXPOS:
                    m.init_cache(self.x[:, -CLIP:])
                    self.pos = CLIP
                mo = None
                if lyssna and self.user_motion:
                    fr = [self.user_motion[max(0, min(i, len(self.user_motion) - 1))] for i in range(self.k - 2, self.k + BLOCK)]
                    mo = m.G.encode_user_motion([f if f is not None else m.still_frame for f in fr])
                cond = m.villkor(None if lyssna else win, win if lyssna else None, mo)
                x = m.denoise(self.x[:, -2:], cond, self.pos - 2)
                self.x = torch.cat([self.x, x[:, -BLOCK:]], 1)[:, -CLIP:]
                vis = x[:, -BLOCK:]
                if self.k == 0:  # första blocket: glid från tomgångens fortsättning in i talets rörelse
                    N = m.idle_lat.shape[1]
                    idle_fort = m.idle_lat[:, [(self.c + 1 + j) % N for j in range(BLOCK)]]
                    w = torch.tensor([min(1.0, (j + 1) / 7) for j in range(BLOCK)], device="cuda")[None, :, None]
                    vis = idle_fort * (1 - w) + vis * w
                frames = m.decode(vis)
            take = BLOCK if not final else min(BLOCK, n_tot - self.k)
            out += frames[:take]
            self.last_lat = x[:, -BLOCK + take - 1]
            self.k += BLOCK
            self.pos += BLOCK
        return out

    def avsluta(self, n: int = 15) -> tuple[list[np.ndarray], int]:
        """Mjuk väg tillbaka till tomgången: rörelsen (latenterna) glider från sista talbilden till närmaste
        tomgångsbilds rörelse under n bilder, så att huvudet inte hoppar. -> (bilder, tomgångsbild att fortsätta på)"""
        m = self.m
        N = m.idle_lat.shape[1]
        r = m.nearest_idle(self.last_lat)
        idx = [(r + j) % N for j in range(n)]
        w = torch.tensor([0.5 - 0.5 * math.cos(math.pi * (j + 1) / n) for j in range(n)], device="cuda")[None, :, None]
        lat = self.last_lat[:, None] * (1 - w) + m.idle_lat[:, idx] * w
        out = []
        with torch.no_grad(), m._ac():
            for i in range(0, n, BLOCK):
                blk = lat[:, i:i + BLOCK]
                if blk.shape[1] < BLOCK:
                    blk = torch.cat([blk, blk[:, -1:].expand(1, BLOCK - blk.shape[1], -1)], 1)
                out += m.decode(blk)
        return out[:n], (r + n) % N
