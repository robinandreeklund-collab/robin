"""Röst (VoxCPM2) och ansikte (Avatar Forcing) i en och samma process (research/stacken-under-huven-2026-12-06.md, väg A).

Windows tidsdelar grafikkortet mellan processer, och prioriteten mellan processer går inte att ställa (WDDM). Inom en
process kan kärnor från olika CUDA-strömmar köras samtidigt på kortet, och strömmar med högre prioritet tas först.
Här körs båda servrarna oförändrade (samma portar och API: 8797 /say_stream, 8794 /stream och /lyssna), men i samma
process och var och en på en egen ström.

  twin/gpu/.venv/Scripts/python.exe twin/gpu/tvilling_gpu.py [--prio-rost -1] [--prio-ansikte -1]

Prioritet: lägre tal = högre prioritet (CUDA: 0 är normal, -1 eller -2 högst beroende på kortet). Miljön twin/gpu/.venv
är röstens paket plus opencv-python-headless och timm (twin/gpu/krav_vox.txt).
"""
import argparse
import os
import sys
import threading
import time
from pathlib import Path

ROT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROT / "voice"))
sys.path.insert(0, str(ROT / "avatarforcing"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--prio-rost", type=int, default=int(os.environ.get("GPU_PRIO_ROST", "-1")))
    ap.add_argument("--prio-ansikte", type=int, default=int(os.environ.get("GPU_PRIO_ANSIKTE", "-1")))
    ap.add_argument("--rost-port", type=int, default=8797)
    ap.add_argument("--ansikte-port", type=int, default=8794)
    ap.add_argument("--acfg", type=float, default=2.5)
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--minne", type=float, default=float(os.environ.get("GPU_MINNE_GB", "11")),
                    help="tak för grafikminnet i GB (utan tak tog uppstarten 28,5 GB och trängde ut hjärnan)")
    ap.add_argument("--gpu-klass", default=os.environ.get("GPU_KLASS", "normal"),
                    help="Windows schemaläggningsprioritet på grafikkortet för den här processen (gpu_prio.py)")
    ap.add_argument("--utan-strommar", action="store_true", help="jämförelse: allt på standardströmmen")
    ap.add_argument("--hjarna-fitq", action="store_true",
                    help="FITQ-hjärnan (tensorfold.dll) i samma process på 1234, startad först (fitq_hjarna.py)")
    ap.add_argument("--taltolk", action="store_true", help="KB-Whisper som strömmande taltolk i samma process (8796)")
    a = ap.parse_args()

    from vakt import Vakt
    vakt = Vakt()  # står något still sparas läget i loggmappens vakt.log (vakt.py)
    vakt.steg("PyTorch och strömmarna")
    import gpu_prio
    print(f"grafikkortsprioritet {a.gpu_klass}: status {gpu_prio.satt(os.getpid(), a.gpu_klass):#x}", flush=True)
    import torch
    torch.cuda.set_per_process_memory_fraction(a.minne / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    lo, hi = torch.cuda.get_stream_priority_range() if hasattr(torch.cuda, "get_stream_priority_range") else (0, -1)
    s_rost = torch.cuda.Stream(priority=a.prio_rost)
    s_ansikte = torch.cuda.Stream(priority=a.prio_ansikte)
    print(f"strömmar: röst prio {s_rost.priority}, ansikte prio {s_ansikte.priority} (kortets intervall {lo}..{hi})",
          flush=True)
    if a.hjarna_fitq:  # först, så att hjärnans grafikminne ligger på plats innan rösten och ansiktet laddas
        import fitq_hjarna
        vakt.steg("hjärnan")
        fitq_hjarna.starta()
    # felsökning: TWIN_STOPP_EFTER=hjarna|rost stannar där (hjärnan kör vidare i sin tråd)
    stopp = os.environ.get("TWIN_STOPP_EFTER", "")
    if stopp == "hjarna":
        vakt.drift()
        print("stannar efter hjärnan", flush=True); time.sleep(10**7)

    vakt.steg("rösten")
    import voice_server_vox as vs
    import af_server as af
    from http.server import ThreadingHTTPServer

    # Rösten: varje anrop körs i sin HTTP-tråd; tala() körs på röstens ström. Strömmen gäller per tråd, så den sätts
    # runt generatorn (varje next() körs i samma tråd).
    orig_tala = vs.tala

    def tala_strom(*args, **kw):
        g = orig_tala(*args, **kw)
        while True:
            with torch.cuda.stream(s_rost):
                try:
                    w = next(g)
                except StopIteration:
                    return
            yield w
    if not a.utan_strommar:
        vs.tala = tala_strom
    tala_ovaktad = vs.tala

    def tala_vakt(*args, **kw):  # en bit i taget: tiden då mottagaren läser ljudet räknas inte
        g = tala_ovaktad(*args, **kw)
        try:
            while True:
                with vakt.jobb("röst"):
                    w = next(g, None)
                if w is None:
                    return
                yield w
        finally:
            g.close()
    vs.tala = tala_vakt

    # Ansiktet: allt grafikkortsarbete går redan genom en enda tråd (af._gpu_worker); den tråden får ansiktets ström.
    orig_worker = af._gpu_worker

    def worker_strom():
        torch.cuda.set_stream(s_ansikte)
        orig_worker()
    if not a.utan_strommar:
        af._gpu_worker = worker_strom
    kor_ansikte = af.gpu_run

    def gpu_run_vakt(fn):
        with vakt.jobb("ansikte"):
            return kor_ansikte(fn)
    af.gpu_run = gpu_run_vakt

    t0 = time.time()
    with torch.cuda.stream(torch.cuda.current_stream() if a.utan_strommar else s_rost):
        vs.ladda()
    for h in ["neutral", "glad"]:
        for _ in vs.tala("Hej, nu är jag igång och redo att prata.", h):
            pass
    print(f"rösten redo på {time.time() - t0:.0f} s", flush=True)
    if stopp == "rost":
        vakt.drift()
        print("stannar efter rösten", flush=True); time.sleep(10**7)

    vakt.cuda(röst=s_rost, ansikte=s_ansikte)
    vakt.steg("ansiktet")
    threading.Thread(target=af._gpu_worker, daemon=True, name="ansiktets arbetstråd").start()
    bild = ROT / "avatarforcing" / "private" / "robin_v5.jpg"
    if not bild.exists():
        bild = ROT / "avatarforcing" / "private" / "robin_v4.jpg"
    af.M = af.gpu_run(lambda: af.am.Motor(str(bild.resolve()), nfe=a.nfe, a_cfg=a.acfg))
    if af.am.GRAF:
        af.gpu_run(af.M.forvarm)
    af.koda_tomgang(af.M.idle_frames)
    # Ansiktets kod sätter cudnn.benchmark (sr.py) och cudnn.deterministic (inference.py), och de gäller hela processen.
    # Röstens ljudavkodare får nya former hela tiden, och med benchmark provkörde cuDNN algoritmer för varje ny form:
    # 2,7 s till första ljud i stället för 0,13 s. Ansiktets grafer är redan inspelade med sina algoritmer.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    print(f"ansiktet redo, grafikminne {torch.cuda.max_memory_allocated() / 2**30:.1f} GB som mest, "
          f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserverat", flush=True)
    # F21: uppstarten (uppvärmning, grafinspelning, TensorRT) toppar på ~8,2 GB, men i samtal används ~6,8. Utan det här
    # låg ~2,5 GB kvar som PyTorch-cache som hjärnan, Whisper och rerankern inte kom åt (kortet 30,5 av 32,6 GB).
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print(f"cachen släppt: {torch.cuda.memory_reserved() / 2**30:.1f} GB reserverat", flush=True)

    if a.taltolk:  # KB-Whisper som strömmande taltolk på en egen ström (twin/asr/kb_strom.py)
        vakt.steg("taltolken")
        sys.path.insert(0, str(ROT / "asr"))
        import tolkserver
        s_tolk = torch.cuda.Stream(priority=a.prio_rost)

        def kor_tolk(f):
            with vakt.jobb("taltolk"), torch.cuda.stream(s_tolk):
                return f()
        vakt.cuda(röst=s_rost, ansikte=s_ansikte, taltolk=s_tolk)
        tolkserver.starta(os.environ.get("TWIN_TOLK_ORD", ""), kor=kor_tolk)
        torch.cuda.empty_cache()

    vakt.drift()
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", a.rost_port), vs.Handler).serve_forever,
                     daemon=True).start()
    print(f"Talserver (VoxCPM2, gemensam process): http://127.0.0.1:{a.rost_port}", flush=True)
    print(f"Avatar Forcing-ansiktsserver (gemensam process): http://127.0.0.1:{a.ansikte_port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.ansikte_port), af.H).serve_forever()


if __name__ == "__main__":
    main()
