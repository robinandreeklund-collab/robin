"""Demo på Z13:an (AMD): MuseTalk läppsynkar en riktig video av Robin efter ett ljudklipp.

Kör MuseTalks `scripts/realtime_inference.py` oförändrat, men med MediaPipe i stället för mmpose
(se mp_preprocessing.py). Första körningen förbereder videon (ansiktsrutor, masker, latenter);
därefter går det att köra nya ljudklipp med --reuse utan att förbereda om.

Användning:
  python run_demo.py --video private/robin.mp4 --audio private/memo.wav --name robin
  python run_demo.py --video private/robin.mp4 --audio private/memo2.wav --name robin --reuse

Resultatet hamnar i MuseTalk/results/v15/avatars/<name>/vid_output/.
"""
import argparse
import builtins
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MUSETALK = HERE / "MuseTalk"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="video (25 fps) eller mapp med png-bilder")
    ap.add_argument("--audio", required=True, nargs="+", help="ett eller flera ljudklipp (wav/mp3)")
    ap.add_argument("--name", default="robin")
    ap.add_argument("--reuse", action="store_true", help="använd redan förberedd video")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--skip-save", action="store_true",
                    help="spara inga bilder/video, bara mät hastigheten (för realtidstest)")
    args = ap.parse_args()

    clips = {Path(a).stem: str(Path(a).resolve()) for a in args.audio}
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    cfg = work / f"{args.name}.yaml"
    lines = [f"{args.name}:", f"  preparation: {not args.reuse}", "  bbox_shift: 0",
             f"  video_path: \"{Path(args.video).resolve().as_posix()}\"", "  audio_clips:"]
    lines += [f"    {k}: \"{Path(v).as_posix()}\"" for k, v in clips.items()]
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # MIOpens fullständiga sökning efter faltningskärnor kan stå i en timme på gfx1151.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

    os.chdir(MUSETALK)
    sys.path.insert(0, str(MUSETALK))
    sys.path.insert(0, str(HERE))
    import musetalk.utils  # noqa: F401  (lägger utils/ på sys.path som originalet förväntar sig)
    import mp_preprocessing
    sys.modules["musetalk.utils.preprocessing"] = mp_preprocessing

    # MIOpens batchnorm ger miopenStatusUnknownError på gfx1151; ansiktsparsern körs med PyTorchs egna kärnor.
    # Behövs bara på AMD (ROCm); på NVIDIA får cuDNN köra som vanligt.
    import torch
    if torch.version.hip:
        from musetalk.utils.face_parsing import FaceParsing
        call = FaceParsing.__call__

        def call_without_miopen(self, *a, **kw):
            with torch.backends.cudnn.flags(enabled=False):
                return call(self, *a, **kw)
        FaceParsing.__call__ = call_without_miopen
    else:
        torch.backends.cudnn.benchmark = True
    builtins.input = lambda prompt="": (print(prompt, "y"), "y")[1]  # förbered om utan att fråga

    sys.argv = ["realtime_inference.py", "--version", "v15",
                "--unet_model_path", "models/musetalkV15/unet.pth",
                "--unet_config", "models/musetalkV15/musetalk.json",
                "--inference_config", str(cfg), "--batch_size", str(args.batch_size)]
    if args.skip_save:
        sys.argv.append("--skip_save_images")
    runpy.run_path("scripts/realtime_inference.py", run_name="__main__")


if __name__ == "__main__":
    main()
