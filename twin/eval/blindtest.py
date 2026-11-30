"""Blindtest: alla testklipp med två modeller sida vid sida, slumpvis vilken som är A (vänster) och B (höger).
Facit sparas separat, så att Robin och Evelina kan välja utan att veta vilken som är vilken.

  brain\\.venv\\Scripts\\python.exe twin\\eval\\blindtest.py   -> twin/private/eval/blindtest.mp4 + blindtest_facit.json
"""
import json
import random
import subprocess
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "private" / "eval"
MOD = ["musetalk", "avtr1"]
S = 720


def square(mod):  # AVTR-1 ger 1280x720: mittenrutan; MuseTalk är redan kvadratisk
    return f"crop=ih:ih,scale={S}:{S},setsar=1,fps=25" if mod == "avtr1" else f"scale={S}:{S},setsar=1,fps=25"


def main():
    rnd = random.Random()
    facit, parts = {}, []
    tmp = EVAL / "blind_tmp"
    tmp.mkdir(exist_ok=True)
    for k, wav in enumerate(sorted((EVAL / "ljud").glob("*.wav")), 1):
        a, b = rnd.sample(MOD, 2)
        facit[f"{k}"] = {"klipp": wav.stem, "A": a, "B": b}
        out = tmp / f"{k:02d}.mp4"
        fc = (f"[0:v]{square(a)},drawtext=fontfile='C\:/Windows/Fonts/arial.ttf':text='A':x=20:y=20:fontsize=48:fontcolor=white:box=1:boxcolor=black@0.5[l];"
              f"[1:v]{square(b)},drawtext=fontfile='C\:/Windows/Fonts/arial.ttf':text='B':x=20:y=20:fontsize=48:fontcolor=white:box=1:boxcolor=black@0.5[r];"
              f"[l][r]hstack,pad=iw:ih+60:0:0:black,drawtext=fontfile='C\:/Windows/Fonts/arial.ttf':text='Klipp {k}':x=(w-tw)/2:y=h-48:fontsize=36:fontcolor=white[v]")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(EVAL / a / f"{wav.stem}.mp4"), "-i", str(EVAL / b / f"{wav.stem}.mp4"),
                        "-i", str(wav), "-filter_complex", fc, "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-crf", "18",
                        "-c:a", "aac", "-ar", "48000", "-shortest", str(out)], check=True)
        parts.append(out)
    lst = tmp / "lista.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(EVAL / "blindtest.mp4")], check=True)
    (EVAL / "blindtest_facit.json").write_text(json.dumps(facit, indent=2, ensure_ascii=False), encoding="utf-8")
    for p in parts:
        p.unlink()
    lst.unlink()
    tmp.rmdir()
    print("klart:", EVAL / "blindtest.mp4")


if __name__ == "__main__":
    main()
