"""Hack i det mötet faktiskt ser: frysta bilder i inspelningen (motet_ser.webm från test_demo.mjs, eller en
Meet-inspelning). ffmpeg freezedetect: bilden står helt still minst --min s. Ansiktet rör sig alltid lite (lyssnar,
blinkar, andas), så en riktig frysning är ett hack.

  python twin/meet/mat_inspelning.py <video> [--min 0.12]"""
import argparse
import re
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--min", type=float, default=0.12)
    ap.add_argument("--brus", default="-80dB", help="under detta räknas två bilder som samma (upprepad bild)")
    a = ap.parse_args()
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", a.video, "-vf",
                        f"freezedetect=n={a.brus}:d={a.min}", "-map", "0:v:0", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    start = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", p.stderr)]
    langd = [float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", p.stderr)]
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", p.stderr)
    tot = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else 0
    for s, d in zip(start, langd):
        print(f"  frysning vid {int(s // 60)}:{s % 60:05.2f}  {d:.2f} s")
    print(f"{len(langd)} frysningar >= {a.min} s, totalt {sum(langd):.2f} s, i {tot:.0f} s video")
    sys.exit(0)


if __name__ == "__main__":
    main()
