"""Provsamtal mot hjärnan (inget sparas): minne av tidigare samtal, tid och datum, fantasi, lek och upprepningar.

  brain\\.venv\\Scripts\\python.exe brain\\test_samtal.py
"""
import sys
import time

from robin_brain.twin import Twin

SAMTAL = {
    "robin": ["Kan du berätta lite om Ellie?",
              "Och vad gillar hon att göra?",
              "Vad tycker du vi ska hitta på i helgen?"],
    "ellie": ["Kan vi köra sten sax påse?",
              "Jag tog sax!",
              "Ja, en gång till!",
              "Påse!",
              "Vad ska vi göra imorgon?"],
    "elton": ["Hej pappa, får jag spela tv-spel nu?"],
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for who, lines in SAMTAL.items():
        twin = Twin(who, save=False)
        hist = []
        twin._history = lambda h=hist: list(h)  # samtalet i testet, inte det sparade

        def log(role, text, messages=None, h=hist):  # som i appen: verktygsanrop och resultat följer med
            if role == "user":
                h.append({"role": "user", "content": text})
            else:
                h.extend(messages) if messages else h.append({"role": "assistant", "content": text})
        twin._log = log
        print(f"\n===== {who} =====")
        for line in lines:
            t0 = time.time()
            tools = []
            ans = "".join(twin.reply(line, on_tool=lambda n, a, r: tools.append(f"{n}{a} -> {r}")))
            print(f"\n{who}: {line}\ntvillingen ({time.time() - t0:.1f} s): {ans}" + (f"\n  verktyg: {tools}" if tools else ""))


if __name__ == "__main__":
    main()
