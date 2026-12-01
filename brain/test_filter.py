"""Enhetstest för hjärnans textfilter (twin.Repeats): läckta verktygsanrop, rörelser som text, upprepningar.

  brain\\.venv\\Scripts\\python.exe brain\\test_filter.py
"""
import sys

from robin_brain.twin import Repeats

FALL = [
    ("Hej! <function=kom_ihag>\n<parameter=text>\nRobin har ett sjukt barn.</parameter></function> Vad vill du äta?",
     "Hej! Vad vill du äta?", []),
    ("Hmm. <function=kom_ihag>\n<parameter=text>\nRobin har", "Hmm.", []),
    ('Så här? <rorelse>\nnamn="titta_hoger"\n</rorelse> Klart.', "Så här? Klart.", ["titta_hoger"]),
    ('Javisst! <rorelse namn="nicka"> Precis.', "Javisst! Precis.", ["nicka"]),
    ("Okej. <tool_response>x</tool_response> Bra!", "Okej. Bra!", []),
]


def run(text, history=()):
    g = []
    r = Repeats(list(history), g.append)
    out = "".join(r.feed(text[i:i + 7]) for i in range(0, len(text), 7)) + r.flush()
    return " ".join(out.split()), g


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    bad = 0
    for text, want, gest in FALL:
        out, g = run(text)
        ok = out == want and g == gest
        bad += not ok
        print(("OK  " if ok else "FEL ") + repr(out), g)
    hist = [{"role": "assistant", "content": "Ellie är en go tjej som alltid vill träffa nya vänner."}]
    out, _ = run("Ellie är en go tjej som alltid vill träffa nya vänner. Hon gillar att rita!", hist)
    ok = out == "Hon gillar att rita!"
    bad += not ok
    print(("OK  " if ok else "FEL ") + repr(out), "(upprepning struken)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
