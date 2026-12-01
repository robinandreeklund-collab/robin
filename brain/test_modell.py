"""Jämför språkmodeller för hjärnan: fart (första ordet, ord/s), verktygsanrop och bildläsning.

  brain\\.venv\\Scripts\\python.exe brain\\test_modell.py <modell-id> [bild.jpg]
"""
import base64
import json
import sys
import time

from openai import OpenAI

from robin_brain import config
from robin_brain.tools import tools_for

C = OpenAI(base_url=config.LMSTUDIO_URL, api_key="lm-studio")


def fart(model, effort):
    msgs = [{"role": "system", "content": "Du är Robin, en svensk pappa. Svara kort på svenska, som man pratar."},
            {"role": "user", "content": "Hej! Vad tycker du vi ska hitta på i helgen med barnen?"}]
    t0 = time.time()
    first, n, text = None, 0, ""
    for ch in C.chat.completions.create(model=model, messages=msgs, temperature=0.7, stream=True, max_tokens=200,
                                        extra_body={"reasoning_effort": effort}):
        if ch.choices and ch.choices[0].delta.content:
            first = first or time.time() - t0
            n += 1
            text += ch.choices[0].delta.content
    tot = time.time() - t0
    print(f"  [{effort}] första ordet {first or 0:.2f} s, {n / max(0.01, tot - (first or 0)):.0f} bitar/s, totalt {tot:.1f} s: {text.strip()[:160]}")


VERKTYG = [("Lägg till mjölk och bananer på inköpslistan.", "lagg_till_inkop"),
           ("Kan du nicka?", "rorelse"),
           ("Påminn mig att ringa mamma imorgon klockan fem.", "skapa_paminnelse"),
           ("Kom ihåg att Elton har fotbollsmatch på lördag.", "kom_ihag"),
           ("Titta åt vänster!", "rorelse"),
           ("Vad står på inköpslistan?", "visa_inkopslista")]


def verktyg(model, effort):
    ok = 0
    t = []
    for q, want in VERKTYG:
        t0 = time.time()
        r = C.chat.completions.create(
            model=model, temperature=0.3, max_tokens=300, tools=tools_for(True), extra_body={"reasoning_effort": effort},
            messages=[{"role": "system", "content": "Du är Robins digitala tvilling. Det är måndag 30 november 2026 kl. 21. "
                                                    "Använd verktygen när något ska göras."},
                      {"role": "user", "content": q}])
        t.append(time.time() - t0)
        calls = [c.function.name for c in (r.choices[0].message.tool_calls or [])]
        ok += want in calls
        print(f"    {'OK ' if want in calls else 'MISS'} {q} -> {calls or (r.choices[0].message.content or '')[:60]}")
    print(f"  [{effort}] verktyg {ok}/{len(VERKTYG)}, {sum(t) / len(t):.1f} s per fråga")


def bild(model, path):
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    t0 = time.time()
    r = C.chat.completions.create(model=model, temperature=0.3, max_tokens=200, extra_body={"reasoning_effort": "none"},
                                  messages=[{"role": "user", "content": [
                                      {"type": "text", "text": "Beskriv kort på svenska vad du ser på bilden, och vad personen gör med handen."},
                                      {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
    print(f"  bild ({time.time() - t0:.1f} s): {(r.choices[0].message.content or '').strip()[:300]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m = sys.argv[1]
    print(f"== {m}")
    for e in ("none", "low"):
        fart(m, e)
    for e in ("none", "low"):
        verktyg(m, e)
    if len(sys.argv) > 2:
        bild(m, sys.argv[2])
