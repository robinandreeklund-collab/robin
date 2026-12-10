"""Draws the README figures as SVG, one light and one dark version of each.  Run: python docs/make_diagrams.py"""
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#5c5c5c", line="#8a8a8a", grid="#e4e4e4", card="#f6f6f6", tint=0.10,
                  hear="#257de0", think="#f47230", speak="#00b894", show="#6a4ce2"),
    "dark": dict(bg="#191919", ink="#efefef", soft="#b0b0b0", line="#8a8a8a", grid="#333333", card="#242424", tint=0.16,
                 hear="#338ced", think="#e76624", speak="#00a888", show="#9887ef"),
}


class Svg:
    def __init__(self, w, h, t, title, desc):
        self.w, self.h, self.t = w, h, t
        self.o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
                  f'aria-labelledby="t d" font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
                  f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>',
                  f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
                  f'<path d="M0 0L10 5L0 10z" fill="{t["line"]}"/></marker></defs>',
                  f'<rect width="{w}" height="{h}" rx="12" fill="{t["bg"]}"/>']

    def rect(self, x, y, w, h, fill, stroke="none", rx=10, extra=""):
        self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" {extra}/>')

    def text(self, x, y, s, size=15, fill="ink", weight=400, anchor="start"):
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                      f'fill="{self.t[fill]}">{escape(s)}</text>')

    def path(self, d, dash=False, arrow=True, color="line", width=2):
        self.o.append(f'<path d="{d}" fill="none" stroke="{self.t[color]}" stroke-width="{width}"'
                      f'{" stroke-dasharray=\"6 5\"" if dash else ""}{" marker-end=\"url(#a)\"" if arrow else ""}/>')

    def stage(self, x, y, w, h, key, n, name, lines):
        c = self.t[key]
        self.rect(x, y, w, h, c, extra=f'fill-opacity="{self.t["tint"]}"')
        self.rect(x, y, w, h, "none", c, extra='stroke-width="2"')
        self.o.append(f'<circle cx="{x + 25}" cy="{y + 27}" r="13" fill="none" stroke="{c}" stroke-width="2"/>')
        self.text(x + 25, y + 32.5, str(n), 15, weight=700, anchor="middle")
        self.text(x + 47, y + 34, name, 20, weight=700)
        for i, s in enumerate(lines):
            self.text(x + 14, y + 64 + i * 21, s, 15, "ink" if i == 0 else "soft")

    def save(self, name):
        (HERE / name).write_text("\n".join(self.o) + "\n</svg>\n", encoding="utf-8", newline="\n")


def how_it_works(theme):
    t = THEMES[theme]
    s = Svg(1040, 600, t, "How the twin works",
            "Your voice goes to speech-to-text and turn detection, then to the brain, the voice and the face, and back to you as "
            "video and sound. While you are still speaking, the brain and the voice already prepare an answer.")
    top, bot = 24, 436
    s.rect(20, top, 150, 552, t["card"], t["line"], extra='stroke-width="1.5"')
    s.text(95, 62, "You", 22, weight=700, anchor="middle")
    for i, r in enumerate(("in the browser", "or Google Meet")):
        s.text(95, 88 + i * 20, r, 15, "soft", anchor="middle")
    s.text(95, 296, "microphone", 15, anchor="middle")
    s.text(95, 318, "and camera", 15, anchor="middle")
    s.text(95, 528, "screen and", 15, anchor="middle")
    s.text(95, 550, "speakers", 15, anchor="middle")

    s.stage(265, top, 215, 140, "hear", 1, "Hear", ["Speech to text, live", "KB-Whisper for Swedish,", "Whisper turbo for others"])
    s.stage(555, top, 175, 140, "hear", 2, "Wait for you", ["Are you finished?", "Silence, intonation", "and wording"])
    s.stage(805, top, 215, 552, "think", 3, "Think", ["Qwen 3.5 9B", "writes the answer"])
    for y, h, name, rows in ((126, 92, "Memory", ("What the twin knows,", "filtered by who asks")),
                             (230, 92, "Eyes", ("Who is there and what", "the camera shows")),
                             (334, 92, "Tools", ("Home, lists, reminders.", "Only after your turn"))):
        s.rect(819, y, 187, h, t["bg"], t["think"], 8)
        s.text(831, y + 26, name, 16, weight=700)
        for i, r in enumerate(rows):
            s.text(831, y + 50 + i * 21, r, 15, "soft")
    s.stage(555, bot, 175, 140, "speak", 4, "Speak", ["Robin's own voice", "VoxCPM2, streamed", "phrase by phrase"])
    s.stage(265, bot, 215, 140, "show", 5, "Show", ["Moving, lip-synced face", "Avatar Forcing,", "25 frames per second"])

    # the head start
    s.rect(265, 216, 465, 168, t["card"], t["line"], extra='stroke-width="1.5" stroke-dasharray="6 5"')
    s.text(283, 246, "Head start, while you are still speaking", 18, weight=700)
    for i, r in enumerate(("The brain reads up on the topic and drafts an answer.", "The voice prepares the first phrase.",
                           "If your words change, the draft is thrown away.", "Nothing is saved or done until your turn is over.")):
        s.text(283, 276 + i * 24, r, 15, "ink" if i < 2 else "soft")

    s.path(f"M170 {top + 70}H263"); s.text(217, top + 60, "voice", 15, "soft", anchor="middle")
    s.path(f"M480 {top + 70}H553"); s.text(517, top + 60, "text", 15, "soft", anchor="middle")
    s.path(f"M730 {top + 70}H803"); s.text(767, top + 60, "go", 15, "soft", anchor="middle")
    s.path(f"M372 {top + 140}V214", dash=True); s.text(384, 195, "words so far", 15, "soft")
    s.path("M730 300H803", dash=True); s.text(767, 290, "draft", 15, "soft", anchor="middle")
    s.path("M642 384V434", dash=True); s.text(654, 415, "first phrase", 15, "soft")
    s.path("M805 506H732"); s.text(769, 496, "phrases", 15, "soft", anchor="middle")
    s.path("M555 506H482"); s.text(519, 496, "sound", 15, "soft", anchor="middle")
    s.path("M170 462H263", dash=True); s.text(217, 431, "nods while", 15, "soft", anchor="middle"); s.text(217, 450, "you talk", 15, "soft", anchor="middle")
    s.path("M265 540H172"); s.text(219, 530, "video +", 15, "soft", anchor="middle"); s.text(219, 562, "sound", 15, "soft", anchor="middle")
    s.save(f"how-it-works-{theme}.svg")


# Median time of each event in seconds after the last word, 26 replies per run (research/snabba-svar-2026-12-10.md, P0 and P1)
RUNS = [("Before", "each step waits for the one before", dict(hear=(None, 0.59), think=(0.59, 0.84), speak=(0.84, 1.03), show=(1.03, 1.27))),
        ("After", "thinking starts before you have finished", dict(hear=(None, 0.27), think=(-0.10, 0.29), speak=(0.29, 0.48), show=(0.48, 0.66)))]
LANES = [("hear", "Hear and wait"), ("think", "Think"), ("speak", "Speak"), ("show", "Show and play")]


def timeline(theme):
    t = THEMES[theme]
    s = Svg(1040, 560, t, "From your last word to the first sound, before and after",
            "Before: heard 1.27 seconds after the last word, with each step waiting for the previous one. After: heard at 0.66 seconds, "
            "because thinking starts 0.10 seconds before the last word.")
    x0, x1, a, b = 170, 1010, -0.4, 1.4
    X = lambda v: x0 + (v - a) / (b - a) * (x1 - x0)
    tops = (84, 318)
    for i in range(10):
        v = a + i * 0.2
        s.path(f"M{X(v):.1f} 62V506", arrow=False, color="grid", width=1)
        s.text(X(v), 528, "0" if abs(v) < 1e-6 else f"{v:.1f}".replace("-", "\u2212"), 15, "soft", anchor="middle")
    s.text((x0 + x1) / 2, 550, "seconds after your last word (median)", 15, "soft", anchor="middle")
    s.text(X(0), 32, "your last word", 16, weight=700, anchor="middle")
    s.path(f"M{X(0):.1f} 42V506", arrow=False, color="ink", width=2)
    for (name, sub, d), y in zip(RUNS, tops):
        heard = d["show"][1]
        s.text(20, y + 8, name, 20, weight=700)
        s.text(X(0) + 12, y + 8, sub, 15, "soft")
        for i, (key, label) in enumerate(LANES):
            ly = y + 26 + i * 38
            f, e = d[key]
            f = a if f is None else f
            s.text(20, ly + 19, label, 15)
            s.rect(X(f), ly, X(e) - X(f) - 2, 26, t[key], rx=4)
        s.path(f"M{X(heard):.1f} {y + 20}V{y + 178}", arrow=False, color="ink", width=2)
        s.text(X(heard) + (-10 if heard > 1 else 10), y + 62, f"heard after {heard:.2f} s", 18, weight=700, anchor="end" if heard > 1 else "start")
    s.save(f"timeline-{theme}.svg")


for th in THEMES:
    how_it_works(th)
    timeline(th)
