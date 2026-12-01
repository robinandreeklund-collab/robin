"""Prov av hemstyrningen (hemmet.py + verktygen) mot Home Assistants demoenheter med svenska namn.

  brain\\.venv\\Scripts\\python.exe brain\\test_hemmet.py          Google-vägen: kommandon, regler, svar (skickar inget)
  brain\\.venv\\Scripts\\python.exe brain\\test_hemmet.py demo     namnmatchning och styrning mot HA:s demoenheter
  brain\\.venv\\Scripts\\python.exe brain\\test_hemmet.py samtal   genom tvillingen (språkmodellen)
"""
import sys

from robin_brain import hemmet
from robin_brain.tools import ToolRunner


def google():
    """Google-vägen utan att skicka något: kommandon, regler och tolkningen av Googles svar."""
    sys.stdout.reconfigure(encoding="utf-8")
    fel = 0
    print("== kommandon till Google")
    for args, ska in [(("kontoret", "tand"), "turn on the lights in kontor"),
                      (("lampan i köket", "slack"), "turn off the lights in kök"),
                      (("sovrummet", "ljusstyrka", 30), "set the lights in sovrum to 30 percent"),
                      (("tv:n i kontoret", "tand"), "turn on tv in kontor"), (("kontor tv", "tand"), "turn on kontor tv"),
                      (("dammsugaren", "starta"), "start dammsugaren"), (("ytterdörren", "las"), "fraga"),
                      (("ytterdörren", "oppna"), "kan jag inte")]:
        p = hemmet._google_plan(args[0], args[1], args[2] if len(args) > 2 else None, True)
        r = p.get("utfor", {}).get("google") if "fraga" not in p else "fraga"
        r = r or p.get("svar", "")
        ok = ska in r
        fel += not ok
        print(f"{'OK ' if ok else 'FEL'} {str(args):34s} -> {r}")
    for args, ska in [(("ytterdörren", "las"), "bara en vuxen"), (("värmen", "temperatur", 25), "bara en vuxen"),
                      (("kontoret", "tand"), "turn on")]:
        p = hemmet._google_plan(args[0], args[1], args[2] if len(args) > 2 else None, False)
        r = p.get("svar") or p["utfor"]["google"]
        ok = ska in r
        fel += not ok
        print(f"{'OK ' if ok else 'FEL'} barn {str(args):29s} -> {r}")
    print("== Googles svar på svenska")
    p = {"namn": "kontoret", "h": "tand"}
    for t, ska in [("Alright, turning on 2 lights.", "tände 2 lampor i kontoret"), ("2 lights, offline.", "offline"),
                   ("Turning off 2 lights.", "släckte"), ("Alright, turning the Kontor tv on.", "tände kontor tv"),
                   ("Sorry, I couldn't find that device.", "hittade inget"), ("", "inget svar"),
                   ("Sorry, it looks like 14 lights aren't available right now.", "offline")]:
        r = hemmet.google_svar(t, p)
        ok = ska in r
        fel += not ok
        print(f"{'OK ' if ok else 'FEL'} {t[:40]!r:44s} -> {r}")
    print(f"\nTOTALT: {'alla rätt' if not fel else f'{fel} fel'}")


def main():
    """Mot Home Assistants demoenheter (kräver 'demo:' i configuration.yaml, se configuration.yaml.demo-bak)."""
    sys.stdout.reconfigure(encoding="utf-8")
    fel = 0
    print("== namnmatchning")
    for q, h, vant in [("köket", "slack", "light.kitchen_lights"), ("taklampan", "tand", "light.ceiling_lights"),
                       ("lampan i hallen", "tand", "light.entrance_color_white_lights"),
                       ("ytterdörren", "las", "lock.front_door"), ("dammsugaren", "starta", "vacuum.demo_vacuum_0_ground_floor"),
                       ("värmen", "temperatur", "climate.heatpump"), ("tv:n", "stoppa", "media_player.living_room"),
                       ("persiennen i vardagsrummet", "oppna", "cover.living_room_window"), ("sovrummet", "tand", None),
                       ("garageporten", "oppna", "cover.garage_door")]:
        e = hemmet._hitta(q, h)
        ok = (e and e["id"]) == vant
        fel += not ok
        print(f"{'OK ' if ok else 'FEL'} {q:28s} -> {e and e['id']}")
    print("== regler och styrning")
    vuxen = ToolRunner(None, None, "robin", True)
    barn = ToolRunner(None, None, "ellie", False)
    for runner, args, ska in [
        (vuxen, ("köket", "slack"), "Klart"), (vuxen, ("köket", "tand"), "Klart"),
        (vuxen, ("taklampan", "ljusstyrka", 30), "30 %"),
        (vuxen, ("ytterdörren", "las"), "Ska jag"), (vuxen, ("ytterdörren", "lås upp"), "kan jag inte"),
        (vuxen, ("larmet", "larma"), "Ska jag"), (vuxen, ("värmen", "temperatur", 22), "Ska jag"),
        (barn, ("köket", "slack"), "Klart"), (barn, ("ytterdörren", "las"), "bara en vuxen"),
        (barn, ("värmen", "temperatur", 25), "bara en vuxen"), (barn, ("dammsugaren", "starta"), "Klart"),
        (vuxen, ("sovrummet", "tand"), "hittar inget")]:
        r = runner.styr_hemmet(*args)["svar"]
        ok = ska in r
        fel += not ok
        print(f"{'OK ' if ok else 'FEL'} {runner.listener:6s} {str(args):40s} -> {r}")
        runner.vantande = None
    print("== status:", vuxen.hemmet_status("lampor")["pa_eller_oppet"][:6])
    print(f"\nTOTALT: {'alla rätt' if not fel else f'{fel} fel'}")


def samtal():
    from robin_brain.twin import Twin
    sys.stdout.reconfigure(encoding="utf-8")
    for who, lines in {"robin": ["Kan du släcka i köket?", "Är ytterdörren låst?", "Lås ytterdörren.", "Ja.",
                                 "Sätt taklampan på 40 procent."],
                       "ellie": ["Kan du starta dammsugaren?", "Kan du lås upp ytterdörren?"]}.items():
        t = Twin(who, save=False)
        hist = []
        t._history = lambda h=hist: list(h)

        def log(role, text, messages=None, h=hist):
            h.append({"role": "user", "content": text}) if role == "user" else (
                h.extend(messages) if messages else h.append({"role": "assistant", "content": text}))
        t._log = log
        print(f"\n== {who}")
        for line in lines:
            tools = []
            ans = "".join(t.reply(line, on_tool=lambda n, a, r: tools.append(f"{n} {a}")))
            print(f"> {line}\n  {ans.strip()}  {tools}")


if __name__ == "__main__":
    {"samtal": samtal, "demo": main}.get((sys.argv[1:] or ["google"])[0], google)()
